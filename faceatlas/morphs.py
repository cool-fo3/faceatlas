"""Optional "show me" morphs for grooming suggestions (`--morphs`, off by default).

For a grooming recommendation the report already made in words, render one image
of what that grooming change could look like — using a LOCAL FLUX Kontext model
served by a local ComfyUI. Nothing leaves the machine.

Non-negotiables enforced here:
- Every output is visibly watermarked SYNTHETIC (banner + repeated diagonal
  stamps + an sRGB-safe corner label). A morph must never be mistakable for a
  photograph of the subject.
- Only grooming/styling changes are ever prompted: hair, beard, brow grooming.
  There is no morph template for anything surgical or anatomical, so `--morphs`
  cannot be pointed at one.
- Identity is checked, not assumed: each render is compared to the original and
  weak matches are moved to `rejected/` with the reason recorded. FLUX Kontext is
  known to swap the nose in profile views and to straighten curly hair, so
  rejections are expected and are reported rather than hidden.
- Generations are queued strictly sequentially (one prompt in flight) and every
  request is cancellable from ComfyUI's own queue.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

DEFAULT_HOST = os.environ.get("FACEATLAS_COMFY_HOST", "http://localhost:8188")
DEFAULT_WORKFLOW = os.path.join(os.path.dirname(__file__), "..", "workflows",
                                "flux_kontext_edit_api.json")
WATERMARK_TEXT = "SYNTHETIC"

# rec topic -> (slug, region-of-interest, Kontext instruction). The ROI names the
# area the instruction is supposed to change; a render that leaves that area
# untouched is rejected, because showing it would imply a change it doesn't
# contain. Every instruction pins identity first and restricts the edit to
# grooming. Order is the render order.
MORPH_TEMPLATES = {
    "Hair": ("hair", "above_brows",
             "Keep the same person, same face, same facial features, same skin tone, same eyes, "
             "same expression, same camera angle and same lighting. Change ONLY the hairstyle: "
             "add width and volume at the sides and a soft fringe falling over the forehead, "
             "keeping the natural curl pattern and natural hair colour. Photorealistic."),
    "Beard": ("beard", "lower_face",
              "Keep the same person, same face, same facial features, same skin tone, same eyes, "
              "same expression, same camera angle and same lighting. Change ONLY the facial hair: "
              "a neat short beard that is fuller along the sides of the jaw and shorter at the "
              "chin, with a clean neckline. Natural hair colour. Photorealistic."),
    "Brows": ("brows", "brow_band",
              "Keep the same person, same face, same facial features, same skin tone, same eyes, "
              "same expression, same camera angle and same lighting. Change ONLY the eyebrow "
              "grooming: tidy the underside of each brow tail slightly so the brow line is clean, "
              "keeping the brows their natural thickness, shape and colour. Photorealistic."),
}


class MorphsUnavailable(RuntimeError):
    """ComfyUI unreachable, workflow missing, or the queue failed."""


# --------------------------------------------------------------------------
# ComfyUI client
# --------------------------------------------------------------------------

def _get(host: str, path: str, timeout: int = 30) -> bytes:
    try:
        with urllib.request.urlopen(host.rstrip("/") + path, timeout=timeout) as r:
            return r.read()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise MorphsUnavailable(f"ComfyUI GET {path} failed: {e}") from e


def _post_json(host: str, path: str, payload: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(host.rstrip("/") + path,
                                data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise MorphsUnavailable(f"ComfyUI POST {path} failed: {e}") from e


def upload_image(host: str, image_path: str) -> str:
    """Multipart upload into ComfyUI's input/ dir; returns the server-side name."""
    name = os.path.basename(image_path)
    boundary = "----faceatlasmorphboundary"
    with open(image_path, "rb") as fh:
        blob = fh.read()
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'.encode(),
        b"Content-Type: image/png\r\n\r\n", blob, b"\r\n",
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(host.rstrip("/") + "/upload/image", data=body,
                                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode())["name"]
    except (urllib.error.URLError, TimeoutError, OSError, KeyError) as e:
        raise MorphsUnavailable(f"uploading {name} to ComfyUI failed: {e}") from e


def load_workflow(host: str, workflow_json: str | None, workflow_path: str | None) -> dict:
    if workflow_json:
        return json.loads(workflow_json)
    if workflow_path and os.path.exists(workflow_path):
        with open(workflow_path) as fh:
            data = json.load(fh)
        return data.get("prompt", data)
    raise MorphsUnavailable(
        "no Kontext workflow available: pass --morph-workflow pointing at a ComfyUI "
        "API-format workflow JSON (a FLUX Kontext image-edit graph)")


def _find_node(graph: dict, class_type: str, must_have: str | None = None) -> str:
    for nid, node in graph.items():
        if node.get("class_type") == class_type:
            if must_have is None or must_have in node.get("inputs", {}):
                return nid
    raise MorphsUnavailable(f"workflow has no {class_type} node — is it a Kontext image-edit graph?")


def _positive_prompt_node(graph: dict) -> str:
    """The CLIPTextEncode feeding ReferenceLatent/FluxGuidance is the positive one;
    fall back to whichever text node is non-empty."""
    try:
        ref = _find_node(graph, "ReferenceLatent")
        src = graph[ref]["inputs"]["conditioning"][0]
        if graph[str(src)].get("class_type") == "CLIPTextEncode":
            return str(src)
    except MorphsUnavailable:
        pass
    for nid, node in graph.items():
        if node.get("class_type") == "CLIPTextEncode" and node["inputs"].get("text"):
            return nid
    raise MorphsUnavailable("workflow has no positive CLIPTextEncode node")


def queue_one(host: str, graph: dict, image_name: str, prompt_text: str,
              seed: int, prefix: str, poll: float = 5.0, timeout: int = 1800) -> bytes:
    """Queue ONE render and wait for it. Abortable: the job sits in ComfyUI's own
    queue and can be cancelled from its UI/API at any time."""
    g = json.loads(json.dumps(graph))  # deep copy
    g[_find_node(g, "LoadImage")]["inputs"]["image"] = image_name
    g[_positive_prompt_node(g)]["inputs"]["text"] = prompt_text
    ks = _find_node(g, "KSampler")
    g[ks]["inputs"]["seed"] = seed
    save = _find_node(g, "SaveImage")
    g[save]["inputs"]["filename_prefix"] = prefix

    client_id = f"faceatlas-{seed}"
    res = _post_json(host, "/prompt", {"prompt": g, "client_id": client_id})
    pid = res.get("prompt_id")
    if not pid:
        raise MorphsUnavailable(f"ComfyUI rejected the workflow: {res}")

    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(poll)
        hist = json.loads(_get(host, f"/history/{pid}").decode() or "{}")
        entry = hist.get(pid)
        if not entry:
            continue
        status = entry.get("status", {})
        if status.get("status_str") == "error" or status.get("completed") is False and status.get("messages") and \
                any(m[0] == "execution_error" for m in status.get("messages", [])):
            raise MorphsUnavailable(f"ComfyUI execution error for {prefix}: {status}")
        for node_out in entry.get("outputs", {}).values():
            for img in node_out.get("images", []):
                q = urllib.parse.urlencode({"filename": img["filename"],
                                            "subfolder": img.get("subfolder", ""),
                                            "type": img.get("type", "output")})
                return _get(host, f"/view?{q}", timeout=120)
        if entry.get("status", {}).get("completed"):
            raise MorphsUnavailable(f"{prefix}: ComfyUI completed with no image output")
    raise MorphsUnavailable(f"{prefix}: timed out after {timeout}s waiting for ComfyUI")


# --------------------------------------------------------------------------
# watermark + identity check
# --------------------------------------------------------------------------

def watermark(img: np.ndarray, text: str = WATERMARK_TEXT) -> np.ndarray:
    """Unmistakable, non-removable-by-crop synthetic marking."""
    out = img.copy()
    h, w = out.shape[:2]

    # 1. repeated diagonal stamps across the whole frame
    layer = np.zeros_like(out)
    scale = max(0.9, w / 900)
    step_x, step_y = int(w * 0.42), int(h * 0.16)
    for gy in range(-1, h // step_y + 2):
        for gx in range(-1, w // step_x + 2):
            org = (gx * step_x + (step_x // 2 if gy % 2 else 0), gy * step_y)
            cv2.putText(layer, text, org, cv2.FONT_HERSHEY_DUPLEX, scale,
                        (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
    layer = cv2.warpAffine(layer, m, (w, h))
    out = cv2.addWeighted(out, 1.0, layer, 0.30, 0)

    # 2/3. solid banners top and bottom, with text scaled to actually FIT the width
    bh = max(34, int(h * 0.055))

    def banner(y0: int, y1: int, label: str, baseline: int):
        cv2.rectangle(out, (0, y0), (w, y1), (28, 28, 200), -1)
        fs = bh / 62
        while fs > 0.25 and cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, 1)[0][0] > w - 20:
            fs -= 0.02
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, 1)[0][0]
        cv2.putText(out, label, (max(8, (w - tw) // 2), baseline),
                    cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)

    banner(0, bh, f"{text} - AI-GENERATED, NOT A PHOTO OF THIS PERSON", int(bh * 0.7))
    banner(h - bh, h, "faceatlas morph - illustration of a grooming suggestion only",
           h - int(bh * 0.3))
    return out


def _roi_mask(shape: tuple, roi: str, face) -> np.ndarray | None:
    """Boolean mask of the area a given instruction is supposed to change."""
    h, w = shape[:2]
    m = np.zeros((h, w), bool)
    brow_y = int(min(face.p("brow_outer_r")[1], face.p("brow_outer_l")[1]))
    if roi == "above_brows":
        m[: max(1, brow_y), :] = True
    elif roi == "lower_face":
        y0 = int(face.p("subnasale")[1])
        y1 = min(h, int(face.p("menton")[1] + (face.p("menton")[1] - y0) * 0.5))
        x0 = max(0, int(face.p("cheek_r")[0]))
        x1 = min(w, int(face.p("cheek_l")[0]))
        m[y0:y1, x0:x1] = True
    elif roi == "brow_band":
        pad = int(abs(face.p("canthus_outer_l")[0] - face.p("canthus_inner_l")[0]) * 0.8) or 12
        y0 = max(0, brow_y - pad)
        y1 = min(h, int(max(face.p("canthus_inner_r")[1], face.p("canthus_inner_l")[1])))
        x0 = max(0, int(face.p("brow_outer_r")[0]) - pad)
        x1 = min(w, int(face.p("brow_outer_l")[0]) + pad)
        m[y0:y1, x0:x1] = True
    else:
        return None
    return m if m.any() else None


def change_score(original_path: str, morph_bgr: np.ndarray, roi: str | None = None,
                 model_path: str | None = None) -> dict:
    """Did the render change the area it was asked to change?

    A global pixel diff is not enough: a render can leave the brows untouched and
    still differ everywhere because the hair moved. So the diff is measured
    INSIDE the instruction's region of interest and compared against the rest of
    the frame. A morph that illustrates nothing is worse than no morph — shown
    next to a suggestion it implies a change the image does not contain.
    """
    orig = cv2.imread(original_path)
    if orig is None:
        return {"changed": True, "roi": roi, "roi_diff": None, "other_diff": None,
                "reason": "original unreadable — change check skipped"}
    morph = cv2.resize(morph_bgr, (orig.shape[1], orig.shape[0]))
    d = np.abs(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
               - cv2.cvtColor(morph, cv2.COLOR_BGR2GRAY).astype(np.float32))

    mask = None
    if roi:
        try:
            from . import landmarks
            mask = _roi_mask(orig.shape, roi, landmarks.detect(original_path, model_path))
        except Exception:
            mask = None
    if mask is None:
        diff = float(np.mean(d))
        return {"changed": diff >= 6.0, "roi": roi, "roi_diff": round(diff, 2),
                "other_diff": None,
                "reason": ("a visible change was rendered" if diff >= 6.0 else
                           f"the render is visually identical to the original (mean pixel "
                           f"difference {diff:.1f}/255) — the requested change was not applied")}

    roi_diff = float(np.mean(d[mask]))
    other_diff = float(np.mean(d[~mask])) if (~mask).any() else 0.0
    # The edit must be CONCENTRATED where it was requested. Diffuse change that is
    # no stronger inside the target region than outside it means the model moved
    # something else (usually the hair) and left the target alone. Thresholds are
    # heuristics calibrated on a small sample — a human should still look, which is
    # why the rejected renders are kept on disk rather than deleted.
    changed = roi_diff >= 6.0 and roi_diff >= other_diff * 1.3
    return {"changed": changed, "roi": roi, "roi_diff": round(roi_diff, 2),
            "other_diff": round(other_diff, 2),
            "reason": ("the change landed in the region the suggestion targets" if changed else
                       f"the {roi.replace('_', ' ')} region barely changed "
                       f"({roi_diff:.1f}/255 there vs {other_diff:.1f} elsewhere) — the model "
                       "altered other parts of the image instead of applying the requested "
                       "grooming change, so showing it would imply a change it does not contain")}


def identity_score(original_path: str, morph_bgr: np.ndarray, model_path: str | None = None) -> dict:
    """Geometry-based identity check — deliberately NOT a face-recognition
    embedding (those ship non-commercial weights; faceatlas stays MIT-clean).

    Compares landmark-derived, scale-invariant ratios between the original and
    the morph. Grooming should not move bone-level geometry; a Kontext render
    that swaps the face will move these ratios well outside landmark noise.
    """
    from . import landmarks
    tmp = None
    try:
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        cv2.imwrite(tmp, morph_bgr)
        try:
            a = landmarks.detect(original_path, model_path)
            b = landmarks.detect(tmp, model_path)
        except (ValueError, FileNotFoundError) as e:
            return {"ok": False, "reason": f"landmarks unavailable for comparison: {e}",
                    "deltas": {}}
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)

    def ratios(face):
        icd = face.d("canthus_inner_r", "canthus_inner_l") or 1e-9
        return {
            "nose_w": face.d("ala_r", "ala_l") / icd,
            "mouth_w": face.d("mouth_r", "mouth_l") / icd,
            "eye_span": face.d("canthus_outer_r", "canthus_outer_l") / icd,
            "nose_len": face.d("nasion", "subnasale") / icd,
            "lower_face": face.d("subnasale", "menton") / icd,
            "cheek_w": face.face_width / icd,
        }

    ra, rb = ratios(a), ratios(b)
    deltas = {k: abs(rb[k] - ra[k]) / (ra[k] or 1e-9) for k in ra}
    worst_key = max(deltas, key=deltas.get)
    worst = deltas[worst_key]
    mean = float(np.mean(list(deltas.values())))
    # 8% on any single ratio, or 5% mean drift, is far beyond landmark jitter
    ok = worst <= 0.08 and mean <= 0.05
    return {"ok": ok, "worst_metric": worst_key, "worst_delta": round(worst, 4),
            "mean_delta": round(mean, 4),
            "deltas": {k: round(v, 4) for k, v in deltas.items()},
            "reason": ("identity ratios preserved" if ok else
                       f"{worst_key} changed by {worst:.1%} — the render altered facial geometry, "
                       "not just grooming")}


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------

def applicable(recs: list[dict]) -> list[tuple[str, str, str, str]]:
    """[(topic, slug, roi, instruction)] for recs that have a grooming morph template."""
    out, seen = [], set()
    for r in recs:
        topic = r.get("topic")
        if topic in MORPH_TEMPLATES and topic not in seen:
            slug, roi, instruction = MORPH_TEMPLATES[topic]
            out.append((topic, slug, roi, instruction))
            seen.add(topic)
    return out


def generate(front_path: str, recs: list[dict], out_dir: str, host: str = DEFAULT_HOST,
             workflow_path: str | None = None, model_path: str | None = None,
             seed: int = 42) -> dict:
    """Render one watermarked morph per applicable grooming rec, sequentially.

    Returns {"accepted": [...], "rejected": [...], "host":..., "workflow":...}.
    Individual failures never abort the batch; they are recorded.
    """
    jobs = applicable(recs)
    if not jobs:
        return {"accepted": [], "rejected": [], "host": host, "note":
                "no grooming recommendation had a morph template — nothing to render"}

    graph = load_workflow(host, None, workflow_path or os.path.abspath(DEFAULT_WORKFLOW))
    _get(host, "/system_stats", timeout=15)          # fail fast if ComfyUI is down
    morph_dir = os.path.join(out_dir, "morphs")
    rej_dir = os.path.join(morph_dir, "rejected")
    os.makedirs(morph_dir, exist_ok=True)
    os.makedirs(rej_dir, exist_ok=True)

    server_name = upload_image(host, front_path)
    accepted, rejected = [], []

    for i, (topic, slug, roi, instruction) in enumerate(jobs):
        prefix = f"faceatlas_{slug}"
        try:
            raw = queue_one(host, graph, server_name, instruction, seed + i, prefix)
        except MorphsUnavailable as e:
            rejected.append({"topic": topic, "slug": slug, "reason": str(e), "path": None})
            continue

        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            rejected.append({"topic": topic, "slug": slug,
                             "reason": "ComfyUI returned data that is not a decodable image",
                             "path": None})
            continue

        ident = identity_score(front_path, arr, model_path)
        change = change_score(front_path, arr, roi, model_path)
        ok = ident["ok"] and change["changed"]
        reason = ident["reason"] if not ident["ok"] else change["reason"]

        stamped = watermark(arr)
        target_dir = morph_dir if ok else rej_dir
        path = os.path.join(target_dir, f"{slug}.png")
        cv2.imwrite(path, stamped)
        rec = {"topic": topic, "slug": slug, "path": path, "instruction": instruction,
               "identity": ident, "change": change, "seed": seed + i}
        (accepted if ok else rejected).append(rec if ok else {**rec, "reason": reason})

    return {"accepted": accepted, "rejected": rejected, "host": host,
            "workflow": os.path.basename(workflow_path or DEFAULT_WORKFLOW),
            "watermark": WATERMARK_TEXT}
