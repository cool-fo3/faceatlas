"""Optional local-LLM prose section (`--prose`, off by default).

The prose is allowed to do exactly one thing: restate and connect findings that
faceatlas already measured. It may not introduce a measurement, a judgement, a
diagnosis, or any advice outside the grooming/photography scope.

That is enforced twice, because a prompt alone is not enforcement:
  1. The prompt template hard-forbids new claims and ships only the findings.
  2. validate() rejects the output if it contains any number that is not present
     in the findings (values, band bounds, or counts), any forbidden term, or any
     score/ranking language. Rejected prose is DROPPED — the report renders
     without it rather than with unverified text.

Inference is local: an Ollama server on the LAN/tailnet (default the fleet's GPU
box). No cloud API is ever called. By default only the findings TEXT is sent —
not the photo — because a vision model shown the photo will describe things the
metrics never measured, which is precisely what the validator must reject.
`send_image=True` opts into the vision path for those who want it.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request

DEFAULT_HOST = os.environ.get("FACEATLAS_OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = "qwen3:32b"              # text path; think:false honored
DEFAULT_VISION_MODEL = "haervwe/GLM-4.6V-Flash-9B:latest"

FORBIDDEN_TERMS = [
    "surgery", "surgical", "surgeon", "filler", "botox", "implant", "rhinoplasty",
    "septoplasty", "genioplasty", "medication", "minoxidil", "finasteride",
    "mewing", "orthotropic", "jaw exercise", "chewing gum for jaw",
    "attractive", "attractiveness", "beauty score", "rating", "rated", "score",
    "ugly", "flaw", "defect", "abnormal", "deformity", "correct this", "fix this",
]

PROMPT = """You are writing one short section of a factual geometry report. \
You are given every finding that was measured. Your ONLY job is to restate and \
connect these findings in plain, calm prose.

ABSOLUTE RULES — breaking any one makes your output unusable:
1. Do NOT introduce any number that is not in the findings below. Not one.
2. Do NOT describe any facial feature that is not in the findings below. You \
cannot see this person; you have only these measurements.
3. Do NOT rate, score, rank, or judge. No "attractive", no "flaw", no "should".
4. Do NOT mention surgery, fillers, medication, injections, or exercises.
5. Do NOT invent norms, ideals, or averages beyond the reference bands given.
6. Write 2 short paragraphs, 60-110 words total. No headings, no bullet points, \
no preamble like "Here is". Start directly with the content.
7. Prefer describing the PATTERN across findings (what is consistent, what is \
mixed) over listing values one by one. Mention at most 3 numbers.

FINDINGS:
{findings}

QUALITY CAVEATS THAT APPLY:
{caveats}

Write the two paragraphs now."""


class ProseUnavailable(RuntimeError):
    """Ollama unreachable / model missing / generation failed."""


def _findings_block(findings: list) -> str:
    lines = []
    for fd in findings:
        band = f"reference band {fd.band[0]} to {fd.band[1]}" if fd.band else "descriptive only, no band"
        lines.append(f"- {fd.name}: measured {fd.display_value}; {band}; verdict: {fd.verdict}")
    return "\n".join(lines)


def _numbers(text: str) -> list[str]:
    """Every numeric token, normalized (sign dropped, trailing zeros trimmed)."""
    out = []
    for raw in re.findall(r"\d+(?:\.\d+)?", text):
        n = raw.rstrip("0").rstrip(".") if "." in raw else raw
        out.append(n or "0")
    return out


def allowed_numbers(findings: list) -> set[str]:
    """Numbers the prose is permitted to use: measured values, band bounds, and
    the small integers needed for ordinary sentences."""
    ok: set[str] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                    "100", "2026"}
    def add(v):
        for form in (f"{v}", f"{abs(v)}", f"{round(abs(v))}", f"{abs(v):.1f}", f"{abs(v):.2f}"):
            ok.update(_numbers(form))
    for fd in findings:
        add(fd.value)
        if fd.band:
            add(fd.band[0])
            add(fd.band[1])
    ok.add(str(len(findings)))
    return ok


def validate(text: str, findings: list) -> tuple[bool, str]:
    """True only if the prose invents nothing. Returns (ok, reason)."""
    if not text or len(text.split()) < 25:
        return False, "too short to be the requested section"
    if len(text.split()) > 260:
        return False, "far longer than the requested 60-110 words"

    low = text.lower()
    for term in FORBIDDEN_TERMS:
        if term in low:
            return False, f"contains forbidden term {term!r}"

    ok_nums = allowed_numbers(findings)
    bad = sorted({n for n in _numbers(text) if n not in ok_nums})
    if bad:
        return False, f"contains number(s) absent from the findings: {', '.join(bad)}"

    # a measurement claim needs a unit; units are only legitimate next to allowed
    # numbers, which the check above already constrained — so only bare invented
    # comparatives remain to catch
    for phrase in ("i can see", "in the photo", "your photo shows", "appears to be",
                   "looks like", "you look"):
        if phrase in low:
            return False, f"claims to observe the photo directly ({phrase!r})"
    return True, "ok"


def _post(host: str, payload: dict, timeout: int) -> dict:
    req = urllib.request.Request(
        host.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ProseUnavailable(f"cannot reach Ollama at {host}: {e}") from e


def generate(findings: list, caveats: list[str], host: str = DEFAULT_HOST,
             model: str | None = None, image_path: str | None = None,
             attempts: int = 2, timeout: int = 600) -> dict:
    """Generate + validate prose. Returns {"text","model","host","attempts"} or
    raises ProseUnavailable. Validation failures are retried, then given up on."""
    model = model or (DEFAULT_VISION_MODEL if image_path else DEFAULT_MODEL)
    prompt = PROMPT.format(
        findings=_findings_block(findings),
        caveats="\n".join(f"- {c}" for c in caveats) or "- none recorded",
    )
    payload = {
        "model": model, "prompt": prompt, "stream": False, "think": False,
        "options": {"num_predict": 400, "temperature": 0.3, "top_p": 0.9},
    }
    if image_path:
        with open(image_path, "rb") as fh:
            payload["images"] = [base64.b64encode(fh.read()).decode()]

    reasons = []
    for i in range(attempts):
        data = _post(host, payload, timeout)
        text = (data.get("response") or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        if not text:
            reasons.append("model returned no visible text (thinking-only output?)")
            continue
        ok, reason = validate(text, findings)
        if ok:
            return {"text": text, "model": model, "host": host, "attempts": i + 1,
                    "saw_image": bool(image_path)}
        reasons.append(reason)
        payload["options"]["temperature"] = 0.15
        payload["prompt"] = prompt + (
            f"\n\nYour previous attempt was REJECTED because it {reason}. "
            "Write it again, obeying every rule.")
    raise ProseUnavailable("prose failed validation and was dropped: " + "; ".join(reasons))
