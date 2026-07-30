"""Self-contained HTML report: disclaimer first, then measured -> cited norm -> verdict."""
from __future__ import annotations

import base64
import datetime
import html
import os
from dataclasses import dataclass

from .landmarks import Face
from .metrics import Finding


@dataclass
class FrontSection:
    face: Face
    findings: list
    overlay_png: str
    mirror_right_png: str
    mirror_left_png: str


@dataclass
class ProfileSection:
    pface: object            # profile.ProfileFace (kept untyped to avoid an import cycle)
    findings: list
    overlay_png: str

REFS = {
    "farkas1985": "Farkas LG et al. (1985). Vertical and horizontal proportions of the face… revision of neoclassical canons. <i>Plast Reconstr Surg</i> 75(3):328–38.",
    "farkas1994": "Farkas LG (1994). <i>Anthropometry of the Head and Face</i>, 2nd ed. Raven Press.",
    "khoshab2022": "Khoshab N et al. (2022). Historical Tools of Anthropometric Facial Assessment… <i>Aesthet Surg J</i> 42(1):NP1–NP10.",
    "wen2015": "Wen YF et al. (2015). Inter-Ethnic/Racial Facial Variations: A Systematic Review and Bayesian Meta-Analysis. <i>PLoS ONE</i> 10(8):e0134525.",
    "geniole2015": "Geniole SN et al. (2015). Evidence from Meta-Analyses of the Facial Width-to-Height Ratio… <i>PLoS ONE</i> 10(7):e0132726.",
    "bashour2007": "Bashour M, Geist C (2007). Is medial canthal tilt a powerful cue for facial attractiveness? <i>Ophthal Plast Reconstr Surg</i> 23(1):52–6.",
    "rhee2012": "Rhee SC, Woo KS, Kwon B (2012). Biometric study of eyelid shape and dimensions of different races… <i>Aesthetic Plast Surg</i> 36(5):1236–45.",
    "pallett2010": "Pallett PM, Link S, Lee K (2010). New “golden” ratios for facial beauty. <i>Vision Res</i> 50(2):149–54.",
    "naini2011": "Naini FB (2011). <i>Facial Aesthetics: Concepts &amp; Clinical Diagnosis</i>. Wiley-Blackwell.",
    "powell1984": "Powell N, Humphreys B (1984). <i>Proportions of the Aesthetic Face</i>. Thieme-Stratton.",
    "ricketts1968": "Ricketts RM (1968). Esthetics, environment, and the law of lip relation. <i>Am J Orthod</i> 54(4):272–89.",
    "rhodes1999": "Rhodes G et al. (1999). Facial symmetry and the perception of beauty. <i>Psychon Bull Rev</i> 5:659–69.",
}

DISCLAIMER = """faceatlas measures geometry in one photograph. It is not medical advice, not a diagnosis,
not a beauty score, and not a statement about your worth. The 'reference bands' below come from published
anthropometric literature whose own authors report that classical ideals fail in most real, attractive
faces (Farkas 1985; Khoshab 2022) and vary widely across ethnic groups (Wen 2015). Numbers outside a band
are observations, not problems. If anything here bothers you beyond curiosity, the right next step is a
clinician or simply closing the tab — not an app."""

GLOSSARY = [
    ("Landmark", "One of the 478 points MediaPipe FaceMesh places on a face. Every front-view "
                 "number here is arithmetic on landmark coordinates — nothing else."),
    ("Silhouette / leading edge", "The outline of the head against the background in a profile "
                                  "photo. The profile metrics are read off this curve, because the "
                                  "landmark model does not work on true side views."),
    ("Reference band", "A range taken from published measurements or a published aesthetic "
                       "proposal. It describes what has been measured in some population — it is "
                       "not a target and not a pass mark."),
    ("Credible interval (CrI)", "The Bayesian equivalent of a confidence interval, used by Wen "
                                "2015: the range the pooled population mean most plausibly lies "
                                "in. It is a range for the AVERAGE, not the range of normal people."),
    ("Canthus", "The corner of the eye. Inner canthi are the tear-duct corners; outer canthi are "
                "the temple-side corners. Canthal tilt is the angle between them."),
    ("Glabella", "The most forward point of the forehead between the brows."),
    ("Nasion", "The deepest point of the bridge of the nose, between the eyes."),
    ("Pronasale", "The tip of the nose."),
    ("Subnasale", "Where the base of the nose meets the upper lip."),
    ("Pogonion / menton", "The most forward point of the chin / the lowest point of the chin."),
    ("Cervical point", "Where the underside of the chin meets the front of the neck."),
    ("E-line (Ricketts)", "The straight line from nose tip to chin. Lip positions are described "
                          "as millimetres in front of or behind it."),
    ("fWHR", "Facial width-to-height ratio — cheekbone width divided by upper-face height. "
             "Widely studied, and its measured effects are much smaller than popular accounts "
             "suggest (Geniole 2015)."),
    ("Facial index", "Face length divided by face width; it names a face shape (long / oval / "
                     "round) and has no ideal value."),
    ("Neoclassical canon", "A Renaissance-era rule of proportion (equal fifths, equal thirds…). "
                           "Farkas measured real faces and found these canons fail in most of "
                           "them — which is why faceatlas reports deviation without calling it a "
                           "defect."),
    ("Proxy landmark", "A point used because the true anatomical one is not visible in a photo: "
                       "zygion (cheekbone), gonion (jaw corner) and trichion (hairline) are all "
                       "proxies here, so metrics using them are approximations."),
    ("Morph", "An AI-generated illustration of a grooming suggestion. Always watermarked "
              "SYNTHETIC; never a photograph of you and never a prediction."),
]

LIMITATIONS = [
    "Single 2D photo: head pose, lens focal length and lighting all shift the numbers.",
    "Soft-tissue landmarks from MediaPipe FaceMesh — no bone-truth; several points (zygion, gonion, trichion) are proxies.",
    "No neutral-head-position control, unlike clinical cephalometry.",
    "Reference bands are population descriptions, mostly from specific ethnic samples — they are not targets.",
]


def _b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def _card(fd: Finding) -> str:
    if fd.in_band is None:
        badge, cls = "descriptive", "desc"
    elif fd.in_band:
        badge, cls = "in reference band", "ok"
    else:
        badge, cls = "outside reference band", "note"
    cites = "".join(f'<a href="#ref-{c}">[{c}]</a> ' for c in fd.citation.split(";"))
    return f"""
    <div class="card {cls}">
      <div class="row"><span class="mname">{html.escape(fd.name)}</span><span class="badge">{badge}</span></div>
      <div class="val">{fd.display_value}</div>
      <div class="band">{html.escape(fd.band_label)} {cites}</div>
      <div class="verdict">{html.escape(fd.verdict)}</div>
      <div class="conf">{html.escape(fd.confidence)}</div>
    </div>"""


def norm_set_description(group: str | None, sex: str | None) -> str:
    """One honest sentence naming the reference-band set the report actually used."""
    from . import norms_wen2015
    if group is None:
        return ("Generic reference bands: classical anthropometric and aesthetic references "
                "(Farkas, Powell &amp; Humphreys, Ricketts, Naini, Pallett), plus Wen 2015's "
                "all-groups measured range for the profile metrics Wen covers. No ethnic norm "
                "set was selected — pass --norms to use one.")
    covered = norms_wen2015.coverage(group, sex)
    sex_txt = sex if sex else "male and female intervals merged (no --sex given)"
    return (f"Wen 2015 ethnicity-specific norms, self-declared group <b>{group}</b>, {sex_txt} — "
            f"applied to {len(covered)} profile metrics ({', '.join(covered)}). All other bands "
            "remain the generic classical references, because Wen 2015 reports absolute "
            "millimetre and angle measurements, not the dimensionless ratios computed from a "
            "single uncalibrated front photo.")


def build(subject: str, out_html: str, front: FrontSection | None = None,
          prof: ProfileSection | None = None, recs: list[dict] | None = None,
          norm_set: str | None = None, prose_pack: dict | None = None,
          morph_pack: dict | None = None) -> str:
    if front is None and prof is None:
        raise ValueError("report.build needs at least one of front/prof")
    recs = recs or []
    date = datetime.date.today().isoformat()

    all_findings = (front.findings if front else []) + (prof.findings if prof else [])
    used_refs = sorted({c for fd in all_findings for c in fd.citation.split(";")} | {"khoshab2022"})
    notes = (front.face.quality_notes if front else []) + (prof.pface.quality_notes if prof else [])
    quality = "".join(f"<li>{html.escape(q)}</li>" for q in notes) or "<li>No quality warnings.</li>"
    recs_html = "".join(
        f'<div class="rec"><b>{html.escape(r["topic"])}:</b> {html.escape(r["text"])} '
        f'<span class="because">— because: {html.escape(r["because"])}</span></div>' for r in recs)
    refs_html = "".join(f'<li id="ref-{k}">[{k}] {REFS[k]}</li>' for k in used_refs if k in REFS)
    lims = "".join(f"<li>{l}</li>" for l in LIMITATIONS)
    gloss = "".join(f"<dt>{html.escape(t)}</dt><dd>{html.escape(d)}</dd>" for t, d in GLOSSARY)

    front_html = ""
    if front:
        cards = "".join(_card(fd) for fd in front.findings)
        front_html = f"""
<h2>Measurement overlay — front</h2>
<div class="imgs">
  <figure><img src="data:image/png;base64,{_b64(front.overlay_png)}" alt="overlay">
  <figcaption>Detected landmarks: widths (green), eye lines &amp; fifths (blue), vertical proportions (purple)</figcaption></figure>
</div>

<h2>Front-view findings</h2>
<div class="grid">{cards}</div>

<h2>Symmetry — mirror composites</h2>
<div class="imgs">
  <figure><img src="data:image/png;base64,{_b64(front.mirror_right_png)}" alt="right composite">
  <figcaption>Your RIGHT side, mirrored</figcaption></figure>
  <figure><img src="data:image/png;base64,{_b64(front.mirror_left_png)}" alt="left composite">
  <figcaption>Your LEFT side, mirrored</figcaption></figure>
</div>
<ul><li>Every face differs between these two — that is normal (Rhodes 1999). They are here to show <i>where</i> your asymmetry number comes from.</li></ul>"""

    prose_html = ""
    if prose_pack and prose_pack.get("text"):
        paras = "".join(f"<p>{html.escape(p.strip())}</p>"
                        for p in prose_pack["text"].split("\n") if p.strip())
        saw = ("It was also shown the photo." if prose_pack.get("saw_image")
               else "It was NOT shown the photo — only the measurements above.")
        prose_html = f"""
<h2>In plain language</h2>
<div class="prose">{paras}</div>
<div class="conf">Written by <b>{html.escape(str(prose_pack.get('model')))}</b> running locally on
{html.escape(str(prose_pack.get('host')))} — no cloud service was contacted. {saw} It was permitted
only to restate and connect the findings above, and its output was machine-checked for numbers,
observations and terms that do not appear in those findings; text that fails that check is discarded
rather than shown. It is still generated text: the measurements above, not this section, are the
report.</div>"""

    morph_html = ""
    if morph_pack and (morph_pack.get("accepted") or morph_pack.get("rejected")):
        figs = "".join(
            f'<figure><img src="data:image/png;base64,{_b64(m["path"])}" alt="{html.escape(m["slug"])} morph">'
            f'<figcaption><b>{html.escape(m["topic"])}</b> — synthetic illustration'
            f'</figcaption></figure>' for m in morph_pack.get("accepted", []) if m.get("path"))
        rej = morph_pack.get("rejected", [])
        rej_html = ""
        if rej:
            items = "".join(f"<li><b>{html.escape(r['slug'])}</b>: {html.escape(r['reason'][:240])}</li>"
                            for r in rej)
            rej_html = (f"<p class=\"conf\">{len(rej)} render(s) were generated and then "
                        f"<b>discarded</b> because they failed the identity check or errored — "
                        f"they are not shown here (kept in <code>morphs/rejected/</code> for "
                        f"inspection):</p><ul>{items}</ul>")
        body = (f'<div class="imgs">{figs}</div>' if figs else
                "<p>No morph passed the identity check, so none is shown.</p>")
        morph_html = f"""
<h2>&quot;Show me&quot; — synthetic grooming illustrations</h2>
<div class="disclaimer"><b>Every image below is AI-generated and is NOT a photograph of you.</b>
They are watermarked SYNTHETIC for that reason. They illustrate the grooming suggestions above —
a local image model\u2019s guess at one version of that change, not a prediction of how you would
actually look, and not a target. Generated entirely on local hardware.</div>
{body}
{rej_html}"""

    prof_html = ""
    if prof:
        pcards = "".join(_card(fd) for fd in prof.findings)
        prof_html = f"""
<h2>Measurement overlay — profile</h2>
<div class="imgs">
  <figure><img src="data:image/png;base64,{_b64(prof.overlay_png)}" alt="profile overlay">
  <figcaption>Silhouette (yellow), E-line (green), facial plane (gray), nasofrontal rays (orange), submental line (pink)</figcaption></figure>
</div>

<h2>Profile-view findings</h2>
<div class="grid">{pcards}</div>"""

    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>faceatlas — {html.escape(subject)}</title>
<style>
:root{{color-scheme:dark}}
body{{margin:0;background:#101014;color:#e8e8ec;font-family:-apple-system,'Segoe UI',sans-serif;line-height:1.5}}
.wrap{{max-width:860px;margin:0 auto;padding:24px 16px}}
h1{{font-size:1.5em;margin:.2em 0}} h2{{font-size:1.15em;margin:1.6em 0 .5em;color:#9ad}}
.disclaimer{{background:#1c1c26;border-left:3px solid #9ad;border-radius:8px;padding:14px 16px;font-size:.95em;color:#c8c8d2}}
ul{{margin:.4em 0;padding-inline-start:20px}} li{{margin:.25em 0;font-size:.92em;color:#b8b8c2}}
.imgs{{display:flex;gap:12px;flex-wrap:wrap}} .imgs figure{{flex:1 1 240px;margin:0}}
.imgs img{{width:100%;border-radius:10px}} figcaption{{font-size:.85em;color:#99a;text-align:center;padding-top:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}}
.card{{background:#1a1a22;border-radius:10px;padding:12px 14px;border-top:2px solid #444}}
.card.ok{{border-top-color:#4a4}} .card.note{{border-top-color:#c93}} .card.desc{{border-top-color:#77c}}
.row{{display:flex;justify-content:space-between;gap:8px;align-items:baseline}}
.mname{{font-weight:600;font-size:.95em}} .badge{{font-size:.72em;color:#99a;white-space:nowrap}}
.val{{font-size:1.5em;font-weight:700;margin:4px 0}}
.band{{font-size:.82em;color:#9ad}} .band a{{color:#78b;text-decoration:none;font-size:.85em}}
.verdict{{font-size:.92em;margin-top:4px}}
.conf{{font-size:.8em;color:#889;margin-top:6px;border-top:1px solid #26262e;padding-top:6px}}
.rec{{background:#1a1a22;border-radius:8px;padding:10px 12px;margin:8px 0;font-size:.95em}}
.prose{{background:#1a1a22;border-radius:10px;padding:4px 16px;font-size:.97em}}
.prose p{{margin:.8em 0}}
.gloss{{margin:.4em 0}} .gloss dt{{font-weight:600;font-size:.92em;margin-top:.7em;color:#cdd}}
.gloss dd{{margin:.15em 0 0 0;font-size:.88em;color:#b8b8c2}}
.because{{color:#889;font-size:.85em}}
footer{{color:#667;font-size:.8em;margin-top:32px;text-align:center}}
</style></head><body><div class="wrap">
<h1>faceatlas report — {html.escape(subject)}</h1>
<div style="color:#889;font-size:.9em">{date} · geometry-only analysis · runs 100% locally · MIT open source</div>

<h2>Read this first</h2>
<div class="disclaimer">{DISCLAIMER}</div>

<h2>Which reference bands this report used</h2>
<div class="disclaimer">{norm_set or norm_set_description(None, None)}</div>

<h2>Limitations of this analysis</h2>
<ul>{lims}</ul>
<h2>Photo quality flags</h2>
<ul>{quality}</ul>
{front_html}
{prof_html}
{prose_html}
<h2>Suggestions (grooming &amp; photography only)</h2>
{recs_html}
{morph_html}

<h2>Glossary</h2>
<dl class="gloss">{gloss}</dl>

<h2>References</h2>
<ul>{refs_html}</ul>
<footer>faceatlas · no scores, no cloud, no surgery talk · generated locally</footer>
</div></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w") as fh:
        fh.write(html_doc)
    return out_html
