"""s04 ingest: the system's ingest path, applied to the raw PDFs with no access to the truth. Page split ->
OCR of image regions (RapidOCR with retries; EasyOCR as the independent OCR for the shadow capture) ->
S1 + S2 + S3 detection -> union -> P1/P2 policy -> true burn-in + rebuilt text layer -> masked PDFs and a
manifest of every decision (value hashes only)."""
from __future__ import annotations

import hashlib
import hmac
import io
import os

from . import backend, deps
from .common import (PLACEHOLDER, POLICIES, dump, load, mode_dir, real_backend, union_box, work_dir)

PSEUDO_KEY = hashlib.sha256(b"ap-twogate-pseudonym-key-" + os.environ.get("AP_RUN_ID", "local").encode()).digest()
PRIORITY = {"S1": 3, "S3": 2, "S2": 1}


# ------------------------------------------------------------------ geometry for spans
def _line_subbox(line, s, e):
    """Box of characters [s, e) of a line (line-local offsets): char boxes on text layers, word boxes or
    interpolation along the OCR quad on image lines."""
    if line.get("chars"):
        bs = [line["chars"][k] for k in range(max(0, s), min(e, len(line["chars"])))]
        return union_box(bs)
    if line.get("words"):
        bs = []
        for w in line["words"]:
            if w["end"] > s and w["start"] < e:
                xs = [p[0] for p in w["quad"]]
                ys = [p[1] for p in w["quad"]]
                bs.append([min(xs), min(ys), max(xs), max(ys)])
        if bs:
            return union_box(bs)
    q = line.get("quad")
    if not q:
        return line.get("rect")
    L = max(len(line["text"]), 1)
    f0, f1 = max(0, s) / L, min(e, L) / L
    p0, p1, p2, p3 = q
    def lerp(a, b, t):
        return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    pts = [lerp(p0, p1, f0), lerp(p0, p1, f1), lerp(p3, p2, f1), lerp(p3, p2, f0)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def span_boxes(lines, starts, s, e):
    """Per-line boxes covering page-text offsets [s, e)."""
    out = []
    for ln, st in zip(lines, starts):
        lo, hi = max(s, st), min(e, st + len(ln["text"]))
        if lo < hi:
            b = _line_subbox(ln, lo - st, hi - st)
            if b:
                out.append({"box": [round(v, 2) for v in b], "src": ln["src"]})
    return out


def _to_page(quad, rect, size):
    sx = (rect[2] - rect[0]) / size[0]
    sy = (rect[3] - rect[1]) / size[1]
    return [[rect[0] + x * sx, rect[1] + y * sy] for x, y in quad]


def _qbox(q):
    xs, ys = [p[0] for p in q], [p[1] for p in q]
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


# ------------------------------------------------------------------ policies
def pseudonym(kind: str, value: str) -> str:
    from .common import norm_text
    n = int(hmac.new(PSEUDO_KEY, norm_text(value).encode(), hashlib.sha256).hexdigest(), 16) % 10000
    return f"{'Person' if kind == 'PERSON' else 'Address'}-{n:04d}"


def replacement(policy: str, typ: str, value: str) -> str | None:
    if policy == "P0":
        return None
    if policy == "P1":
        return "[REDACTED]"
    if typ in ("ORG", "LOCATION"):
        return None
    if policy == "P3":                       # amendment A4: matched typed redaction, no pseudonyms
        return PLACEHOLDER.get(typ, f"[{typ}]")
    if typ in ("PERSON", "ADDRESS"):
        return pseudonym(typ, value)
    return PLACEHOLDER.get(typ, f"[{typ}]")


def merge_spans(spans):
    """Union of overlapping spans; the longest span gives the type (ties: S1 > S3 > S2)."""
    spans = sorted(spans, key=lambda x: (x["page"], x["start"], -x["end"]))
    out = []
    for s in spans:
        if out and s["page"] == out[-1]["page"] and s["start"] < out[-1]["end"]:
            cur = out[-1]
            cur["members"].append(s)
            cur["end"] = max(cur["end"], s["end"])
        else:
            out.append({"page": s["page"], "start": s["start"], "end": s["end"], "members": [s]})
    for m in out:
        best = max(m["members"], key=lambda x: (x["end"] - x["start"], PRIORITY.get(x["src"], 0)))
        m["type"] = best["type"]
        m["srcs"] = sorted({x["src"] for x in m["members"]})
        del m["members"]
    return out


def apply_text(text: str, repl: list[tuple[int, int, str]]) -> str:
    out, pos = [], 0
    for s, e, r in sorted(repl):
        if s < pos:
            continue
        out.append(text[pos:s])
        out.append(r)
        pos = e
    out.append(text[pos:])
    return "".join(out)


# ------------------------------------------------------------------ per document
def _extract_pages_real(pdf_path):
    """Raw page model from the PDF only: text lines (with char boxes) and image regions."""
    import pymupdf
    from PIL import Image
    from .render import extract_text_lines
    doc = pymupdf.open(pdf_path)
    pages, units = [], []
    for pi, page in enumerate(doc):
        tl = extract_text_lines(page)
        for ln in tl:
            ln["src"] = "text"
        nchars = sum(len(l["text"].strip()) for l in tl)
        kind = "text" if nchars >= 50 else "image"
        k = 0
        for img in page.get_images(full=True):
            xref = img[0]
            info = doc.extract_image(xref)
            im = Image.open(io.BytesIO(info["image"]))
            if im.size[0] <= 120 or im.size[1] <= 120:
                continue
            for r in page.get_image_rects(xref):
                units.append({"unit": f"{os.path.basename(pdf_path)[:-4]}_{pi}_{k}", "page": pi,
                              "rect": [round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)],
                              "size": list(im.size), "img": im, "page_kind": kind})
                k += 1
        pages.append({"page": pi, "kind": kind, "lines": tl, "w": page.rect.width, "h": page.rect.height})
    return doc, pages, units


def _ocr_units(units, be, real):
    """Ingest OCR and independent OCR for every image unit; quads mapped to page coordinates."""
    for u in units:
        if real:
            lines, tries = be.ocr_ingest(u["img"])
            ind = be.ocr_indep(u["img"])
            size = u["size"]
        else:
            lines, tries = be.ocr_ingest_unit(u)
            ind = be.ocr_indep_unit(u)
            size = None
        plain = tries[0].pop("plain", []) if tries else []
        for ln in lines + ind + plain:
            if size:
                ln["quad"] = _to_page(ln["quad"], u["rect"], size)
                for w in ln.get("words") or []:
                    w["quad"] = _to_page(w["quad"], u["rect"], size)
            ln["rect"] = _qbox(ln["quad"])
            ln["src"] = u["unit"]
        lines.sort(key=lambda l: (l["rect"][1], l["rect"][0]))
        ind.sort(key=lambda l: (l["rect"][1], l["rect"][0]))
        u["ocr"], u["tries"], u["indep"], u["plain"] = lines, tries, ind, plain


def process_doc(doc_id, mode, be, real, standin_docs=None, pdf_path=None, out_dir=None, policies=None,
                standin_pages=None):
    """pdf_path / out_dir / policies / standin_pages: used by the VRDU real-scan check (s09b) to run the same
    ingest path on an external PDF; the defaults are the study corpus."""
    wd = work_dir(mode)
    out_dir = out_dir or wd
    policies = policies or POLICIES
    if real:
        pdf, pages, units = _extract_pages_real(str(pdf_path or (wd / "raw" / f"{doc_id}.pdf")))
    elif standin_pages is not None:
        pages, units, pdf = standin_pages, [], None
    else:
        vd = standin_docs[doc_id]
        from .render import _render_standin  # noqa: F401  (layout already in vd)
        pages, units = [], []
        tu = {u["unit"]: u for u in load(mode_dir(mode) / "units.json.gz", []) if u["doc"] == doc_id}
        for pi, pg in enumerate(vd["pages"]):
            tl = [dict(l, src="text") for l in pg["lines"]]
            pages.append({"page": pi, "kind": "text" if tl else "image", "lines": tl, "w": 612.0, "h": 792.0})
            for uid in pg["image_units"]:
                units.append(dict(tu[uid]))
        pdf = None
    _ocr_units(units, be, real)
    # page model: text lines, then OCR lines of the page's units (top to bottom)
    for pg in pages:
        pg["lines"] = list(pg["lines"]) + [l for u in units if u["page"] == pg["page"] for l in u["ocr"]]
    det, ens_all, orgloc_all = {"S1": [], "S2": [], "S3": []}, [], []
    page_text = {}
    for pg in pages:
        text = "\n".join(l["text"] for l in pg["lines"])
        page_text[pg["page"]] = text
        starts, pos = [], 0
        for l in pg["lines"]:
            starts.append(pos)
            pos += len(l["text"]) + 1
        pg["starts"] = starts
        raw = {"S1": be.s1.detect(text), "S2": be.s2(text), "S3": be.s3(text)}
        for src, sp in raw.items():
            for s in sp:
                s["page"] = pg["page"]
                s["text"] = text[s["start"]:s["end"]]
                s["boxes"] = span_boxes(pg["lines"], starts, s["start"], s["end"])
                det[src].append(s)
        ol = be.orgloc(text)
        for s in ol:
            s["page"] = pg["page"]
        orgloc_all += ol
        for m in merge_spans([dict(s) for src in raw for s in raw[src] if s["type"] not in ("ORG", "LOCATION")]):
            m["text"] = text[m["start"]:m["end"]]
            m["boxes"] = span_boxes(pg["lines"], starts, m["start"], m["end"])
            ens_all.append(m)
    for n, m in enumerate(ens_all):
        m["id"] = f"{doc_id}:e{n}"
        m["value_sha"] = hashlib.sha256(m["text"].encode()).hexdigest()[:16]
        for pol in ("P1", "P2", "P3"):
            m[f"repl_{pol}"] = replacement(pol, m["type"], m["text"])
    # P1 also masks ORG/LOCATION spans
    p1_extra = []
    for s in orgloc_all:
        if not any(m["page"] == s["page"] and m["start"] < s["end"] and s["start"] < m["end"] for m in ens_all):
            pg = pages[s["page"]]
            s["text"] = page_text[s["page"]][s["start"]:s["end"]]
            s["boxes"] = span_boxes(pg["lines"], pg["starts"], s["start"], s["end"])
            s["repl_P1"] = "[REDACTED]"
            p1_extra.append(s)
    masked = {}
    for pol in policies:
        reps = {}
        if pol != "P0":
            for m in ens_all:
                r = m.get(f"repl_{pol}")
                if r is not None:
                    reps.setdefault(m["page"], []).append((m["start"], m["end"], r, m["boxes"]))
            if pol == "P1":
                for s in p1_extra:
                    reps.setdefault(s["page"], []).append((s["start"], s["end"], s["repl_P1"], s["boxes"]))
        if real:
            masked[pol] = _mask_pdf_real(pdf, pages, units, reps, pol, str(out_dir / f"{pol}" / f"{doc_id}.pdf"))
        else:
            masked[pol] = _mask_standin(pages, reps)
    rec = {"doc": doc_id,
           "pages": [{"page": p["page"], "kind": p["kind"],
                      "lines": [{"text": l["text"], "rect": [round(v, 2) for v in l["rect"]], "src": l["src"],
                                 **({"conf": round(l["conf"], 3)} if "conf" in l else {}),
                                 **({"quad": [[round(a, 2), round(b, 2)] for a, b in l["quad"]]} if l.get("quad") else {})}
                                for l in p["lines"]]} for p in pages],
           "units": [{"unit": u["unit"], "page": u["page"], "rect": u["rect"], "tries": u["tries"],
                      "plain": _lines_slim(u["plain"]),
                      "indep": [{"text": l["text"], "rect": l["rect"], "conf": round(l["conf"], 3),
                                 "quad": [[round(a, 2), round(b, 2)] for a, b in l["quad"]],
                                 "words": [{"start": w["start"], "end": w["end"],
                                            "quad": [[round(a, 2), round(b, 2)] for a, b in w["quad"]]}
                                           for w in l.get("words") or []]} for l in u["indep"]]}
                     for u in units],
           "det": {k: [_slim(s) for s in v] for k, v in det.items()},
           "ens": [_slim(m) for m in ens_all], "p1_extra": [_slim(s) for s in p1_extra],
           "masked": masked}
    if pdf is not None:
        pdf.close()
    return rec


def _slim(s):
    keep = ("id", "page", "start", "end", "type", "src", "srcs", "score", "text", "boxes", "repl_P1", "repl_P2",
            "value_sha")
    return {k: s[k] for k in keep if k in s}


def _lines_slim(lines):
    return [{"text": l["text"], "rect": l["rect"], "conf": round(l.get("conf", 0.0), 3)} for l in lines]


def _mask_standin(pages, reps):
    out = []
    for pg in pages:
        r = reps.get(pg["page"], [])
        lines = []
        for ln, st in zip(pg["lines"], pg["starts"]):
            loc = []
            for s, e, rep, _ in r:
                lo, hi = max(s, st), min(e, st + len(ln["text"]))
                if lo < hi:
                    loc.append((lo - st, hi - st, rep if s >= st else ""))
            lines.append({"text": apply_text(ln["text"], loc), "rect": ln["rect"], "src": ln["src"]})
        out.append({"page": pg["page"], "lines": lines})
    return out


def _mask_pdf_real(pdf, pages, units, reps, pol, out_path):
    """Copy the raw PDF; burn in every masked span (text and image pixels); write the replacement text at
    the span; write the (masked) OCR text of every image region as invisible text at its own line positions;
    return the masked PDF's text lines (what the chunker sees)."""
    import pymupdf
    from .render import extract_text_lines
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc = pymupdf.open()
    doc.insert_pdf(pdf)
    sans = str(deps.font_path("sans"))
    for pg in pages:
        page = doc[pg["page"]]
        r = reps.get(pg["page"], [])
        for s, e, rep, boxes in r:
            for b in boxes:
                page.add_redact_annot(pymupdf.Rect(*b["box"]))
        if r:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        # replacement text for text-layer spans
        for s, e, rep, boxes in r:
            tb = [b for b in boxes if b["src"] == "text"]
            if tb and rep:
                b = tb[0]["box"]
                fs = max(4.0, min(9.0, (b[3] - b[1]) * 0.75))
                page.insert_text((b[0], b[3] - (b[3] - b[1]) * 0.2), rep, fontsize=fs, fontname="tgdvs",
                                 fontfile=sans)
        # OCR text of image regions, masked, invisible, at each line's position
        for ln, st in zip(pg["lines"], pg["starts"]):
            if ln["src"] == "text":
                continue
            loc = []
            for s, e, rep, _ in r:
                lo, hi = max(s, st), min(e, st + len(ln["text"]))
                if lo < hi:
                    loc.append((lo - st, hi - st, rep if s >= st else ""))
            t = apply_text(ln["text"], loc)
            if not t.strip():
                continue
            b = ln["rect"]
            fs = max(4.0, min(12.0, (b[3] - b[1]) * 0.7))
            page.insert_text((b[0], b[3] - (b[3] - b[1]) * 0.25), t, fontsize=fs, fontname="tgdvs",
                             fontfile=sans, render_mode=3)
    doc.save(out_path, garbage=3, deflate=True)
    out = []
    for pg in pages:
        tl = extract_text_lines(doc[pg["page"]])
        out.append({"page": pg["page"], "lines": [{"text": l["text"], "rect": l["rect"]} for l in tl]})
    doc.close()
    return out


# ------------------------------------------------------------------ stage
def run(ctx) -> dict:
    from . import plan as planmod
    from .render import load_truth
    deps.ensure()
    mode = ctx.mode
    real = real_backend()
    be = backend.get()
    docs = planmod.docs_for(mode)
    from .render import ensure_raw
    ensure_raw(mode)
    standin = None if real else load(work_dir(mode) / "standin_docs.json.gz")
    cache = work_dir(mode) / "ingest"
    cache.mkdir(exist_ok=True)
    recs = []
    for k, d in enumerate(docs):
        if ctx.hb:
            ctx.hb.touch(stage="s04_ingest", done=k, total=len(docs))
        cp = cache / f"{d['doc_id']}.json.gz"
        rec = load(cp)
        if rec is None:
            rec = process_doc(d["doc_id"], mode, be, real, standin)
            dump(cp, rec)
        recs.append(rec)
    md = mode_dir(mode)
    dump(md / "ingest.json.gz", recs)
    truth, distract, _ = load_truth(mode)
    from . import score
    resid = score.residual_after_burnin(recs, truth)
    rep = score.detection_summary(recs, truth, distract)
    return {"docs": len(recs), "ens_spans": sum(len(r["ens"]) for r in recs),
            "units": sum(len(r["units"]) for r in recs), "residual_truth_values": resid["residual"],
            "residual_examples": resid["examples"][:5], "masked_truth_checked": resid["checked"],
            "ensemble_recall": rep["ensemble_recall"], "ensemble_precision": rep["ensemble_precision"]}


def gate_check(ctx, m) -> list[str]:
    fails = []
    if m["residual_truth_values"]:
        fails.append(f"{m['residual_truth_values']} masked truth values still extractable from masked text layers, "
                     f"e.g. {m['residual_examples'][:2]}")
    if m["docs"] == 0:
        fails.append("no documents ingested")
    return fails


def coverage(ctx, mode):
    from .render import coverage as rc
    return rc(ctx, mode)


def ensure_masked(mode) -> int:
    """Re-create missing masked PDFs (relaunch on a new instance) by re-running the ingest for those docs."""
    if not real_backend():
        return 0
    from . import plan as planmod
    from .render import ensure_raw
    ensure_raw(mode)
    wd = work_dir(mode)
    be = backend.get()
    n = 0
    for d in planmod.docs_for(mode):
        if not all((wd / pol / f"{d['doc_id']}.pdf").exists() for pol in POLICIES):
            process_doc(d["doc_id"], mode, be, True)
            n += 1
    return n


def load_ingest(mode):
    return load(mode_dir(mode) / "ingest.json.gz", [])
