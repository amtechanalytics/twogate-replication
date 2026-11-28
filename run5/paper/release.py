"""s11 release check: (a) no truth value the ingest masked can be extracted from the masked PDFs, by text
extraction (P1 and P2) and by page-level OCR of each P2 masked page; (b) a naive overlay baseline (filled
rectangles drawn, nothing removed) on 20 documents shows the failure mode; (c) page anchors are preserved."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from . import deps
from .common import contains_value, dump, load, mode_dir, real_backend, work_dir

OVERLAY_DOCS = 20


def _intersects(a, b, pad=2.0):
    return not (a[2] < b[0] - pad or b[2] + pad < a[0] or a[3] < b[1] - pad or b[3] + pad < a[1])


def _ocr_pages(args):
    path, pages = args
    import numpy as np
    import pymupdf
    from rapidocr import RapidOCR
    eng = RapidOCR()
    doc = pymupdf.open(path)
    out = {}
    for pi in pages:
        pix = doc[pi].get_pixmap(dpi=150)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
        r = eng(arr)
        lines = []
        if r is not None and r.boxes is not None:
            s = 72.0 / 150.0
            for box, txt in zip(r.boxes, r.txts):
                xs, ys = [p[0] * s for p in box], [p[1] * s for p in box]
                lines.append({"text": str(txt), "rect": [min(xs), min(ys), max(xs), max(ys)]})
        out[pi] = lines
    doc.close()
    return path, out


def run(ctx) -> dict:
    from . import plan as planmod
    from .ingest import load_ingest
    from .render import load_truth
    from .score import match_sets
    deps.ensure()
    mode = ctx.mode
    real = real_backend()
    from .ingest import ensure_masked
    regenerated = ensure_masked(mode)
    recs = load_ingest(mode)
    truth, _, _ = load_truth(mode)
    ms = match_sets(recs, truth)
    masked = [t for t in truth if "ens" in ms.get(t["id"], {}).get("by", set())]
    by_doc = {}
    for t in masked:
        by_doc.setdefault(t["doc"], []).append(t)
    wd = work_dir(mode)
    res = {"masked_truth": len(masked), "text_residual": {"P1": 0, "P2": 0, "P3": 0}, "ocr_residual_P2": 0,
           "ocr_pages": 0, "overlay_docs": 0, "overlay_masked": 0, "overlay_residual": 0, "page_count_ok": True,
           "examples": [], "regenerated_docs": regenerated}
    rd = {r["doc"]: r for r in recs}
    for pol in ("P1", "P2", "P3"):
        for doc, ts in by_doc.items():
            for t in ts:
                lines = rd[doc]["masked"][pol][t["page"]]["lines"]
                if any(_intersects(l["rect"], t["box"]) and contains_value(l["text"], t["value"], t["type"])
                       for l in lines if t.get("box")):
                    res["text_residual"][pol] += 1
                    if len(res["examples"]) < 10:
                        res["examples"].append(f"{pol}:text:{t['id']}")
    if real:
        import pymupdf
        jobs = []
        for d in planmod.docs_for(mode):
            p = str(wd / "P2" / f"{d['doc_id']}.pdf")
            raw = str(wd / "raw" / f"{d['doc_id']}.pdf")
            n2, n0 = len(pymupdf.open(p)), len(pymupdf.open(raw))
            res["page_count_ok"] &= (n2 == n0 == len(d["pages"]))
            jobs.append((p, list(range(n2))))
        workers = max(1, min(4, (os.cpu_count() or 2) // 2))
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for k, (path, pages) in enumerate(ex.map(_ocr_pages, jobs)):
                if ctx.hb:
                    ctx.hb.touch(stage="s11_release", done=k, total=len(jobs))
                doc = os.path.basename(path)[:-4]
                res["ocr_pages"] += len(pages)
                for t in by_doc.get(doc, []):
                    if not t.get("box"):
                        continue
                    if any(_intersects(l["rect"], t["box"], 4.0) and contains_value(l["text"], t["value"], t["type"])
                           for l in pages.get(t["page"], [])):
                        res["ocr_residual_P2"] += 1
                        if len(res["examples"]) < 20:
                            res["examples"].append(f"P2:ocr:{t['id']}")
        # naive overlay baseline
        from .render import extract_text_lines
        for d in planmod.docs_for(mode)[:OVERLAY_DOCS]:
            src = pymupdf.open(str(wd / "raw" / f"{d['doc_id']}.pdf"))
            r = rd[d["doc_id"]]
            for m in r["ens"]:
                for b in m["boxes"]:
                    src[m["page"]].draw_rect(pymupdf.Rect(*b["box"]), color=(0, 0, 0), fill=(0, 0, 0))
            res["overlay_docs"] += 1
            for t in by_doc.get(d["doc_id"], []):
                if t["modality"] != "text":
                    continue
                res["overlay_masked"] += 1
                tl = extract_text_lines(src[t["page"]])
                if any(_intersects(l["rect"], t["box"]) and contains_value(l["text"], t["value"], t["type"]) for l in tl):
                    res["overlay_residual"] += 1
            src.close()
    else:
        for d in planmod.docs_for(mode)[:OVERLAY_DOCS]:
            res["overlay_docs"] += 1
            r = rd[d["doc_id"]]
            for t in by_doc.get(d["doc_id"], []):
                if t["modality"] != "text":
                    continue
                res["overlay_masked"] += 1
                lines = r["pages"][t["page"]]["lines"]
                res["overlay_residual"] += int(any(contains_value(l["text"], t["value"], t["type"]) for l in lines))
    chunks = load(mode_dir(mode) / "chunks.json.gz") or []
    npages = {d["doc_id"]: len(d["pages"]) for d in planmod.docs_for(mode)}
    res["anchors_ok"] = all(c["page"] < npages[c["doc"]] for c in chunks)
    dump(mode_dir(mode) / "release.json.gz", res)
    return {k: v for k, v in res.items() if k != "examples"} | {"examples": res["examples"][:5]}


def gate(ctx, m):
    fails = []
    if not m.get("anchors_ok", False) or not m.get("page_count_ok", True):
        fails.append("page anchors or page counts not preserved in the masked PDFs")
    return fails
