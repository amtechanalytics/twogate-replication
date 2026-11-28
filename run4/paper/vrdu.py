"""s09b VRDU real-scan check (approach amendment A1): the unchanged ingest path (OCR, S1 + S2 + S3, P2 burn-in)
and the unchanged shadow capture (Privacy Filter over the shared and the independent OCR text) run over a seeded
sample of real scanned filings from the VRDU Registration Forms set. Truth is the dataset's own annotation of
two fields: signer_name (a person) and registration_num (a registry identifier). Readings are descriptive:
recall by field and page type (text layer / image only), OCR read rate, burn-in residuals (at the annotated box,
by text extraction and by page OCR of the masked page; and anywhere on the masked page), and the estimators."""
from __future__ import annotations

import gzip
import json
import multiprocessing
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import backend, deps, ingest
from .common import (SEED, digits, dump, fake_vendor, load, mode_dir, norm_text, partial_ratio, real_backend,
                     union_box, work_dir)

SAMPLE = {"pilot": 4, "canary": 20, "full": 400}
FIELDS = {"signer_name": "PERSON", "registration_num": "REGNO"}
SUBDIR = ("registration-form", "main")
PAD = 3.0


# ------------------------------------------------------------------ data
def root():
    from rh import datapins
    return datapins.path("vrdu").joinpath(*SUBDIR)


def rows():
    with gzip.open(root() / "dataset.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def template(row) -> str:
    return row["filename"][:-4].rsplit("_", 1)[-1]


def _combos(row):
    fs = {a[0] for a in row["annotations"] if a[0] in FIELDS and a[1]}
    return {(template(row), f) for f in fs}


def sample(mode, data=None):
    """Seeded sample (fixed before the run). Full = the first 400 filings of one seeded shuffle of the filings
    that carry at least one of the two fields; pilot = the fewest leading filings of that order that cover every
    (template, field) combination of the full sample, filled to 4; canary = pilot plus the next filings to 20.
    Returns row indices; every smaller sample is a subset of the full one."""
    data = data if data is not None else rows()
    elig = [i for i, r in enumerate(data) if _combos(r)]
    rng = random.Random(SEED + 77)
    rng.shuffle(elig)
    full = elig[:SAMPLE["full"]]
    if mode == "full":
        return full
    need = set().union(*[_combos(data[i]) for i in full]) if full else set()
    pilot, have = [], set()
    for i in full:
        c = _combos(data[i])
        if c - have:
            pilot.append(i)
            have |= c
        if have >= need:
            break
    for i in full:
        if len(pilot) >= SAMPLE["pilot"]:
            break
        if i not in pilot:
            pilot.append(i)
    if mode == "pilot":
        return pilot
    canary = list(pilot)
    for i in full:
        if len(canary) >= SAMPLE["canary"]:
            break
        if i not in canary:
            canary.append(i)
    return canary


def doc_id(idx: int) -> str:
    return f"vrdu{idx:04d}"


def truth_of(idx, row, sizes):
    out = []
    for field, inst in row["annotations"]:
        if field not in FIELDS:
            continue
        for k, ins in enumerate(inst):
            value, nb = ins[0], ins[1]
            pg = int(nb[0])
            if pg >= len(sizes):
                continue
            w, h = sizes[pg]
            out.append({"id": f"{doc_id(idx)}:{field}:{k}", "doc": doc_id(idx), "page": pg, "field": field,
                        "type": FIELDS[field], "value": " ".join(value.split()),
                        "box": [nb[1] * w, nb[2] * h, nb[3] * w, nb[4] * h]})
    return out


# ------------------------------------------------------------------ matching
def _inter(a, b, pad=PAD):
    return not (a[2] < b[0] - pad or b[2] + pad < a[0] or a[3] < b[1] - pad or b[3] + pad < a[1])


def value_in(text: str, value: str, typ: str) -> bool:
    """The value is present in the text: digits with boundaries for registry numbers; normalised substring for
    names."""
    if typ == "REGNO":
        d = digits(value)
        return bool(d) and re.search(rf"(?<!\d){d}(?!\d)", text or "") is not None
    v = norm_text(value)
    return bool(v) and v in norm_text(text)


def value_like(text: str, value: str, typ: str) -> bool:
    """Fuzzy agreement used for detection and OCR reading (similarity >= 80 for names)."""
    if typ == "REGNO":
        return value_in(text, value, typ)
    a, b = norm_text(value), norm_text(text)
    return len(b) >= 3 and bool(a) and partial_ratio(a, b) >= 80.0


def span_matches(span, t) -> bool:
    if span["page"] != t["page"]:
        return False
    if not any(_inter(b["box"], t["box"]) for b in span.get("boxes") or []):
        return False
    return value_like(span.get("text", ""), t["value"], t["type"])


# ------------------------------------------------------------------ stand-in pages (dry runs only)
def _standin_pages(row):
    pages = []
    for pg in row["ocr"]["pages"]:
        lines, cur, box = [], "", []
        for tok in pg.get("tokens") or []:
            b = tok["bbox"]
            box.append([b[1] * 612.0, b[2] * 792.0, b[3] * 612.0, b[4] * 792.0])
            cur += tok["text"]
            if tok["text"].endswith("\n"):
                if cur.strip():
                    lines.append({"text": cur.strip(), "rect": union_box(box), "src": "text"})
                cur, box = "", []
        if cur.strip():
            lines.append({"text": cur.strip(), "rect": union_box(box), "src": "text"})
        pages.append({"page": pg["page_id"], "kind": "text" if sum(len(l["text"]) for l in lines) >= 50 else "image",
                      "lines": lines, "w": 612.0, "h": 792.0})
    return pages


# ------------------------------------------------------------------ per filing
def _page_lines(rec_page, indep_units):
    """Shared page text (what the ingest saw) and the independent page text (text layer + EasyOCR lines)."""
    shared = [dict(l) for l in rec_page["lines"]]
    ind = [dict(l, src="text") for l in rec_page["lines"] if l["src"] == "text"]
    for u in indep_units:
        ind += [dict(l, src=u["unit"]) for l in u["indep"]]
    return shared, ind


def _pf_spans(be, lines):
    text = "\n".join(l["text"] for l in lines)
    starts, pos = [], 0
    for l in lines:
        starts.append(pos)
        pos += len(l["text"]) + 1
    out = []
    for s in be.pf(text):
        s["text"] = text[s["start"]:s["end"]]
        s["boxes"] = ingest.span_boxes(lines, starts, s["start"], s["end"])
        out.append({k: s[k] for k in ("start", "end", "type", "score", "text", "boxes") if k in s})
    return out


def process(idx, row, mode, be, real):
    did = doc_id(idx)
    out_dir = work_dir(mode) / "vrdu"
    if real:
        import pymupdf
        path = root() / row["file_path"]
        with pymupdf.open(str(path)) as d:
            sizes = [(p.rect.width, p.rect.height) for p in d]
            meta = [p.get_text()[:200].lstrip().startswith("Document Metadata") for p in d]
        rec = ingest.process_doc(did, mode, be, True, pdf_path=path, out_dir=out_dir, policies=["P2"])
    else:
        pages = _standin_pages(row)
        sizes = [(p["w"], p["h"]) for p in pages]
        meta = [False for _ in pages]
        rec = ingest.process_doc(did, mode, be, False, standin_pages=pages, policies=["P2"])
    pf_shared, pf_indep = [], []
    for pg in rec["pages"]:
        units = [u for u in rec["units"] if u["page"] == pg["page"]]
        sh, ind = _page_lines(pg, units)
        for s in _pf_spans(be, sh):
            pf_shared.append(dict(s, page=pg["page"]))
        for s in _pf_spans(be, ind):
            pf_indep.append(dict(s, page=pg["page"]))
    return {"doc": did, "idx": idx, "template": template(row),
            "pages": [{"page": p["page"], "kind": p["kind"], "w": sizes[p["page"]][0], "h": sizes[p["page"]][1],
                       "meta_header": meta[p["page"]], "units": sum(1 for u in rec["units"] if u["page"] == p["page"])}
                      for p in rec["pages"]],
            "truth": truth_of(idx, row, sizes),
            "det": rec["det"], "ens": rec["ens"], "pf_shared": pf_shared, "pf_indep": pf_indep,
            "raw_lines": [[{"text": l["text"], "rect": l["rect"], "src": l["src"]} for l in p["lines"]]
                          for p in rec["pages"]],
            "masked_P2": rec["masked"]["P2"]}


# ------------------------------------------------------------------ page OCR of masked pages
def _ocr_masked(args):
    from .release import _ocr_pages
    return _ocr_pages(args)


# ------------------------------------------------------------------ scoring
def score(recs, page_ocr=None):
    """One row per truth instance."""
    page_ocr = page_ocr or {}
    out = []
    for r in recs:
        kinds = {p["page"]: p["kind"] for p in r["pages"]}
        meta = {p["page"]: p["meta_header"] for p in r["pages"]}
        for t in r["truth"]:
            pg = t["page"]
            by = {src for src in ("S1", "S2", "S3") for s in r["det"][src] if span_matches(s, t)}
            ens = any(span_matches(m, t) for m in r["ens"])
            raw = r["raw_lines"][pg]
            ocr_lines = [l for l in raw if l["src"] != "text"]
            at_box_raw = [l for l in raw if _inter(l["rect"], t["box"], 4.0)]
            ocr_read = (any(_inter(l["rect"], t["box"], 4.0) and value_like(l["text"], t["value"], t["type"])
                            for l in ocr_lines) if ocr_lines else None)
            layer_read = any(l["src"] == "text" and value_like(l["text"], t["value"], t["type"]) for l in at_box_raw)
            masked = r["masked_P2"][pg]["lines"]
            m_text = "\n".join(l["text"] for l in masked)
            raw_text = "\n".join(l["text"] for l in raw)
            res_box = ens and any(_inter(l["rect"], t["box"], 4.0) and value_in(l["text"], t["value"], t["type"])
                                  for l in masked)
            po = page_ocr.get((r["doc"], pg))
            res_ocr = None if po is None or not ens else any(
                _inter(l["rect"], t["box"], 4.0) and value_in(l["text"], t["value"], t["type"]) for l in po)
            out.append({"id": t["id"], "doc": r["doc"], "template": r["template"], "field": t["field"],
                        "type": t["type"], "page": pg,
                        "page_type": "text-layer" if kinds[pg] == "text" else "image-only",
                        "meta_header": meta[pg], "S1": "S1" in by, "S2": "S2" in by, "S3": "S3" in by, "ens": ens,
                        "ocr_read": ocr_read, "layer_read_at_box": layer_read,
                        "pf_shared": any(span_matches(s, t) for s in r["pf_shared"]),
                        "pf_indep": any(span_matches(s, t) for s in r["pf_indep"]),
                        "residual_text_at_box": res_box, "residual_ocr_at_box": res_ocr,
                        "raw_page_has_value": value_in(raw_text, t["value"], t["type"]),
                        "masked_page_has_value": value_in(m_text, t["value"], t["type"])})
    return out


# ------------------------------------------------------------------ estimators (descriptive)
def _spans_of(r, src_key, grp, filt):
    from .estimate import plausible
    out = []
    for s in r[src_key] if isinstance(src_key, str) else src_key:
        if filt and not plausible(s["type"], s.get("text", "")):
            continue
        bs = [b["box"] for b in s.get("boxes") or []]
        if not bs:
            continue
        out.append({"grp": grp, "page": s["page"], "box": union_box(bs), "text": s.get("text", ""),
                    "type": s["type"]})
    return out


def items_of(recs, mode_b, filt=True):
    from .estimate import UF, _CONTACT_T, _sim
    items = []
    for r in recs:
        kinds = {p["page"]: p["kind"] for p in r["pages"]}
        sp = (_spans_of(r, r["det"]["S1"], "s1", filt) + _spans_of(r, r["det"]["S2"] + r["det"]["S3"], "s23", filt)
              + _spans_of(r, "pf_shared" if mode_b == "shared" else "pf_indep", "b", filt))
        byp = defaultdict(list)
        for k, s in enumerate(sp):
            byp[s["page"]].append(k)
        uf = UF()
        for pg, ks in byp.items():
            for i, a in enumerate(ks):
                uf.find(a)
                for b in ks[i + 1:]:
                    if _inter(sp[a]["box"], sp[b]["box"], 2.0) and _sim(sp[a]["text"], sp[b]["text"]) >= 80.0:
                        uf.union(a, b)
        cl = defaultdict(list)
        for k in range(len(sp)):
            cl[uf.find(k)].append(k)
        for ks in cl.values():
            g = {sp[k]["grp"] for k in ks}
            typ = max((sp[k] for k in ks), key=lambda s: len(s["text"]))["type"]
            mod = "text" if kinds[sp[ks[0]]["page"]] == "text" else "scan"
            items.append({"h": (int("s1" in g), int("s23" in g), int("b" in g)),
                          "stratum": (mod, "contact" if typ in _CONTACT_T else "identifier"), "chunk": r["doc"]})
    return items


def estimator_rows(recs, rows_, mode):
    from .estimate import _boot_one, _point, _pool_map, _reps, estimates
    from .stats import percentile
    rows = []
    jobs = []
    docs = [r["doc"] for r in recs]
    for mode_b in ("shared", "indep"):
        for filt in (True, False):
            items = items_of(recs, mode_b, filt)
            res = estimates(items)
            rows.append({"mode_b": mode_b, "filtered": filt, "items": len(items), "est": res, "point": _point(res)})
            jobs.append((items, docs, SEED + 900 + len(rows), _reps(mode)))
    for row, bs in zip(rows, _pool_map(_boot_one, jobs)):
        row["ci"] = {k: [percentile([b.get(k) for b in bs], 0.025), percentile([b.get(k) for b in bs], 0.975)]
                     for k in row["point"]}
    sig = [x for x in rows_ if x["field"] == "signer_name"]
    def rec_(sel):
        return (sum(1 for x in sel if x["ens"]) / len(sel)) if sel else None
    truth_ref = {"pooled": rec_(sig), "n": len(sig),
                 "text|contact": rec_([x for x in sig if x["page_type"] == "text-layer"]),
                 "scan|contact": rec_([x for x in sig if x["page_type"] == "image-only"])}
    for row in rows:
        row["truth_signer_recall"] = truth_ref
    return rows


# ------------------------------------------------------------------ stage
def run(ctx) -> dict:
    deps.ensure()
    mode = ctx.mode
    real = real_backend()
    be = backend.get()
    data = rows()
    idxs = sample(mode, data)
    cache = work_dir(mode) / "vrdu_rec"
    cache.mkdir(parents=True, exist_ok=True)
    recs = []
    for k, i in enumerate(idxs):
        if ctx.hb:
            ctx.hb.touch(stage="s09b_vrdu", done=k, total=len(idxs))
        cp = cache / f"{doc_id(i)}.json.gz"
        rec = load(cp)
        if rec is None or (real and not (work_dir(mode) / "vrdu" / "P2" / f"{doc_id(i)}.pdf").exists()):
            rec = process(i, data[i], mode, be, real)
            dump(cp, rec)
        recs.append(rec)
    pre = score(recs)
    page_ocr = {}
    if real:
        need = defaultdict(set)
        for x in pre:
            if x["ens"]:
                need[x["doc"]].add(x["page"])
        jobs = [(str(work_dir(mode) / "vrdu" / "P2" / f"{d}.pdf"), sorted(p)) for d, p in sorted(need.items())]
        if jobs:
            workers = max(1, min(4, (os.cpu_count() or 2) // 2))
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                for k, (path, pages) in enumerate(ex.map(_ocr_masked, jobs)):
                    if ctx.hb:
                        ctx.hb.touch(stage="s09b_vrdu", done=len(idxs) + k, total=len(idxs) + len(jobs))
                    d = os.path.basename(path)[:-4]
                    for pg, lines in pages.items():
                        page_ocr[(d, pg)] = lines
    sc = score(recs, page_ocr)
    est = estimator_rows(recs, sc, mode)
    md = mode_dir(mode)
    dump(md / "vrdu_scores.json.gz", sc)
    dump(md / "vrdu_estimates.json.gz", est)
    dump(md / "vrdu_pages.json.gz", [dict(p, doc=r["doc"], template=r["template"]) for r in recs for p in r["pages"]])
    n = len(sc)
    return {"docs": len(recs), "pages": sum(len(r["pages"]) for r in recs), "truth": n,
            "image_only_pages": sum(1 for r in recs for p in r["pages"] if p["kind"] != "text"),
            "ens_recall": round(sum(x["ens"] for x in sc) / n, 4) if n else None,
            "residual_text_at_box": sum(1 for x in sc if x["residual_text_at_box"]),
            "residual_ocr_at_box": sum(1 for x in sc if x["residual_ocr_at_box"]),
            "masked_page_has_value": sum(1 for x in sc if x["masked_page_has_value"]),
            "page_ocr_pages": len(page_ocr), "real": real}


def gate(ctx, m) -> list[str]:
    """Structural only: the check is descriptive (amendment A1), so no reading halts the run."""
    fails = []
    if not m.get("docs"):
        fails.append("no VRDU filings processed")
    if not m.get("truth"):
        fails.append("no VRDU truth instances on the processed pages")
    return fails


def coverage(ctx, mode):
    data = rows()
    out = []
    for i in sample(mode, data):
        for tpl, f in sorted(_combos(data[i])):
            out.append({"vrdu_template": tpl, "vrdu_field": f})
    return out
