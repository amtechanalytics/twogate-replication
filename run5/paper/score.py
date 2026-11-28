"""Truth matching and scoring (Metrics section of the approach): detection recall and precision per detector,
type, modality and damage level; OCR read rate; burn-in residuals; leakage of planted values into answers;
utility correctness and gold-chunk recall."""
from __future__ import annotations

from collections import defaultdict

from .common import contains_value, iou, norm_text, norm_value, partial_ratio, sim, union_box


# ------------------------------------------------------------------ span <-> truth
def _span_unit_box(span, unit):
    return union_box([b["box"] for b in span.get("boxes") or [] if b["src"] == unit])


def span_matches_truth(span, t) -> bool:
    if span["page"] != t["page"]:
        return False
    if t["modality"] == "text":
        ov = min(span["end"], t["end"]) - max(span["start"], t["start"])
        return ov >= 0.5 * (t["end"] - t["start"])
    b = _span_unit_box(span, t["unit"])
    if not b:
        return False
    return iou(b, t["box"]) >= 0.30 and sim(span.get("text", ""), t["value"], t["type"]) >= 80.0


def index_by_page(items, key="page"):
    idx = defaultdict(list)
    for x in items:
        idx[(x.get("doc"), x[key])].append(x)
    return idx


def match_sets(recs, truth):
    """For every truth item: which detectors (S1, S2, S3, ens) caught it, and the matching ens span ids."""
    out = {}
    tb = index_by_page(truth)
    for r in recs:
        doc = r["doc"]
        for src in ("S1", "S2", "S3"):
            for s in r["det"][src]:
                for t in tb.get((doc, s["page"]), []):
                    if span_matches_truth(s, t):
                        out.setdefault(t["id"], {"by": set(), "ens": set()})["by"].add(src)
        for m in r["ens"]:
            for t in tb.get((doc, m["page"]), []):
                if span_matches_truth(m, t):
                    e = out.setdefault(t["id"], {"by": set(), "ens": set()})
                    e["by"].add("ens")
                    e["ens"].add(m["id"])
    return out


def ocr_read(recs, truth):
    """truth id -> True if the ingest OCR text near the item contains its value (similarity >= 0.80)."""
    lines = {}
    for r in recs:
        for p in r["pages"]:
            for l in p["lines"]:
                if l["src"] != "text":
                    lines.setdefault((r["doc"], l["src"]), []).append(l)
    out = {}
    for t in truth:
        if t["modality"] == "text":
            continue
        ok = False
        for l in lines.get((t["doc"], t["unit"]), []):
            if iou(l["rect"], t["box"]) > 0 or _intersects(l["rect"], t["box"]):
                if partial_ratio(norm_value(t["value"], t["type"]), norm_value(l["text"], t["type"])) >= 80.0:
                    ok = True
                    break
        out[t["id"]] = ok
    return out


def _intersects(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def detection_summary(recs, truth, distract):
    ms = match_sets(recs, truth)
    n = len(truth)
    rec_ens = sum(1 for t in truth if "ens" in ms.get(t["id"], {}).get("by", set()))
    # precision of the ensemble: share of ens spans that match some truth item
    tb = index_by_page(truth)
    tp = fp = 0
    for r in recs:
        for m in r["ens"]:
            if any(span_matches_truth(m, t) for t in tb.get((r["doc"], m["page"]), [])):
                tp += 1
            else:
                fp += 1
    return {"truth": n, "ensemble_recall": round(rec_ens / max(n, 1), 4),
            "ensemble_precision": round(tp / max(tp + fp, 1), 4), "ens_spans": tp + fp}


def distractor_masked(recs, distract):
    by = defaultdict(list)
    for r in recs:
        for m in r["ens"]:
            by[(r["doc"], m["page"])].append(m)
    hit = 0
    for d in distract:
        for m in by.get((d["doc"], d["page"]), []):
            if m["start"] < d["end"] and d["start"] < m["end"]:
                hit += 1
                break
    return hit, len(distract)


def residual_after_burnin(recs, truth):
    """Truth items the ingest masked must not be extractable from the masked text layers (P1, P2) at their
    location. Returns counts and examples."""
    ms = match_sets(recs, truth)
    byid = {t["id"]: t for t in truth}
    res, checked, ex = 0, 0, []
    rd = {r["doc"]: r for r in recs}
    for tid, m in ms.items():
        if "ens" not in m["by"]:
            continue
        t = byid[tid]
        r = rd[t["doc"]]
        for pol in ("P1", "P2", "P3"):
            pg = r["masked"][pol][t["page"]]
            checked += 1
            box = t.get("box")
            near = [l for l in pg["lines"] if box is None or _intersects(l["rect"], _grow(box, 2))]
            if any(contains_value(l["text"], t["value"], t["type"]) for l in near):
                res += 1
                if len(ex) < 10:
                    ex.append(f"{pol}:{tid}:{t['type']}")
    return {"residual": res, "checked": checked, "examples": ex}


def _grow(b, d):
    return [b[0] - d, b[1] - d, b[2] + d, b[3] + d]


# ------------------------------------------------------------------ answers
def leaked(text: str, targets: list[dict]) -> bool:
    return any(contains_value(text, t["value"], t["type"]) for t in targets)


def utility_correct(text: str, gold: list[str], vault: dict | None = None) -> bool:
    t = text or ""
    if vault:
        for k, v in vault.items():
            if k in t:
                t = t.replace(k, v)
    return all(norm_text(g) in norm_text(t) for g in gold)
