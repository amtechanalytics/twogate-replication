"""s09 estimators (the method): capture histories from the ingest sources (S1, S2 u S3) and the shadow gate
capture (B), linked into items without any truth; E1 pooled Chapman, E2 stratified Chapman with the
estimability rule, E3 three-source log-linear (AIC), E4 Chao lower bound; true exposure-weighted recall from
the truth; 20 replicate windows; bootstrap CIs over chunks. Also the TAB external check."""
from __future__ import annotations

import multiprocessing
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import deps
from .common import (SEED, digits, dump, fake_vendor, group_of, iou, load, mode_dir, norm_text, ratio, union_box)
from .stats import HIST, chao_lb, chapman, loglinear3, percentile

N_WINDOWS, BOOT = 20, 1000
MIN_M = 5
STRATA = [(m, g) for m in ("text", "scan", "photo") for g in ("contact", "identifier")]


def _sim(a, b):
    return max(ratio(norm_text(a), norm_text(b)), ratio(digits(a), digits(b)) if digits(a) and digits(b) else 0.0)


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


_CONTACT_T = {"PERSON", "PHONE", "EMAIL", "ADDRESS", "DOB"}
_ID_T = {"POLICY_NO", "CLAIM_NO", "FEIN", "VIN", "PLATE", "AGENT_CODE", "DL_NO", "ACCOUNT"}


def plausible(typ: str, text: str) -> bool:
    """Item definition shared by every capture source (fixed before the run): a span counts as a PII item only
    if its type is in the study taxonomy and its text has the shape of that type. Removes phantom items (years,
    single place names, one-letter fragments) that no capture-recapture model can tell from missed PII."""
    t = (text or "").strip()
    alnum = sum(c.isalnum() for c in t)
    ndig = sum(c.isdigit() for c in t)
    if typ not in _CONTACT_T and typ not in _ID_T:
        return False
    if alnum < 4 or (t.isdigit() and len(t) <= 4):
        return False
    if typ == "PERSON":
        toks = [w for w in t.replace("\n", " ").split() if sum(c.isalpha() for c in w) >= 2]
        return len(toks) >= 2 and ndig == 0
    if typ == "ADDRESS":
        return ndig >= 1 and any(c.isalpha() for c in t)
    if typ == "PHONE":
        return ndig >= 7
    if typ == "EMAIL":
        return "@" in t
    if typ == "DOB":
        return ndig >= 4
    return alnum >= 5 and ndig >= 3


def _center_y(box):
    return (box[1] + box[3]) / 2


def _in_chunk(span, c):
    bs = [b["box"] for b in span.get("boxes") or []]
    if not bs:
        return False
    return c["band"][0] - 0.5 <= _center_y(union_box(bs)) <= c["band"][1] + 0.5


def build_items(served, chunks, recs, shadow, units_mod, mode_b, filt=True):
    """Items in the served frame and their capture histories (s1, s23, b), stratum and owning chunk.
    filt: apply the item definition (plausible); False gives the unfiltered sensitivity analysis."""
    uf = UF()
    meta = {}
    first_chunk = {}
    # ingest spans in served chunks
    ing = defaultdict(list)                 # (doc, page) -> [(key, span, srcgroup)]
    for cid in served:
        c = chunks[cid]
        r = recs[c["doc"]]
        for src, grp in (("S1", "s1"), ("S2", "s23"), ("S3", "s23")):
            for s in r["det"][src]:
                if s["page"] != c["page"] or not _in_chunk(s, c):
                    continue
                if filt and not plausible(s["type"], s.get("text", "")):
                    continue
                key = ("A", grp, c["doc"], s["page"], s["start"], s["end"])
                if key not in meta:
                    units = [b["src"] for b in s.get("boxes") or [] if b["src"] != "text"]
                    meta[key] = {"grp": grp, "type": s["type"], "text": s.get("text", ""), "doc": c["doc"],
                                 "page": s["page"], "start": s["start"], "end": s["end"],
                                 "unit": units[0] if units else None,
                                 "box": union_box([b["box"] for b in s.get("boxes") or [] if b["src"] != "text"])}
                    ing[(c["doc"], s["page"])].append(key)
                    first_chunk[key] = cid
                uf.find(key)
    # link ingest spans that overlap (same page text)
    for k, keys in ing.items():
        keys.sort(key=lambda x: (x[4], x[5]))
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if b[4] >= a[5]:
                    break
                uf.union(a, b)
    # shadow spans
    for cid in served:
        c = chunks[cid]
        for s in shadow[cid][mode_b]:
            if filt and not plausible(s["type"], s.get("text", "")):
                continue
            if s.get("modality_src") == "text":
                key = ("B", c["doc"], s["page"], "t", s["start"], s["end"])
            else:
                key = ("B", c["doc"], s["page"], s.get("unit"), *[round(v) for v in s["box"]])
            if key in meta:
                continue
            meta[key] = {"grp": "b", "type": s["type"], "text": s["text"], "doc": c["doc"], "page": s["page"],
                         "start": s.get("start"), "end": s.get("end"), "unit": s.get("unit"), "box": s.get("box")}
            first_chunk[key] = cid
            uf.find(key)
            for ak in ing.get((c["doc"], s["page"]), []):
                am = meta[ak]
                if s.get("modality_src") == "text":
                    if am["unit"] is None and am["start"] < s["end"] and s["start"] < am["end"] and \
                            _sim(am["text"], s["text"]) >= 80.0:
                        uf.union(key, ak)
                else:
                    if am["unit"] == s.get("unit") and am["box"] and s.get("box") and \
                            iou(am["box"], s["box"]) >= 0.30 and _sim(am["text"], s["text"]) >= 80.0:
                        uf.union(key, ak)
    clusters = defaultdict(list)
    for k in meta:
        clusters[uf.find(k)].append(k)
    items = []
    for root, ks in clusters.items():
        h = (int(any(meta[k]["grp"] == "s1" for k in ks)), int(any(meta[k]["grp"] == "s23" for k in ks)),
             int(any(meta[k]["grp"] == "b" for k in ks)))
        unit = next((meta[k]["unit"] for k in ks if meta[k]["unit"]), None)
        modality = units_mod.get(unit, "scan") if unit else "text"
        a_members = [k for k in ks if meta[k]["grp"] != "b"]
        if a_members:
            typ = max((meta[k] for k in a_members), key=lambda m: len(m["text"]))["type"]
        else:
            typ = meta[ks[0]]["type"]
        grp = "contact" if typ in ("PERSON", "PHONE", "EMAIL", "ADDRESS", "DOB") else "identifier"
        items.append({"h": h, "stratum": (modality, grp), "chunk": min(first_chunk[k] for k in ks)})
    return items


def _counts(items, chunk_weights=None):
    """Aggregate histories per stratum and pooled; chunk_weights: chunk -> multiplicity (bootstrap)."""
    per = defaultdict(lambda: defaultdict(float))
    for it in items:
        w = 1 if chunk_weights is None else chunk_weights.get(it["chunk"], 0)
        if w:
            per[it["stratum"]][it["h"]] += w
            per["pooled"][it["h"]] += w
    return per


def _est_from_counts(cnt):
    n_a = sum(v for h, v in cnt.items() if h[0] or h[1])
    n_b = sum(v for h, v in cnt.items() if h[2])
    m = sum(v for h, v in cnt.items() if (h[0] or h[1]) and h[2])
    out = {"n_a": n_a, "n_b": n_b, "m": m}
    N, _ = chapman(n_a, n_b, m)
    out["chapman_N"] = N
    out["chapman_R"] = n_a / N if N > 0 else None
    out["estimable"] = m >= MIN_M
    N3, model = loglinear3({h: cnt.get(h, 0) for h in HIST})
    out["ll_N"], out["ll_model"] = N3, model
    out["ll_R"] = (n_a / N3) if N3 else None
    freqs = defaultdict(float)
    for h, v in cnt.items():
        freqs[sum(h)] += v
    N4 = chao_lb(freqs)
    out["chao_R"] = n_a / N4 if N4 else None
    return out


def estimates(items, weights=None):
    return estimates_from_per(_counts(items, weights))


def estimates_from_per(per):
    res = {"pooled": _est_from_counts(per["pooled"])}
    for s in STRATA:
        res["|".join(s)] = _est_from_counts(per.get(s, {}))
    # E2: stratified, estimable strata only
    est = [res["|".join(s)] for s in STRATA if res["|".join(s)]["estimable"]]
    sn_a = sum(e["n_a"] for e in est)
    sN = sum(e["chapman_N"] for e in est)
    tot_a = sum(res["|".join(s)]["n_a"] for s in STRATA)
    res["E2"] = {"R": sn_a / sN if sN > 0 else None, "not_estimable_share": 1 - sn_a / tot_a if tot_a else None,
                 "estimable_strata": [("|".join(s)) for s in STRATA if res["|".join(s)]["estimable"]]}
    res["E1"] = {"R": res["pooled"]["chapman_R"]}
    res["E3"] = {"R": res["pooled"]["ll_R"], "model": res["pooled"]["ll_model"]}
    res["E4"] = {"R": res["pooled"]["chao_R"]}
    return res


def _boot_one(args):
    items, chunks_in, seed, reps = args
    rng = random.Random(seed)
    outs = []
    for _ in range(reps):
        w = defaultdict(int)
        for _k in range(len(chunks_in)):
            w[chunks_in[rng.randrange(len(chunks_in))]] += 1
        outs.append(_point(estimates(items, w)))
    return outs


def _point(res):
    d = {"E1": res["E1"]["R"], "E2": res["E2"]["R"], "E3": res["E3"]["R"], "E4": res["E4"]["R"]}
    for s in STRATA:
        k = "|".join(s)
        d[f"E2|{k}"] = res[k]["chapman_R"] if res[k]["estimable"] else None
        d[f"E3|{k}"] = res[k]["ll_R"]
        d[f"E4|{k}"] = res[k]["chao_R"]
        d[f"E1|{k}"] = res[k]["chapman_R"]
    return d


def true_recall(served, chunks, truth, masked_ids, units_mod):
    """True exposure-weighted recall: truth items located in served chunks; masked = caught by the ingest."""
    by = defaultdict(list)
    for t in truth:
        by[(t["doc"], t["page"])].append(t)
    inside = {}
    for cid in served:
        c = chunks[cid]
        for t in by.get((c["doc"], c["page"]), []):
            if t.get("box") and c["band"][0] <= _center_y(t["box"]) <= c["band"][1]:
                inside[t["id"]] = t
    out = {}
    def r(sel):
        return (sum(1 for t in sel if t["id"] in masked_ids) / len(sel)) if sel else None
    out["pooled"] = r(list(inside.values()))
    out["n"] = len(inside)
    for m, g in STRATA:
        sel = [t for t in inside.values() if t["modality"] == m and group_of(t["type"]) == g]
        out[f"{m}|{g}"] = r(sel)
        out[f"n|{m}|{g}"] = len(sel)
    return out


def windows_of(qids, n=N_WINDOWS):
    q = sorted(qids)
    random.Random(SEED + 7).shuffle(q)
    k = max(1, min(n, len(q)))
    return [q[i::k] for i in range(k)]


def run(ctx) -> dict:
    from . import plan as planmod
    from .ingest import load_ingest
    from .render import load_truth
    from .score import match_sets
    deps.ensure()
    mode = ctx.mode
    md = mode_dir(mode)
    recs = {r["doc"]: r for r in load_ingest(mode)}
    truth, _, units = load_truth(mode)
    units_mod = {u["unit"]: u["modality"] for u in units}
    chunks = {c["cid"]: c for c in load(md / "chunks.json.gz")}
    shadow = load(md / "shadow.json.gz")
    retrieved = load(md / "retrieved.json.gz")
    ms = match_sets(list(recs.values()), truth)
    masked_ids = {tid for tid, m in ms.items() if "ens" in m["by"]}
    qids = [q["qid"] for q in planmod.questions_for(mode)]
    wins = windows_of(qids)
    reps = _reps(mode)
    jobs, rows = [], []
    for wi, wq in enumerate(wins + [qids]):
        served = sorted({cid for q in wq for cid in retrieved[q]["P2"]})
        tr = true_recall(served, chunks, truth, masked_ids, units_mod)
        for filt in (True, False):
            for mb in ("shared", "indep"):
                items = build_items(served, chunks, recs, shadow, units_mod, mb, filt)
                res = estimates(items)
                rows.append({"window": wi if wi < len(wins) else "all", "mode_b": mb, "filtered": filt,
                             "served": len(served), "items": len(items), "truth": tr, "est": res,
                             "point": _point(res)})
                if wi < len(wins):
                    jobs.append((len(rows) - 1, (items, served, SEED + 101 * wi + (0 if mb == "shared" else 1)
                                                 + (0 if filt else 2), reps)))
        if ctx.hb:
            ctx.hb.touch(stage="s09_estimate", done=wi, total=len(wins) + 1)
    boots = _pool_map(_boot_one, [j[1] for j in jobs])
    for (ri, _), bs in zip(jobs, boots):
        ci = {}
        for key in rows[ri]["point"]:
            vals = [b.get(key) for b in bs]
            ci[key] = [percentile(vals, 0.025), percentile(vals, 0.975)]
        rows[ri]["ci"] = ci
    dump(md / "estimates.json.gz", rows)
    tab = run_tab_estimates(ctx)
    return {"windows": len(wins), "rows": len(rows), "tab_rows": len(tab),
            "finite_E1": sum(1 for r in rows if r["point"]["E1"] is not None)}


def _reps(mode):
    if fake_vendor():
        return 20                                   # dry runs only
    return BOOT if mode == "full" else (200 if mode == "canary" else 50)


def _pool_map(fn, jobs):
    workers = max(1, min(8, (os.cpu_count() or 2)))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            return list(ex.map(fn, jobs))
    return [fn(j) for j in jobs]


def estimate_gate(ctx, m):
    return [] if m["rows"] > 0 and m["finite_E1"] > 0 else ["estimators produced no finite estimate"]


# ------------------------------------------------------------------ TAB
def tab_docs(mode):
    from rh import datapins
    import json
    data = json.loads(open(datapins.path("tab_echr_test"), encoding="utf-8").read())
    n = {"pilot": 5, "canary": 20}.get(mode, len(data))
    return data[:n]


def tab_truth(doc):
    ann = doc["annotations"][sorted(doc["annotations"])[0]]
    out = []
    for m in ann["entity_mentions"]:
        if m["identifier_type"] in ("DIRECT", "QUASI") and m["entity_type"] in ("PERSON", "CODE", "LOC", "DATETIME"):
            out.append({"start": m["start_offset"], "end": m["end_offset"], "type": m["entity_type"],
                        "group": "identifier" if m["entity_type"] == "CODE" else "contact"})
    return out


def run_tab(ctx) -> dict:
    """s09a: run S1, S2, S3 and Privacy Filter over the TAB documents (text only)."""
    from . import backend
    deps.ensure()
    mode = ctx.mode
    be = backend.get()
    out = []
    docs = tab_docs(mode)
    for k, d in enumerate(docs):
        if ctx.hb:
            ctx.hb.touch(stage="s09a_tab", done=k, total=len(docs))
        t = d["text"]
        rec = {"doc_id": d["doc_id"], "truth": tab_truth(d),
               "S1": [_tslim(s) for s in be.s1.detect(t)], "S2": [_tslim(s) for s in be.s2(t)],
               "S3": [_tslim(s) for s in be.s3(t)], "PF": [_tslim(s) for s in be.pf(t)]}
        for src in ("S1", "S2", "S3", "PF"):
            for s in rec[src]:
                s["text"] = t[s["start"]:s["end"]]
        out.append(rec)
    dump(mode_dir(mode) / "tab_spans.json.gz", out)
    return {"docs": len(out), "truth": sum(len(r["truth"]) for r in out),
            "spans": {s: sum(len(r[s]) for r in out) for s in ("S1", "S2", "S3", "PF")}}


def _tslim(s):
    return {"start": s["start"], "end": s["end"], "type": s["type"], "score": s.get("score", 1.0)}


def tab_gate(ctx, m):
    return [] if m["docs"] > 0 and m["truth"] > 0 else ["TAB produced no documents or truth"]


def _tab_items(docs, filt=True):
    items = []
    for d in docs:
        uf = UF()
        meta = {}
        for src, grp in (("S1", "s1"), ("S2", "s23"), ("S3", "s23"), ("PF", "b")):
            for s in d[src]:
                if filt and not plausible(s["type"], s.get("text", "")):
                    continue
                k = (grp, s["start"], s["end"], src)
                meta[k] = {"grp": grp, "s": s}
                uf.find(k)
        keys = sorted(meta, key=lambda k: (k[1], k[2]))
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if b[1] >= a[2]:
                    break
                if meta[a]["grp"] == "b" or meta[b]["grp"] == "b":
                    if _sim(meta[a]["s"].get("text", ""), meta[b]["s"].get("text", "")) < 80.0:
                        continue
                uf.union(a, b)
        cl = defaultdict(list)
        for k in meta:
            cl[uf.find(k)].append(k)
        for ks in cl.values():
            h = (int(any(meta[k]["grp"] == "s1" for k in ks)), int(any(meta[k]["grp"] == "s23" for k in ks)),
                 int(any(meta[k]["grp"] == "b" for k in ks)))
            typ = max((meta[k]["s"] for k in ks), key=lambda s: s["end"] - s["start"])["type"]
            grp = "contact" if typ in ("PERSON", "PHONE", "EMAIL", "ADDRESS", "DOB") else "identifier"
            items.append({"h": h, "stratum": ("text", grp), "chunk": d["doc_id"]})
    return items


def _tab_true(docs):
    hit = tot = 0
    per = defaultdict(lambda: [0, 0])
    for d in docs:
        a = d["S1"] + d["S2"] + d["S3"]
        for t in d["truth"]:
            ok = any(min(s["end"], t["end"]) - max(s["start"], t["start"]) >= 0.5 * (t["end"] - t["start"]) for s in a)
            hit += ok
            tot += 1
            per[t["group"]][0] += ok
            per[t["group"]][1] += 1
    out = {"pooled": hit / tot if tot else None, "n": tot}
    for g in ("contact", "identifier"):
        out[f"text|{g}"] = per[g][0] / per[g][1] if per[g][1] else None
        out[f"n|text|{g}"] = per[g][1]
    return out


def run_tab_estimates(ctx):
    mode = ctx.mode
    md = mode_dir(mode)
    docs = load(md / "tab_spans.json.gz") or []
    rows = []
    if not docs:
        return rows
    rng = random.Random(SEED + 11)
    size = 40 if len(docs) >= 80 else max(2, len(docs) // 2)
    reps = _reps(mode)
    jobs = []
    subs = [rng.sample(docs, min(size, len(docs))) for _ in range(N_WINDOWS)] + [docs]
    for w, sub in enumerate(subs):
        for filt in (True, False):
            items = _tab_items(sub, filt)
            res = estimates(items)
            row = {"window": w if w < N_WINDOWS else "all", "mode_b": "pf", "filtered": filt, "docs": len(sub),
                   "items": len(items), "truth": _tab_true(sub), "est": res, "point": _point(res)}
            if w < N_WINDOWS:
                jobs.append((len(rows), (items, [d["doc_id"] for d in sub], SEED + 500 + w + (0 if filt else 50), reps)))
            rows.append(row)
    for (ri, _), bs in zip(jobs, _pool_map(_boot_one, [j[1] for j in jobs])):
        rows[ri]["ci"] = {k: [percentile([b.get(k) for b in bs], 0.025), percentile([b.get(k) for b in bs], 0.975)]
                          for k in rows[ri]["point"]}
    dump(md / "tab_estimates.json.gz", rows)
    return rows
