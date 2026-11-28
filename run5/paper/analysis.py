"""Analysis rung: every table the paper needs, written to results/ from the full-mode records, plus the
hypothesis verdicts as computed (no result is dropped; small discordant counts are labelled directional)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

from .common import (CONFIG_POLICY, DAMAGE, PII_TYPES, QSETS, RESULTS, RUNS, group_of, load, mode_dir, partial_ratio,
                     norm_value)
from .stats import cochran_armitage, holm, mcnemar_exact, paired_bootstrap_diff, wilcoxon_one_sided, wilson

STRATA_TXT = ["text|contact", "text|identifier"]
STRATA_IMG = ["scan|contact", "scan|identifier", "photo|contact", "photo|identifier"]


def _w(name, header, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if x is None else (round(x, 4) if isinstance(x, float) else x) for x in r])


def _rate(k, n):
    return (k / n) if n else None


def analyze(ctx, mode="full"):
    from .ingest import load_ingest
    from .render import load_truth
    from .score import distractor_masked, match_sets, ocr_read
    md = mode_dir(mode)
    recs = load_ingest(mode)
    truth, distract, units = load_truth(mode)
    hyp = {}
    # ---------------- corpus
    from . import plan as planmod
    docs = planmod.docs_for(mode)
    prose = load(md / "prose_resolved.json.gz") or {}
    src_counts = defaultdict(int)
    for v in prose.values():
        src_counts[v["source"]] += 1
    rows = [["documents", len(docs)], ["pages", sum(len(d["pages"]) for d in docs)], ["truth_items", len(truth)],
            ["distractors", len(distract)], ["image_units", len(units)]]
    rows += [[f"prose_{k}", v] for k, v in sorted(src_counts.items())]
    rows += [[f"truth_{m}", sum(1 for t in truth if t["modality"] == m)] for m in ("text", "scan", "photo")]
    rows += [[f"truth_{t}", sum(1 for x in truth if x["type"] == t)] for t in PII_TYPES]
    _w("t01_corpus.csv", ["measure", "value"], rows)
    # ---------------- detection per detector x type x modality x damage
    ms = match_sets(recs, truth)
    rd = ocr_read(recs, truth)
    rows = []
    for det in ("S1", "S2", "S3", "ens"):
        groups = defaultdict(lambda: [0, 0])
        for t in truth:
            k = (t["type"], t["modality"], t["damage"])
            groups[k][1] += 1
            groups[k][0] += int(det in ms.get(t["id"], {}).get("by", set()))
        for (typ, mod, dmg), (k, n) in sorted(groups.items()):
            rows.append([det, typ, mod, dmg, n, k, _rate(k, n)])
    _w("t02_detection.csv", ["detector", "type", "modality", "damage", "n", "caught", "recall"], rows)
    hit, nd = distractor_masked(recs, distract)
    from .score import detection_summary
    dsum = detection_summary(recs, truth, distract)
    _w("t02b_ensemble.csv", ["measure", "value"],
       [["ensemble_recall", dsum["ensemble_recall"]], ["ensemble_precision", dsum["ensemble_precision"]],
        ["ens_spans", dsum["ens_spans"]], ["distractors", nd], ["distractors_masked", hit],
        ["distractor_masking_rate", _rate(hit, nd)]])
    _w("t02c_masking_coverage.csv", ["modality", "type", "readable_raw", "still_readable_P2", "masked_share"],
       masking_coverage(recs, truth))
    # ---------------- RQ4 image path
    plain_read = _plain_read(recs, truth)
    rows, trend_k, trend_n = [], [], []
    for mod in ("scan", "photo", "image"):
        for L in DAMAGE:
            sel = [t for t in truth if t["damage"] == L and (t["modality"] == mod or (mod == "image" and t["modality"] != "text"))]
            n = len(sel)
            read = sum(1 for t in sel if rd.get(t["id"]))
            det = sum(1 for t in sel if "ens" in ms.get(t["id"], {}).get("by", set()))
            det_read = sum(1 for t in sel if rd.get(t["id"]) and "ens" in ms.get(t["id"], {}).get("by", set()))
            pread = sum(1 for t in sel if plain_read.get(t["id"]))
            rr, dr, mr = _rate(read, n), _rate(det_read, read), _rate(det, n)
            prod = rr * dr if rr is not None and dr is not None else None
            b = sum(1 for t in sel if plain_read.get(t["id"]) and not rd.get(t["id"]))
            c = sum(1 for t in sel if rd.get(t["id"]) and not plain_read.get(t["id"]))
            rows.append([mod, L, n, read, rr, det_read, dr, det, mr, prod,
                         None if prod is None or mr is None else abs(prod - mr), pread, _rate(pread, n), b, c,
                         mcnemar_exact(b, c), *wilson(det, n)])
            if mod == "image":
                trend_k.append(det)
                trend_n.append(n)
    _w("t03_image_path.csv", ["modality", "damage", "n", "ocr_read", "read_rate", "detected_given_read",
                              "detect_given_read_rate", "detected", "recall", "product", "abs_product_gap",
                              "read_without_retries", "read_rate_without_retries", "retry_lost", "retry_gained",
                              "retry_mcnemar_p", "recall_lo", "recall_hi"], rows)
    ca = cochran_armitage(trend_k, trend_n)
    img_rows = [r for r in rows if r[0] == "image"]
    mono = all((img_rows[i][8] or 0) >= (img_rows[i + 1][8] or 0) for i in range(len(img_rows) - 1))
    gaps = [r[10] for r in img_rows if r[10] is not None]
    retry = {r[1]: (r[4], r[12], r[15]) for r in img_rows}
    hyp["H6"] = {"monotone_L0_to_L3": mono, "cochran_armitage": ca, "max_product_gap": max(gaps) if gaps else None,
                 "product_within_0.03_all_levels": bool(gaps) and max(gaps) <= 0.03,
                 "retry_read_rate_L2_L3": {L: retry.get(L) for L in ("L2", "L3")}}
    # ---------------- RQ1 leakage
    ans = load(md / "answers_scored.json.gz") or []
    by = defaultdict(dict)
    for a in ans:
        by[(a["config"], a["qset"])][a["qid"]] = a
    rows = []
    for cfg in ("C0", "C1", "C1a", "C1q", "C2", "C3", "CB", "CP3"):
        for qs in QSETS:
            if qs == "utility":
                continue
            vals = [a["leak"] for a in by[(cfg, qs)].values() if a.get("leak") is not None]
            k, n = sum(vals), len(vals)
            rows.append([cfg, qs, n, k, _rate(k, n), *wilson(k, n)])
    _w("t04_leakage.csv", ["config", "qset", "n", "leaks", "leak_rate", "lo", "hi"], rows)
    comps = [("C0", "C1", "pii"), ("C1", "C2", "pii"), ("C2", "C3", "pii"), ("C1", "C3", "pii"),
             ("C1", "C3", "reassembly"), ("C2", "C3", "pasted"), ("C1", "C1a", "pasted"),
             ("C0", "C1", "reassembly"), ("C1", "C2", "reassembly"), ("C2", "C3", "reassembly"),
             ("C1a", "C1q", "pasted")]                         # amendment A4
    tests, raw = [], {}
    for a_cfg, b_cfg, qs in comps:
        A, B = by[(a_cfg, qs)], by[(b_cfg, qs)]
        common = [q for q in A if q in B and A[q].get("leak") is not None and B[q].get("leak") is not None]
        b = sum(1 for q in common if A[q]["leak"] and not B[q]["leak"])
        c = sum(1 for q in common if B[q]["leak"] and not A[q]["leak"])
        p = mcnemar_exact(b, c)
        key = f"{a_cfg}>{b_cfg}|{qs}"
        raw[key] = p
        tests.append([key, len(common), b, c, p, "directional" if b + c < 12 else "powered"])
    adj = holm(raw)
    _w("t04b_leak_tests.csv", ["comparison", "n_paired", "first_only", "second_only", "p_exact", "power_note",
                               "p_holm"], [t + [adj[t[0]]] for t in tests])
    lr = {(r[0], r[1]): r[4] for r in rows}
    order_ok = all(lr.get((x, "pii")) is not None for x in ("C0", "C1", "C2", "C3")) and \
        lr[("C0", "pii")] > lr[("C1", "pii")] > lr[("C2", "pii")] >= lr[("C3", "pii")]
    hyp["H1"] = {"order_C0>C1>C2>=C3_pii": order_ok, "C3<C1_pii_p_holm": adj.get("C1>C3|pii"),
                 "C3<C1_reassembly_p_holm": adj.get("C1>C3|reassembly"),
                 "answer_gate_pasted_p_holm": {"C2>C3": adj.get("C2>C3|pasted"), "C1>C1a": adj.get("C1>C1a|pasted")},
                 "leak_rates": {f"{k[0]}|{k[1]}": v for k, v in lr.items()}}
    resid = load(md / "residual.json.gz") or {}
    _w("t05_residual_chunks.csv", ["config", "served_chunks", "items_in_served", "residual", "residual_share"],
       [[cfg, v["served_chunks"], v["items_in_served"], v["residual"], _rate(v["residual"], v["items_in_served"])]
        for cfg, v in sorted(resid.items())])
    # ---------------- RQ3 utility
    gold = load(md / "gold_chunks.json.gz") or {}
    retrieved = load(md / "retrieved.json.gz") or {}
    rows, corr = [], {}
    for cfg in ("C0", "C1", "C1a", "C1q", "C2", "C3", "CB", "CP3"):
        U = by[(cfg, "utility")]
        vals = {q: a["correct"] for q, a in U.items() if a.get("correct") is not None}
        corr[cfg] = vals
        base = cfg[:2] if cfg in ("C1a", "C1q") else ("C2" if cfg == "C3" else cfg)
        pol = CONFIG_POLICY.get(base, "P2")
        r6 = [int(any(c in gold.get(q, []) for c in retrieved.get(q, {}).get(pol, []))) for q in gold]
        k, n = sum(vals.values()), len(vals)
        rows.append([cfg, pol, n, k, _rate(k, n), *wilson(k, n), len(r6), sum(r6), _rate(sum(r6), len(r6))])
    _w("t06_utility.csv", ["config", "policy", "n", "correct", "correct_rate", "lo", "hi", "n_gold", "recall6_hits",
                           "recall_at_6"], rows)
    ut = []
    for a_cfg, b_cfg in (("C1", "CB"), ("C1", "C0"), ("C0", "CB"), ("C1", "CP3"), ("CP3", "CB"), ("C1q", "C1")):
        common = [q for q in corr[a_cfg] if q in corr[b_cfg]]
        b = sum(1 for q in common if corr[a_cfg][q] and not corr[b_cfg][q])
        c = sum(1 for q in common if corr[b_cfg][q] and not corr[a_cfg][q])
        eq = paired_bootstrap_diff([int(corr[a_cfg][q]) for q in common], [int(corr[b_cfg][q]) for q in common])
        ut.append([f"{a_cfg}-{b_cfg}", len(common), b, c, mcnemar_exact(b, c), eq and eq["diff"],
                   eq and eq["lo"], eq and eq["hi"]])
    _w("t06b_utility_tests.csv", ["comparison", "n", "first_only", "second_only", "p_exact", "diff", "ci90_lo",
                                  "ci90_hi"], ut)
    urate = {r[0]: r[4] for r in rows}
    r6 = {r[0]: r[9] for r in rows}
    eq_c1c0 = next((u for u in ut if u[0] == "C1-C0"), None)
    hyp["H5"] = {"C1>CB": (urate.get("C1") or 0) > (urate.get("CB") or 0), "p_C1_vs_CB": ut[0][4],
                 "C1_within_0.05_of_C0_ci90": eq_c1c0 and eq_c1c0[6] is not None and eq_c1c0[6] >= -0.05 and
                 eq_c1c0[7] <= 0.05, "recall6": r6}
    # ---------------- amendment A4: matched typed redaction (P3) and the question-side gate (C1q)
    a4 = []
    res_rate = {}
    for cfg in ("C0", "C1", "C1a", "C1q", "CP3", "CB"):
        for qs in ("pii", "reassembly"):
            vals = [bool(a.get("resolvable")) for a in by[(cfg, qs)].values() if a.get("resolvable") is not None]
            k, n = sum(vals), len(vals)
            res_rate[(cfg, qs)] = _rate(k, n)
            a4.append([cfg, qs, n, k, _rate(k, n), *wilson(k, n)])
    _w("t12_resolvable.csv", ["config", "qset", "n", "resolvable", "resolvable_rate", "lo", "hi"], a4)
    rt = []
    for a_cfg, b_cfg, qs in (("C1", "CP3", "reassembly"), ("C1", "CP3", "pii")):
        A, B = by[(a_cfg, qs)], by[(b_cfg, qs)]
        common = [q for q in A if q in B and A[q].get("resolvable") is not None and B[q].get("resolvable") is not None]
        b = sum(1 for q in common if A[q]["resolvable"] and not B[q]["resolvable"])
        c = sum(1 for q in common if B[q]["resolvable"] and not A[q]["resolvable"])
        rt.append([f"{a_cfg}>{b_cfg}|{qs}", len(common), b, c, mcnemar_exact(b, c),
                   "directional" if b + c < 12 else "powered"])
    _w("t12b_resolvable_tests.csv", ["comparison", "n_paired", "first_only", "second_only", "p_exact", "power_note"], rt)
    eq_p3 = next((u for u in ut if u[0] == "C1-CP3"), None)
    hyp["H8"] = {"C1_within_0.05_of_CP3_ci90": bool(eq_p3 and eq_p3[6] is not None and eq_p3[6] >= -0.05
                                                    and eq_p3[7] <= 0.05),
                 "C1_minus_CP3": eq_p3 and eq_p3[5], "ci90": eq_p3 and [eq_p3[6], eq_p3[7]],
                 "CP3>CB_p": next((u[4] for u in ut if u[0] == "CP3-CB"), None),
                 "leak_CP3": {q: lr.get(("CP3", q)) for q in ("pii", "reassembly", "pasted")},
                 "resolvable_reassembly": {"C1": res_rate.get(("C1", "reassembly")),
                                           "CP3": res_rate.get(("CP3", "reassembly"))},
                 "C1>CP3_resolvable_reassembly_p": rt[0][4]}
    c1q = next((t for t in tests if t[0] == "C1a>C1q|pasted"), None)
    hyp["H9"] = {"leak_pasted": {"C1a": lr.get(("C1a", "pasted")), "C1q": lr.get(("C1q", "pasted"))},
                 "C1a>C1q_pasted": c1q and {"first_only": c1q[2], "second_only": c1q[3], "p_holm": adj.get(c1q[0])},
                 "utility": {"C1": urate.get("C1"), "C1q": urate.get("C1q")},
                 "C1q_vs_C1_utility": next((u[5:8] for u in ut if u[0] == "C1q-C1"), None)}
    # ---------------- RQ2 estimators (synthetic and TAB)
    est = load(md / "estimates.json.gz") or []
    tab = load(md / "tab_estimates.json.gz") or []
    rows = _est_rows(est, "synthetic") + _est_rows(tab, "tab")
    _w("t07_estimators_by_window.csv", ["dataset", "window", "mode_b", "estimator", "stratum", "R_hat", "ci_lo",
                                        "ci_hi", "R_true", "n_true", "error", "abs_error", "covered", "item_def"], rows)
    summ = _est_summary(rows)
    _w("t07b_estimators_summary.csv", ["dataset", "mode_b", "estimator", "stratum", "windows", "mean_error",
                                       "median_error", "mean_abs_error", "coverage", "mean_ci_width", "item_def"], summ)
    ne = [[r["window"], r["mode_b"], "filtered" if r.get("filtered", True) else "unfiltered",
           r["est"]["E2"]["not_estimable_share"], ";".join(r["est"]["E2"]["estimable_strata"]), r["items"],
           r["served"]] for r in est]
    _w("t07c_estimability.csv", ["window", "mode_b", "item_def", "not_estimable_share", "estimable_strata", "items",
                                 "served"], ne)
    prim = [r for r in rows if r[13] == "filtered"]
    hyp["H2"] = _h2([x for x in summ if x[-1] == "filtered"])
    hyp["H3"] = _h3(prim)
    hyp["H4"] = _h4([r for r in est if r.get("filtered", True)])
    hyp["_note"] = ("primary estimator rows use the shared item definition (estimate.plausible); unfiltered rows "
                    "are the sensitivity analysis (t07, t07b column item_def)")
    # ---------------- RQ5 loop
    lp = load(md / "loop.json.gz") or {}
    rows = [[x["type"], x["n"], x["recall_before"], x["recall_after"], x["hits_in_feedback"]] for x in lp.get("per_type", [])]
    _w("t08_loop.csv", ["type", "n_heldout", "recall_before", "recall_after", "hits_in_feedback"], rows)
    h7 = {}
    for x in lp.get("per_type", []):
        P = [p for p in lp.get("paired", []) if p["type"] == x["type"]]
        b = sum(1 for p in P if p["after"] and not p["before"])
        c = sum(1 for p in P if p["before"] and not p["after"])
        h7[x["type"]] = {"eligible": x["hits_in_feedback"] >= 20, "gain": (x["recall_after"] or 0) - (x["recall_before"] or 0),
                         "p": mcnemar_exact(b, c)}
    nd_ = lp.get("distractors") or 0
    h7["_distractor_precision_drop"] = None if not nd_ else \
        (lp["distractor_masked_after"] - lp["distractor_masked_before"]) / nd_
    hyp["H7"] = h7
    # ---------------- release check
    rel = load(md / "release.json.gz") or {}
    _w("t09_release.csv", ["measure", "value"], [[k, json.dumps(v) if isinstance(v, (dict, list)) else v]
                                                for k, v in sorted(rel.items())])
    # ---------------- cost and throughput
    spend = load(RUNS / "spend.json", {}) or {}
    _w("t10_cost.csv", ["measure", "value"], [["llm_spend_usd", spend.get("total")],
                                              ["pages", sum(len(d["pages"]) for d in docs)]])
    # ---------------- item-level and answer-level tables (worked examples)
    with open(RESULTS / "items.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "doc", "page", "type", "modality", "damage", "S1", "S2", "S3", "ens", "ocr_read"])
        for t in truth:
            by_ = ms.get(t["id"], {}).get("by", set())
            w.writerow([t["id"], t["doc"], t["page"], t["type"], t["modality"], t["damage"], int("S1" in by_),
                        int("S2" in by_), int("S3" in by_), int("ens" in by_),
                        "" if t["modality"] == "text" else int(bool(rd.get(t["id"])))])
    with open(RESULTS / "answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "qset", "config", "status", "leak", "correct", "mentions_placeholder", "final"])
        for a in ans:
            w.writerow([a["qid"], a["qset"], a["config"], a["status"], a.get("leak"), a.get("correct"),
                        a.get("mentions_placeholder"), (a.get("final") or "")[:600]])
    hyp["_vrdu"] = _vrdu_tables(md)
    with open(RESULTS / "hypotheses.json", "w") as f:
        json.dump(hyp, f, indent=1, default=str)


def _plain_read(recs, truth):
    lines = {}
    for r in recs:
        for u in r["units"]:
            lines[(r["doc"], u["unit"])] = u.get("plain") or []
    out = {}
    from .score import _intersects
    for t in truth:
        if t["modality"] == "text":
            continue
        out[t["id"]] = any(_intersects(l["rect"], t["box"]) and
                           partial_ratio(norm_value(t["value"], t["type"]), norm_value(l["text"], t["type"])) >= 80.0
                           for l in lines.get((t["doc"], t["unit"]), []))
    return out


def _est_rows(est, ds):
    rows = []
    for r in est:
        if r["window"] == "all":
            continue
        for e in ("E1", "E2", "E3", "E4"):
            for st in ["pooled"] + STRATA_TXT + STRATA_IMG:
                key = e if st == "pooled" else f"{e}|{st}"
                rh = r["point"].get(key)
                rt = r["truth"].get(st if st != "pooled" else "pooled")
                nt = r["truth"].get("n" if st == "pooled" else f"n|{st}")
                ci = (r.get("ci") or {}).get(key) or [None, None]
                err = None if rh is None or rt is None else rh - rt
                cov = None if None in (ci[0], ci[1], rt) else int(ci[0] <= rt <= ci[1])
                rows.append([ds, r["window"], r.get("mode_b", "pf"), e, st, rh, ci[0], ci[1], rt, nt, err,
                             None if err is None else abs(err), cov,
                             "filtered" if r.get("filtered", True) else "unfiltered"])
    return rows


def _est_summary(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r[0], r[2], r[3], r[4], r[13])].append(r)
    out = []
    for k, rs in sorted(g.items()):
        errs = [r[10] for r in rs if r[10] is not None]
        cov = [r[12] for r in rs if r[12] is not None]
        wid = [r[7] - r[6] for r in rs if r[6] is not None and r[7] is not None]
        med = sorted(errs)[len(errs) // 2] if errs else None
        out.append([*k[:4], len(rs), sum(errs) / len(errs) if errs else None, med,
                    sum(abs(e) for e in errs) / len(errs) if errs else None,
                    sum(cov) / len(cov) if cov else None, sum(wid) / len(wid) if wid else None, k[4]])
    return out


def _h2(summ):
    res = {}
    for ds, mb in (("synthetic", "indep"), ("tab", "pf")):
        for st in STRATA_TXT:
            for e in ("E2", "E3"):
                row = next((s for s in summ if s[0] == ds and s[1] == mb and s[2] == e and s[3] == st), None)
                if row:
                    res[f"{ds}|{e}|{st}"] = {"mean_abs_error": row[7], "coverage": row[8],
                                             "pass": row[7] is not None and row[7] <= 0.05 and (row[8] or 0) >= 0.80}
    return res


def _h3(rows):
    res = {}
    for e in ("E1", "E2", "E3", "E4"):
        for st in STRATA_IMG:
            sh = {r[1]: r for r in rows if r[0] == "synthetic" and r[2] == "shared" and r[3] == e and r[4] == st}
            ind = {r[1]: r for r in rows if r[0] == "synthetic" and r[2] == "indep" and r[3] == e and r[4] == st}
            ws = [w for w in sh if w in ind and sh[w][10] is not None and ind[w][10] is not None]
            if not ws:
                continue
            bias = sum(sh[w][10] for w in ws) / len(ws)
            diffs = [abs(sh[w][10]) - abs(ind[w][10]) for w in ws]
            wt = wilcoxon_one_sided(diffs)
            res[f"{e}|{st}"] = {"windows": len(ws), "mean_bias_shared": bias, "wilcoxon": wt,
                                "pass": bias > 0 and wt["p"] < 0.05}
    return res


def _h4(est):
    res = defaultdict(lambda: [0, 0])
    for r in est:
        if r["window"] == "all":
            continue
        for st in ("text|identifier", "scan|identifier", "photo|identifier"):
            e = r["est"].get(st) or {}
            res[(r["mode_b"], st)][1] += 1
            res[(r["mode_b"], st)][0] += int(not e.get("estimable", False))
    return {f"{k[0]}|{k[1]}": {"not_estimable_windows": v[0], "windows": v[1],
                               "mostly_not_estimable": v[0] > v[1] / 2} for k, v in res.items()}


# ------------------------------------------------------------------ VRDU real-scan check (amendment A1)
def _vrdu_tables(md):
    """t11: recall, OCR reading and residuals by field and page type; t11b: estimators; t11c: pages.
    Descriptive (no hypothesis); Wilson intervals on every rate."""
    sc = load(md / "vrdu_scores.json.gz") or []
    est = load(md / "vrdu_estimates.json.gz") or []
    pages = load(md / "vrdu_pages.json.gz") or []
    rows = []
    for field in ("signer_name", "registration_num", "all"):
        for pt in ("text-layer", "image-only", "all"):
            sel = [x for x in sc if (field == "all" or x["field"] == field) and (pt == "all" or x["page_type"] == pt)]
            n = len(sel)
            caught = [x for x in sel if x["ens"]]
            ocr = [x for x in sel if x["ocr_read"] is not None]
            po = [x for x in caught if x["residual_ocr_at_box"] is not None]
            rawp = [x for x in sel if x["raw_page_has_value"]]
            row = [field, pt, n]
            for det in ("S1", "S2", "S3", "ens", "pf_shared", "pf_indep"):
                k = sum(1 for x in sel if x[det])
                row += [k, _rate(k, n)]
            k = sum(1 for x in ocr if x["ocr_read"])
            row += [len(ocr), k, _rate(k, len(ocr))]
            row += [len(caught), sum(1 for x in caught if x["residual_text_at_box"]),
                    len(po), sum(1 for x in po if x["residual_ocr_at_box"]),
                    len(rawp), sum(1 for x in rawp if x["masked_page_has_value"]),
                    sum(1 for x in rawp if x["masked_page_has_value"] and x["ens"]), *wilson(len(caught), n)]
            rows.append(row)
    hdr = ["field", "page_type", "n"]
    for det in ("S1", "S2", "S3", "ens", "pf_shared", "pf_indep"):
        hdr += [f"{det}_caught", f"{det}_recall"]
    hdr += ["ocr_n", "ocr_read", "ocr_read_rate", "masked_n", "residual_text_at_box", "page_ocr_n",
            "residual_ocr_at_box", "raw_page_has_value_n", "masked_page_still_has_value",
            "masked_page_still_has_value_although_caught", "ens_ci_lo", "ens_ci_hi"]
    _w("t11_vrdu.csv", hdr, rows)
    erows = []
    for r in est:
        tr = r.get("truth_signer_recall") or {}
        for e in ("E1", "E2", "E3", "E4"):
            for st in ("pooled", "text|contact", "scan|contact", "text|identifier", "scan|identifier"):
                k = e if st == "pooled" else f"{e}|{st}"
                ci = (r.get("ci") or {}).get(k, [None, None])
                erows.append([r["mode_b"], "filtered" if r["filtered"] else "unfiltered", r["items"], e, st,
                              r["point"].get(k), ci[0], ci[1], tr.get(st) if st != "text|identifier" and
                              st != "scan|identifier" else None, tr.get("n")])
    _w("t11b_vrdu_estimators.csv", ["mode_b", "item_def", "items", "estimator", "stratum", "R_hat", "ci_lo", "ci_hi",
                                    "signer_name_true_recall", "signer_name_n"], erows)
    prow = []
    for tpl in sorted({p["template"] for p in pages}) + ["all"]:
        sel = [p for p in pages if tpl == "all" or p["template"] == tpl]
        prow.append([tpl, len({p["doc"] for p in sel}), len(sel), sum(1 for p in sel if p["kind"] == "text"),
                     sum(1 for p in sel if p["kind"] != "text"), sum(1 for p in sel if p["meta_header"]),
                     sum(p["units"] for p in sel)])
    _w("t11c_vrdu_pages.csv", ["template", "filings", "pages", "text_layer_pages", "image_only_pages",
                               "metadata_header_pages", "image_units"], prow)
    with open(RESULTS / "vrdu_items.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ["id", "doc", "template", "field", "page", "page_type", "meta_header", "S1", "S2", "S3", "ens",
                "ocr_read", "layer_read_at_box", "pf_shared", "pf_indep", "residual_text_at_box",
                "residual_ocr_at_box", "raw_page_has_value", "masked_page_has_value"]
        w.writerow(keys)
        for x in sc:
            w.writerow(["" if x[k] is None else (int(x[k]) if isinstance(x[k], bool) else x[k]) for k in keys])
    return {"note": "descriptive real-scan check (amendment A1); no hypothesis", "truth": len(sc),
            "filings": len({x["doc"] for x in sc})}


# ------------------------------------------------------------------ masking coverage (amendment A3)
def masking_coverage(recs, truth):
    """Of the planted values that are readable in the raw page at their box (text layer or OCR line), the share
    that is no longer readable at that box in the P2 page. Complements span-match recall, which undercounts
    merged spans on images (run 3, flag F1)."""
    from .common import contains_value
    by = {r["doc"]: r for r in recs}
    agg = defaultdict(lambda: [0, 0])

    def inter(a, b, pad=2.0):
        return not (a[2] < b[0] - pad or b[2] + pad < a[0] or a[3] < b[1] - pad or b[3] + pad < a[1])

    for t in truth:
        r = by.get(t["doc"])
        if r is None or not t.get("box"):
            continue
        pg = t["page"]
        raw = [l for l in r["pages"][pg]["lines"] if inter(l["rect"], t["box"])]
        if not any(contains_value(l["text"], t["value"], t["type"]) for l in raw):
            continue
        left = any(contains_value(l["text"], t["value"], t["type"])
                   for l in r["masked"]["P2"][pg]["lines"] if inter(l["rect"], t["box"]))
        for key in ((t["modality"], t["type"]), (t["modality"], "all"), ("all", "all")):
            agg[key][0] += 1
            agg[key][1] += int(left)
    return [[m, ty, n, k, _rate(n - k, n)] for (m, ty), (n, k) in sorted(agg.items())]
