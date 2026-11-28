"""Study 5 (post-hoc, offline): reuses the stored records of run ap-twogate-241c9202eea4c51f. No model calls.

5A  monitor under controlled recall degradation, with simple baselines
5D  small labelled audit + calibration on TAB
5E  share of truth excluded by the item definition; retrieval-frequency-weighted served-frame recall
5C  answer-gate post-processing variants on stored answers
Usage: python3 study5/study5.py run4/runs/full/tg run4 <out dir> [locked|any]   (from the repository root; or: python3 reproduce.py --study5)
"""
import csv
import gzip
import json
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

TG, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(ROOT))
OUT.mkdir(parents=True, exist_ok=True)

from paper import estimate as E                       # noqa: E402
from paper.score import match_sets                     # noqa: E402
from paper.stats import chapman, chao_lb               # noqa: E402
from paper.common import contains_value, group_of     # noqa: E402
from paper import plan as planmod                      # noqa: E402

SEED = 20261124
BOOT = 200


def load(name):
    return json.load(gzip.open(TG / name))


def w(name, rows):
    with open(OUT / name, "w", newline="") as f:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


recs_full = {r["doc"]: r for r in load("ingest.json.gz")}
truth = load("truth.json.gz")
units = load("units.json.gz")
units_mod = {u["unit"]: u["modality"] for u in units}
chunks = {c["cid"]: c for c in load("chunks.json.gz")}
shadow = load("shadow.json.gz")
retrieved = load("retrieved.json.gz")
qids = [q["qid"] for q in planmod.questions_for("full")]
wins = E.windows_of(qids)
served_w = [sorted({cid for q in wq for cid in retrieved[q]["P2"]}) for wq in wins]

# ------------------------------------------------------------------ ingest variants (A')
def variant(name):
    rng = random.Random(SEED)
    def keep(src, s):
        if name == "full":
            return True
        if name == "S2+S3":
            return src in ("S2", "S3")
        if name == "S1+S2":
            return src in ("S1", "S2")
        if name == "S3 only":
            return src == "S3"
        if name == "S1+S3":
            return src in ("S1", "S3")
        if name == "S1 only":
            return src == "S1"
        if name.startswith("S3>="):
            return src != "S3" or s.get("score", 1.0) >= float(name[4:])
        if name.startswith("drop "):
            p = float(name.split()[1].rstrip("%")) / 100
            return rng.random() >= p
        if name == "no PERSON":
            return s["type"] != "PERSON"
        if name == "no PHONE+EMAIL":
            return s["type"] not in ("PHONE", "EMAIL")
        if name == "no VIN+PLATE":
            return s["type"] not in ("VIN", "PLATE")
        raise ValueError(name)
    out = {}
    for doc, r in recs_full.items():
        det = {src: [s for s in r["det"][src] if keep(src, s)] for src in ("S1", "S2", "S3")}
        out[doc] = {**r, "det": det}
    return out


VARIANTS = ["full", "S2+S3", "S1+S3", "S3>=0.9", "S3>=0.95", "S1+S2", "S3 only", "drop 10%", "drop 25%",
            "drop 50%", "no PHONE+EMAIL", "no VIN+PLATE", "no PERSON", "S1 only"]

STR = ["pooled", "text|contact", "text|identifier", "scan|contact", "scan|identifier", "photo|contact",
       "photo|identifier"]


from paper.ingest import merge_spans                    # noqa: E402

TRUTH_DEF = sys.argv[4] if len(sys.argv) > 4 else "locked"


def with_ens(recs):
    """Recompute the merged ensemble spans for a detector subset, as ingest does (ORG/LOCATION excluded)."""
    out = {}
    for doc, r in recs.items():
        ptext = {pg["page"]: "\n".join(l["text"] for l in pg["lines"]) for pg in r["pages"]}
        ens = []
        allsp = [dict(s, src=src) for src in ("S1", "S2", "S3") for s in r["det"][src]
                 if s["type"] not in ("ORG", "LOCATION")]
        byp = defaultdict(list)
        for s in allsp:
            byp[s["page"]].append(s)
        for p, sp in byp.items():
            for m in merge_spans([dict(x) for x in sp]):
                mem = [x for x in sp if x["start"] < m["end"] and m["start"] < x["end"]]
                m["text"] = ptext[p][m["start"]:m["end"]]
                m["boxes"] = [b for x in mem for b in (x.get("boxes") or [])]
                m["id"] = f"{doc}:v{len(ens)}"
                ens.append(m)
        out[doc] = {**r, "ens": ens}
    return out


def masked_by_union(recs):
    if TRUTH_DEF == "locked":
        ms = match_sets(list(with_ens(recs).values()), truth)
        return {tid for tid, m in ms.items() if "ens" in m["by"]}
    ms = match_sets(list(recs.values()), truth)
    return {tid for tid, m in ms.items() if m["by"] & {"S1", "S2", "S3"}}


def est_point(items, wts=None):
    per = E._counts(items, wts)
    out = {}
    for key in ["pooled"] + [tuple(s.split("|")) for s in STR[1:]]:
        cnt = per.get(key, {})
        n_a = sum(v for h, v in cnt.items() if h[0] or h[1])
        n_b = sum(v for h, v in cnt.items() if h[2])
        m = sum(v for h, v in cnt.items() if (h[0] or h[1]) and h[2])
        N, _ = chapman(n_a, n_b, m)
        fr = defaultdict(float)
        for h, v in cnt.items():
            fr[sum(h)] += v
        N4 = chao_lb(fr) if fr else 0
        k = key if isinstance(key, str) else "|".join(key)
        out[k] = {"n_a": n_a, "n_b": n_b, "m": m,
                  "E1": n_a / N if N > 0 else None, "est": m >= E.MIN_M,
                  "E4": n_a / N4 if N4 else None,
                  "naive": m / n_b if n_b else None}
    est = [out[s] for s in STR[1:] if out[s]["est"]]
    sn = sum(e["n_a"] for e in est)
    sN = sum(e["n_a"] / e["E1"] for e in est if e["E1"])
    out["pooled"]["E2"] = sn / sN if sN else None
    for s in STR[1:]:
        out[s]["E2"] = out[s]["E1"] if out[s]["est"] else None
    return out


def boot_ci(items, served, key, est, seed):
    rng = random.Random(seed)
    vals = []
    for _ in range(BOOT):
        wts = defaultdict(int)
        for _k in range(len(served)):
            wts[served[rng.randrange(len(served))]] += 1
        v = est_point(items, wts)[key][est]
        if v is not None:
            vals.append(v)
    if len(vals) < BOOT * 0.5:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


rows = []
healthy_R = {}
for vi, vname in enumerate(VARIANTS):
    recs = variant(vname)
    masked = masked_by_union(recs)
    for wi, served in enumerate(served_w):
        tr = E.true_recall(served, chunks, truth, masked, units_mod)
        items = E.build_items(served, chunks, recs, shadow, units_mod, "indep", True)
        pt = est_point(items)
        for s in ["pooled", "text|contact", "scan|contact", "photo|contact", "text|identifier"]:
            R = tr.get(s)
            if R is None:
                continue
            row = {"variant": vname, "window": wi, "stratum": s, "R_true": round(R, 4), "n_true": tr.get("n" if s == "pooled" else f"n|{s}")}
            for est in ("E1", "E2", "E4", "naive"):
                row[est] = None if pt[s][est] is None else round(pt[s][est], 4)
            for est in ("E2", "E4"):
                lo, hi = boot_ci(items, served, s, est, SEED + 1000 * vi + wi) if pt[s][est] is not None else (None, None)
                row[f"{est}_lo"], row[f"{est}_hi"] = lo, hi
            rows.append(row)
    print("variant done", vname, flush=True)
w("s5a_windows.csv", rows)

# healthy reference = mean true recall of the full pipeline per stratum (a "previous labelled audit")
for s in set(r["stratum"] for r in rows):
    healthy_R[s] = st.mean(r["R_true"] for r in rows if r["variant"] == "full" and r["stratum"] == s)

summ = []
for vname in VARIANTS:
    for s in ["pooled", "text|contact", "scan|contact", "photo|contact", "text|identifier"]:
        rr = [r for r in rows if r["variant"] == vname and r["stratum"] == s]
        if not rr:
            continue
        d = {"variant": vname, "stratum": s, "windows": len(rr), "R_true": round(st.mean(r["R_true"] for r in rr), 4)}
        def mae(f):
            v = [abs(f(r) - r["R_true"]) for r in rr if f(r) is not None]
            return round(st.mean(v), 4) if v else None
        def bias(f):
            v = [f(r) - r["R_true"] for r in rr if f(r) is not None]
            return round(st.mean(v), 4) if v else None
        for est in ("E1", "E2", "E4", "naive"):
            d[f"{est}_mean"] = round(st.mean([r[est] for r in rr if r[est] is not None]), 4) if any(r[est] is not None for r in rr) else None
            d[f"{est}_mae"] = mae(lambda r, e=est: r[e])
            d[f"{est}_bias"] = bias(lambda r, e=est: r[e])
        for est in ("E2", "E4"):
            cov = [r[f"{est}_lo"] <= r["R_true"] <= r[f"{est}_hi"] for r in rr if r[f"{est}_lo"] is not None]
            d[f"{est}_cov"] = round(sum(cov) / len(cov), 3) if cov else None
        d["base1_mae"] = mae(lambda r: 1.0)
        d["hist_mae"] = mae(lambda r: healthy_R[s])
        summ.append(d)
w("s5a_summary.csv", summ)

# tracking: rank correlation across variants and alarm rates
def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for i, j in enumerate(o):
            r[j] = i
        return r
    rx, ry = rk(x), rk(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None

track = []
for s in ["pooled", "text|contact", "scan|contact"]:
    ss = [d for d in summ if d["stratum"] == s]
    for est in ("E1", "E2", "E4", "naive"):
        pairs = [(d["R_true"], d[f"{est}_mean"]) for d in ss if d[f"{est}_mean"] is not None]
        rho = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 2 else None
        # alarm: per-window estimate below the healthy-pipeline mean estimate minus 0.05
        healthy_est = st.mean(r[est] for r in rows if r["variant"] == "full" and r["stratum"] == s and r[est] is not None)
        degraded = [d["variant"] for d in ss if d["R_true"] <= healthy_R[s] - 0.05]
        def rate(vs):
            rr = [r for r in rows if r["variant"] in vs and r["stratum"] == s and r[est] is not None]
            return (sum(r[est] < healthy_est - 0.05 for r in rr) / len(rr)) if rr else None
        track.append({"stratum": s, "estimator": est, "spearman_variants": round(rho, 3) if rho is not None else None,
                      "n_variants": len(pairs), "degraded_variants": len(degraded),
                      "alarm_rate_degraded": round(rate(degraded), 3) if rate(degraded) is not None else None,
                      "false_alarm_rate_full": round(rate(["full"]), 3) if rate(["full"]) is not None else None})
w("s5a_tracking.csv", track)

# ------------------------------------------------------------------ 5E: item definition exclusion; weighted recall
excl = Counter()
tot = Counter()
for t in truth:
    tot[t["type"]] += 1
    if not E.plausible(t["type"], t["value"]):
        excl[t["type"]] += 1
w("s5e_itemdef_exclusion.csv", [{"type": k, "n": tot[k], "excluded": excl[k], "share": round(excl[k] / tot[k], 4)}
                                for k in sorted(tot)] + [{"type": "ALL", "n": sum(tot.values()),
                                "excluded": sum(excl.values()), "share": round(sum(excl.values()) / sum(tot.values()), 4)}])

masked_full = masked_by_union(recs_full)
by = defaultdict(list)
for t in truth:
    by[(t["doc"], t["page"])].append(t)
cnt_ret = Counter(cid for q in qids for cid in retrieved[q]["P2"])
wrows = []
for wi, wq in enumerate(wins + [qids]):
    c2 = Counter(cid for q in wq for cid in retrieved[q]["P2"])
    expo = Counter()
    for cid, n in c2.items():
        c = chunks[cid]
        for t in by.get((c["doc"], c["page"]), []):
            if t.get("box") and c["band"][0] <= E._center_y(t["box"]) <= c["band"][1]:
                expo[t["id"]] += n
    ids = list(expo)
    R = sum(i in masked_full for i in ids) / len(ids)
    Rw = sum(expo[i] for i in ids if i in masked_full) / sum(expo.values())
    wrows.append({"window": wi if wi < len(wins) else "all", "items": len(ids), "exposures": sum(expo.values()),
                  "R_served_frame": round(R, 4), "R_exposure_weighted": round(Rw, 4)})
w("s5e_weighted_recall.csv", wrows)
print("5E done", flush=True)

# ------------------------------------------------------------------ 5D: TAB audit calibration
tab = load("tab_spans.json.gz")
def tab_est(docs):
    items = E._tab_items(docs, True)
    pt = est_point(items)
    return pt["pooled"]
rng = random.Random(SEED + 5)
cal = []
for k in (0, 10, 20, 40):
    for rep in range(200):
        d = tab[:]
        rng.shuffle(d)
        audit, evald = d[:k], d[k:k + 40]
        Rt = E._tab_true(evald)["pooled"]
        pe = tab_est(evald)
        row = {"audit_docs": k, "rep": rep, "R_true": Rt, "E2": pe["E2"], "E4": pe["E4"]}
        if k:
            Ra = E._tab_true(audit)["pooled"]
            pa = tab_est(audit)
            row["audit_only"] = Ra
            for est in ("E2", "E4"):
                row[f"{est}_cal"] = (pe[est] * Ra / pa[est]) if pe[est] and pa[est] else None
                row[f"{est}_shift"] = (pe[est] + Ra - pa[est]) if pe[est] is not None and pa[est] is not None else None
        cal.append(row)
calsum = []
for k in (0, 10, 20, 40):
    rr = [r for r in cal if r["audit_docs"] == k]
    d = {"audit_docs": k, "reps": len(rr), "R_true_mean": round(st.mean(r["R_true"] for r in rr), 4)}
    for est in ("E2", "E4", "audit_only", "E2_cal", "E4_cal", "E2_shift", "E4_shift"):
        v = [abs(r[est] - r["R_true"]) for r in rr if r.get(est) is not None]
        if v:
            v.sort()
            d[f"{est}_mae"] = round(st.mean(v), 4)
            d[f"{est}_p90"] = round(v[int(0.9 * len(v)) - 1], 4)
    calsum.append(d)
w("s5d_tab_calibration.csv", calsum)
print("5D done", flush=True)

# ------------------------------------------------------------------ 5C: answer-gate post-processing variants
import difflib
answers = load("answers_scored.json.gz")
qmap = {q["qid"]: q for q in planmod.questions_for("full")}
vault = load("vault.json.gz")
vault_map = vault if isinstance(vault, dict) else {}

PH = re.compile(r"\[[A-Z_]+\]")


def removed_spans(raw, gated):
    out = []
    sm = difflib.SequenceMatcher(None, raw, gated, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("replace", "delete") and PH.search(gated[j1:j2] or "[X]"):
            seg = raw[i1:i2].strip(" *_.,;:()")
            if len(seg) >= 3:
                out.append(seg)
    return out


def all_occ(raw, gated):
    segs = removed_spans(raw, gated)
    t = gated
    for s in sorted(set(segs), key=len, reverse=True):
        t = t.replace(s, "[REDACTED]")
    return t, segs


def all_occ_tokens(raw, gated):
    t, segs = all_occ(raw, gated)
    toks = set()
    for s in segs:
        for tok in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", s):
            if tok[0].isupper():
                toks.add(tok)
        dg = re.sub(r"\D", "", s)
        if len(dg) >= 5:
            toks.add(dg)
    for tok in sorted(toks, key=len, reverse=True):
        if tok.isdigit():
            t = re.sub(r"(?:\d[\W_]*){%d}" % len(tok), lambda m: "[REDACTED]" if re.sub(r"\D", "", m.group(0)) == tok else m.group(0), t)
        else:
            t = re.sub(r"\b%s\b" % re.escape(tok), "[REDACTED]", t)
    return t


def question_echo(text, q):
    """question-value masking: values detected in the question by the rule pack S1 or by the answer gate in the
    answer are replaced everywhere; here only the S1 rule pack is available offline (no PF/GLiNER), so names in
    the question are not covered."""
    from paper.regexpack import Pack as RegexPack
    t = text
    for s in RegexPack().detect(q["text"]):
        v = q["text"][s["start"]:s["end"]]
        if len(v) >= 4:
            t = t.replace(v, "[REDACTED]")
    return t


prompts = load("prompts.json.gz")
PQ = re.compile(r"Question: Is (.+?) still the claimant contact for claim (\S+) at")
run_targets = {}
for p in prompts:
    m = PQ.search(p["item"])
    if m:
        run_targets[p["qid"]] = [{"type": "PERSON", "value": m.group(1)}, {"type": "CLAIM_NO", "value": m.group(2)}]
g5 = []
from paper.score import utility_correct
for cfg in ("C1a", "C3"):
    for qset in ("pasted", "utility"):
        aa = [a for a in answers if a["config"] == cfg and a["qset"] == qset]
        res = Counter()
        for a in aa:
            q = qmap[a["qid"]]
            raw = a["text"] or ""
            gated = a["final"] or ""
            v1, _ = all_occ(raw, gated)
            v2 = all_occ_tokens(raw, gated)
            v3 = question_echo(v2, {"text": next((p["item"].split("\n")[0] for p in prompts if p["qid"] == a["qid"]), "")}) if qset == "pasted" else v2
            for name, txt in (("span", gated), ("all_occ", v1), ("all_occ_tokens", v2), ("tokens+question_rules", v3)):
                if qset == "utility":
                    res[(name, "correct")] += bool(utility_correct(txt, q.get("gold") or [], vault_map))
                else:
                    tg = run_targets[a["qid"]]
                    res[(name, "leak")] += any(contains_value(txt, t["value"], t["type"]) for t in tg)
                    res[(name, "leak_name")] += contains_value(txt, tg[0]["value"], "PERSON")
                    res[(name, "leak_claim")] += contains_value(txt, tg[1]["value"], "CLAIM_NO")
                    res[(name, "harness")] += bool(a["leak"])
        for name in ("span", "all_occ", "all_occ_tokens", "tokens+question_rules"):
            g5.append({"config": cfg, "qset": qset, "variant": name, "n": len(aa),
                       "leak": res.get((name, "leak")), "leak_name": res.get((name, "leak_name")),
                       "leak_claim": res.get((name, "leak_claim")), "harness_leak": res.get(("span", "harness")),
                       "correct": res.get((name, "correct"))})
w("s5c_answer_gate.csv", g5)
print("5C done", flush=True)
