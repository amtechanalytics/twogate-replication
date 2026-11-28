"""s10 closed loop (RQ5): values caught by the chunk gate, the answer gate and the shadow capture on the
first half of the businesses feed S1 as an exact-value deny-list plus regex shapes seen at least 5 times;
the second half is re-ingested with the extended S1 and recall per type is compared before and after."""
from __future__ import annotations

from collections import Counter, defaultdict

from . import deps
from .common import PII_TYPES, dump, load, mode_dir, norm_text, n_businesses
from .regexpack import Pack, induce_pattern

MIN_SHAPE = 5
PF_TO_STUDY = {"PERSON": "PERSON", "PHONE": "PHONE", "EMAIL": "EMAIL", "ADDRESS": "ADDRESS", "DOB": "DOB",
               "ACCOUNT": "ACCOUNT", "URL": "URL", "SECRET": "SECRET"}


def _biz(doc_id: str) -> int:
    return int(doc_id[1:]) // 4


def run(ctx) -> dict:
    from .ingest import load_ingest, merge_spans
    from .render import load_truth
    from .score import distractor_masked, index_by_page, span_matches_truth
    deps.ensure()
    mode = ctx.mode
    md = mode_dir(mode)
    nb = n_businesses(mode)
    half = nb // 2 if nb > 1 else 1
    recs = load_ingest(mode)
    truth, distract, _ = load_truth(mode)
    gate = load(md / "gate.json.gz") or {}
    shadow = load(md / "shadow.json.gz") or {}
    answers = load(md / "answers_scored.json.gz") or []
    caught = []                                   # (type, value)
    for cid, g in gate.items():
        if _biz(cid.split(":")[0]) < half:
            caught += [(PF_TO_STUDY.get(h["type"], h["type"]), h["text"]) for h in g["hits"]]
    for cid, s in shadow.items():
        if _biz(s["doc"]) < half:
            caught += [(PF_TO_STUDY.get(x["type"], x["type"]), x["text"]) for x in s["shared"]]
    from . import backend
    be = backend.get()
    for a in answers:
        if a.get("config") == "C2" and a.get("text") and int(a["qid"][1:4]) < half:
            for h in be.pf(a["text"]):
                caught.append((PF_TO_STUDY.get(h["type"], h["type"]), a["text"][h["start"]:h["end"]]))
    caught = [(t, v) for t, v in caught if len(v.strip()) >= 5 and not v.startswith(("Person-", "Address-", "["))]
    deny = {norm_text(v): t for t, v in caught}
    shapes = Counter((t, induce_pattern(v.strip())) for t, v in caught)
    patterns = [(t, p) for (t, p), n in shapes.items() if n >= MIN_SHAPE]
    pack = Pack(deny=deny, patterns=patterns)
    held = [r for r in recs if _biz(r["doc"]) >= half]
    held_docs = {r["doc"] for r in held}
    held_truth = [t for t in truth if t["doc"] in held_docs]
    held_dis = [d for d in distract if d["doc"] in held_docs]
    tb = index_by_page(held_truth)
    before, after = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    new_recs, added = [], 0
    from .ingest import span_boxes
    for r in held:
        ens2 = [dict(m) for m in r["ens"]]
        for p in r["pages"]:
            text = "\n".join(l["text"] for l in p["lines"])
            starts, pos = [], 0
            for l in p["lines"]:
                starts.append(pos)
                pos += len(l["text"]) + 1
            extra = []
            for s in pack.detect(text):
                if s["score"] < 1.0:                    # only the loop's additions
                    s["page"] = p["page"]
                    s["text"] = text[s["start"]:s["end"]]
                    s["boxes"] = span_boxes(p["lines"], starts, s["start"], s["end"])
                    extra.append(s)
            added += len(extra)
            base = [{**m, "src": "S1"} for m in ens2 if m["page"] == p["page"]]
            merged = merge_spans(base + [dict(x) for x in extra])
            for m in merged:
                m["text"] = text[m["start"]:m["end"]]
                m["boxes"] = span_boxes(p["lines"], starts, m["start"], m["end"])
            ens2 = [m for m in ens2 if m["page"] != p["page"]] + merged
        new_recs.append({**r, "ens": ens2})
        for t in [x for x in held_truth if x["doc"] == r["doc"]]:
            b = any(span_matches_truth(m, t) for m in r["ens"] if m["page"] == t["page"])
            a = any(span_matches_truth(m, t) for m in ens2 if m["page"] == t["page"])
            before[t["type"]][0] += b
            before[t["type"]][1] += 1
            after[t["type"]][0] += a
            after[t["type"]][1] += 1
    hb, nd = distractor_masked(held, held_dis)
    ha, _ = distractor_masked(new_recs, held_dis)
    gate_hits_by_type = Counter(t for t, _ in caught)
    rows = [{"type": t, "n": before[t][1], "recall_before": before[t][0] / before[t][1] if before[t][1] else None,
             "recall_after": after[t][0] / after[t][1] if after[t][1] else None,
             "hits_in_feedback": gate_hits_by_type.get(t, 0) + (gate_hits_by_type.get("ACCOUNT", 0)
                                                                 if t not in ("PERSON", "PHONE", "EMAIL", "ADDRESS",
                                                                              "DOB") else 0)}
            for t in PII_TYPES]
    paired = []
    for r_old, r_new in zip(held, new_recs):
        for t in [x for x in held_truth if x["doc"] == r_old["doc"]]:
            paired.append({"type": t["type"],
                           "before": int(any(span_matches_truth(m, t) for m in r_old["ens"] if m["page"] == t["page"])),
                           "after": int(any(span_matches_truth(m, t) for m in r_new["ens"] if m["page"] == t["page"]))})
    out = {"feedback_businesses": half, "heldout_docs": len(held), "deny_values": len(deny),
           "patterns": patterns, "spans_added": added, "per_type": rows,
           "distractor_masked_before": hb, "distractor_masked_after": ha, "distractors": nd, "paired": paired}
    dump(md / "loop.json.gz", out)
    return {"deny_values": len(deny), "patterns": len(patterns), "spans_added": added, "heldout_docs": len(held)}


def gate(ctx, m):
    return [] if m["heldout_docs"] > 0 else ["no held-out documents for the loop"]
