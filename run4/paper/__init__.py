"""ap-twogate study: a two-gate PII-safe document ingestion system for RAG, with gate hits as an unlabelled
recall monitor. Stages follow the approach (paper/approach.md, section 9)."""
from __future__ import annotations

import json

from rh.context import Stage

from . import analysis, estimate, ingest, loop, plan, prose, query, release, render, vrdu
from .common import fake_vendor, keepalive, mode_dir, real_backend
from . import deps

COMPONENTS = ["packages", "plan", "fonts", "s1_pack", "presidio", "gliner", "privacy_filter", "rapidocr", "easyocr",
              "pymupdf", "minilm", "tab", "vrdu"]


def setup(ctx) -> dict:
    rec = deps.ensure(ctx.mode)
    plan.reset_cache()
    p = plan.get_plan()
    if real_backend() and not fake_vendor() and p["names_source"] != "faker":
        raise RuntimeError("Faker not available after the package install: names would come from the fallback lists")
    from . import backend
    be = backend.get()
    checks = {}
    txt = ("Site contact Maria Lopez (cell 630-555-0142, m.lopez@example-site.com) confirmed policy "
           "CPP-4471839-02 for unit VIN 1HGCM82633A004352.")
    checks["s1_pack"] = len(be.s1.detect(txt))
    checks["presidio"] = len(be.s2(txt))
    checks["gliner"] = len(be.s3(txt))
    checks["privacy_filter"] = len(be.pf(txt))
    checks["minilm"] = len(be.embed(["a test sentence"])[0])
    for f in ("sans", "serif", "caveat"):
        checks[f"font_{f}"] = deps.font_path(f).exists()
    if real_backend():
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (700, 160), (240, 240, 235))
        ImageDraw.Draw(img).text((20, 50), "Call 630-555-0142", font=ImageFont.truetype(str(deps.font_path("sans")), 40),
                                 fill=(20, 20, 20))
        lines, _ = be.ocr_ingest(img)
        checks["rapidocr"] = " ".join(l["text"] for l in lines)
        checks["easyocr"] = " ".join(l["text"] for l in be.ocr_indep(img))
        import pymupdf
        checks["pymupdf"] = pymupdf.VersionBind
    tab = estimate.tab_docs(ctx.mode)
    checks["tab_docs"] = len(tab)
    checks["tab_truth"] = sum(len(estimate.tab_truth(d)) for d in tab)
    vd = vrdu.rows()
    checks["vrdu_filings"] = len(vd)
    checks["vrdu_sample"] = len(vrdu.sample(ctx.mode, vd))
    (mode_dir(ctx.mode) / "setup_checks.json").write_text(json.dumps(checks, default=str, indent=1))
    return {"names_source": p["names_source"], "deps_route": rec.get("route", "standin"), **{
        k: v for k, v in checks.items() if k not in ("rapidocr", "easyocr")}}


def setup_gate(ctx, m):
    fails = []
    for k in ("s1_pack", "presidio", "gliner", "privacy_filter") if real_backend() else ("s1_pack",):
        if not m.get(k):
            fails.append(f"{k} found nothing in the smoke sentence")
    if not m.get("minilm"):
        fails.append("embedding model returned nothing")
    for f in ("font_sans", "font_serif", "font_caveat"):
        if not m.get(f):
            fails.append(f"{f} missing")
    if not m.get("tab_truth"):
        fails.append("TAB truth empty")
    if not m.get("vrdu_sample"):
        fails.append("VRDU sample empty")
    return fails


LIMITS = {"s01_setup": 90, "s03_corpus": 120, "s04_ingest": 600, "s05_index": 120, "s06_retrieve": 360,
          "s08_score": 240, "s09a_tab": 240, "s09b_vrdu": 360, "s09_estimate": 240, "s10_loop": 120, "s11_release": 360}


def _ka(fn, name):
    def run(ctx):
        with keepalive(ctx, name, LIMITS.get(name, 240)):
            return fn(ctx)
    run.__name__ = getattr(fn, "__name__", name)
    return run


def _cov_components(ctx, mode):
    return [{"component": c} for c in COMPONENTS]


def _cov_tab(ctx, mode):
    return [{"dataset": "tab"}]


STAGES = [
    Stage("s01_setup", "local", run=_ka(setup, "s01_setup"), gate={"check": setup_gate}, coverage=_cov_components),
    Stage("s02_prose", "llm", build=prose.build, schema=prose.schema,
          gate={"min_rows": 100, "min_parse_rate": 0.85, "max_duplicate_cells": 0}),
    Stage("s03_corpus", "local", run=_ka(render.run, "s03_corpus"), gate={"check": render.gate_check}, coverage=render.coverage),
    Stage("s04_ingest", "local", run=_ka(ingest.run, "s04_ingest"), gate={"check": ingest.gate_check}, coverage=ingest.coverage),
    Stage("s05_index", "local", run=_ka(query.run_index, "s05_index"), gate={"check": query.index_gate}, coverage="derived"),
    Stage("s06_retrieve", "local", run=_ka(query.run_retrieve, "s06_retrieve"), gate={"check": query.retrieve_gate},
          coverage=query.coverage_q),
    Stage("s07_answers", "llm", build=query.build_answers, schema=query.schema_answer,
          gate={"min_rows": 100, "min_parse_rate": 0.85, "max_duplicate_cells": 0}),
    Stage("s08_score", "local", run=_ka(query.run_score, "s08_score"), gate={"check": query.score_gate}, coverage="derived"),
    Stage("s09a_tab", "local", run=_ka(estimate.run_tab, "s09a_tab"), gate={"check": estimate.tab_gate}, coverage=_cov_tab),
    Stage("s09b_vrdu", "local", run=_ka(vrdu.run, "s09b_vrdu"), gate={"check": vrdu.gate}, coverage=vrdu.coverage),
    Stage("s09_estimate", "local", run=_ka(estimate.run, "s09_estimate"), gate={"check": estimate.estimate_gate}, coverage="derived"),
    Stage("s10_loop", "local", run=_ka(loop.run, "s10_loop"), gate={"check": loop.gate}, coverage="derived"),
    Stage("s11_release", "local", run=_ka(release.run, "s11_release"), gate={"check": release.gate}, coverage="derived"),
]


def analyze(ctx) -> None:
    analysis.analyze(ctx, "full")


def brief(ctx) -> list[str]:
    return ["Results tables are in results/ (t01-t10, items.csv, answers.csv, hypotheses.json); "
            "attach the results zip in the paper chat for the readout."]


def fake_response(model_id: str, prefix: str, item: str) -> str:
    if prefix == prose.PREFIX:
        return prose.fake_reply(item)
    return query.fake_answer(item)
