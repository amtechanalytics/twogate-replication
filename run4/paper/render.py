"""s03 corpus: render the planned documents as PDFs (text pages, embedded placard photos, full-page scans and
handwritten sign-in sheets, each image at its damage level) and record the exact truth: every occurrence of
every planted value, with page character offsets on text layers and page boxes on images."""
from __future__ import annotations

import io
import math
import random
import re

from . import deps
from .common import DAMAGE, dump, load, mode_dir, real_backend, stable_hash, work_dir

PAGE_W, PAGE_H = 612.0, 792.0
DAMAGE_PARAMS = {
    "L0": {"rot": (0, 0), "blur": 0.0, "contrast": 1.0, "jpeg": 90, "persp": 0.0},
    "L1": {"rot": (1, 5), "blur": 0.5, "contrast": 1.0, "jpeg": 85, "persp": 0.0},
    "L2": {"rot": (5, 15), "blur": 1.0, "contrast": 0.6, "jpeg": 50, "persp": 0.0},
    "L3": {"rot": (15, 25), "blur": 1.5, "contrast": 0.4, "jpeg": 30, "persp": 0.06},
}


# ================================================================ shared: content of each page as text lines
def _wrap(text: str, width: int) -> list[str]:
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        out.append(cur)
    return out


def page_planned_items(pg: dict) -> list[dict]:
    """Items planted on a page (text-layer part), from slots, tables and extras."""
    items = []
    for blk in pg.get("blocks") or []:
        for k, v in blk["slots"].items():
            if isinstance(v, dict) and v.get("type") not in ("FACT_AREA", "FACT_COND"):
                items.append(v)
    t = pg.get("table") or {}
    items += t.get("items") or []
    items += t.get("extra_items") or []
    return items


def page_text_lines(pg: dict, prose: dict, width: int = 95) -> list[str]:
    lines = []
    if pg.get("title"):
        lines.append(pg["title"])
    for blk in pg.get("blocks") or []:
        lines += _wrap(prose[blk["block_id"]]["text"], width)
    t = pg.get("table")
    if t:
        for row in t["rows"]:
            lines.append("  |  ".join(row))
        lines += t.get("extra") or []
    return lines


# ================================================================ geometry helpers
def _rot_point(x, y, cx, cy, ang, ox, oy):
    """PIL rotate(angle, expand=True): counter-clockwise by ang degrees about the centre; ox, oy shift."""
    a = math.radians(ang)
    dx, dy = x - cx, y - cy
    rx = dx * math.cos(a) + dy * math.sin(a)
    ry = -dx * math.sin(a) + dy * math.cos(a)
    return rx + cx + ox, ry + cy + oy


def _inv3(m):
    a, b, c, d, e, f, g, h, i = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
            (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
            (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]


def _persp_coeffs(src, dst):
    """Coefficients PIL needs: maps output (dst) points to input (src) points."""
    # solve 8x8 linear system
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    n = 8
    M = [row[:] + [B[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[col][col]:
                fct = M[r][col] / M[col][col]
                M[r] = [a - fct * b for a, b in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


# ================================================================ real rendering
def _font(path, size):
    from PIL import ImageFont
    return ImageFont.truetype(str(path), size)


def _draw_lines_image(lines, items, hand, scan, rng):
    """Render lines to an RGB image; return image and the box of each item occurrence in image pixels."""
    from PIL import Image, ImageDraw
    fpath = deps.font_path("caveat" if hand else ("serif" if scan else "sans"))
    if scan:
        W, H, size, x0, y0, step = 1275, 1650, 38 if hand else 30, 110, 160, 92 if hand else 74
        bg, fg = (246, 244, 238), (25, 25, 30)
    else:
        W, H, size, x0, y0, step = 960, 420, 40, 40, 40, 82
        bg = rng.choice([(200, 30, 30), (240, 200, 40), (30, 90, 160), (235, 235, 230)])
        fg = (255, 255, 255) if bg[0] < 220 or bg == (30, 90, 160) else (20, 20, 20)
        if bg == (235, 235, 230):
            fg = (20, 20, 20)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    font = _font(fpath, size)
    boxes = []
    y = y0
    for line in lines:
        # shrink the font for long lines so they fit the width
        f = font
        while d.textlength(line, font=f) > W - 2 * x0 and f.size > 12:
            f = _font(fpath, f.size - 2)
        d.text((x0, y), line, font=f, fill=fg)
        for it in items:
            for m in re.finditer(re.escape(it["value"]), line):
                pre = line[:m.start()]
                bx0 = x0 + d.textlength(pre, font=f)
                bx1 = bx0 + d.textlength(it["value"], font=f)
                bb = f.getbbox(line)
                boxes.append({"item": it, "box": [bx0, y + bb[1], bx1, y + bb[3]]})
        y += step
    return img, boxes


def _damage(img, level, rng, boxes):
    """Apply the level's damage; transform item boxes into the damaged image's pixel frame."""
    from PIL import Image, ImageEnhance, ImageFilter
    p = DAMAGE_PARAMS[level]
    W, H = img.size
    pts = [[(b["box"][0], b["box"][1]), (b["box"][2], b["box"][1]), (b["box"][2], b["box"][3]),
            (b["box"][0], b["box"][3])] for b in boxes]
    if p["persp"]:
        k = p["persp"]
        src = [(0, 0), (W, 0), (W, H), (0, H)]
        dst = [(rng.uniform(0, k) * W, rng.uniform(0, k) * H), (W - rng.uniform(0, k) * W, rng.uniform(0, k) * H),
               (W - rng.uniform(0, k) * W, H - rng.uniform(0, k) * H), (rng.uniform(0, k) * W, H - rng.uniform(0, k) * H)]
        co = _persp_coeffs(src, dst)
        img = img.transform((W, H), Image.PERSPECTIVE, co, Image.BICUBIC, fillcolor=img.getpixel((2, 2)))
        a, b, c, d, e, f, g, h = co
        inv = _inv3([a, b, c, d, e, f, g, h, 1.0])
        def fwd(x, y):
            den = inv[6] * x + inv[7] * y + inv[8]
            return (inv[0] * x + inv[1] * y + inv[2]) / den, (inv[3] * x + inv[4] * y + inv[5]) / den
        pts = [[fwd(x, y) for x, y in q] for q in pts]
    lo, hi = p["rot"]
    if hi:
        ang = rng.uniform(lo, hi) * rng.choice([-1, 1])
        cx, cy = W / 2, H / 2
        rot = img.rotate(ang, expand=True, resample=Image.BICUBIC, fillcolor=img.getpixel((2, 2)))
        ox, oy = (rot.size[0] - W) / 2, (rot.size[1] - H) / 2
        pts = [[_rot_point(x, y, cx, cy, ang, ox, oy) for x, y in q] for q in pts]
        img = rot
    if p["contrast"] != 1.0:
        img = ImageEnhance.Contrast(img).enhance(p["contrast"])
    if p["blur"]:
        img = img.filter(ImageFilter.GaussianBlur(p["blur"]))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=p["jpeg"])
    out_boxes = []
    for b, q in zip(boxes, pts):
        xs, ys = [x for x, _ in q], [y for _, y in q]
        out_boxes.append({**b, "box": [min(xs), min(ys), max(xs), max(ys)]})
    return buf.getvalue(), img.size, out_boxes


def _placed_rect(rect, size):
    """The rectangle PyMuPDF fills when an image of `size` is inserted into `rect` keeping proportions."""
    x0, y0, x1, y1 = rect
    w, h = size
    s = min((x1 - x0) / w, (y1 - y0) / h)
    pw, ph = w * s, h * s
    px0, py0 = x0 + ((x1 - x0) - pw) / 2, y0 + ((y1 - y0) - ph) / 2
    return [px0, py0, px0 + pw, py0 + ph], s


def _find_all(text: str, value: str):
    """Occurrences of value in text, whitespace-insensitive (line wraps); yields (start, end)."""
    pat = r"\s+".join(re.escape(w) for w in value.split())
    if not pat:
        return
    for m in re.finditer(pat, text):
        yield m.start(), m.end()


def extract_text_lines(page):
    """Text lines of a PDF page from rawdict with per-character boxes: [{text, rect, chars:[box]}]."""
    out = []
    d = page.get_text("rawdict")
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            chars, boxes = [], []
            for sp in ln.get("spans", []):
                for ch in sp.get("chars", []):
                    chars.append(ch["c"])
                    boxes.append([round(v, 2) for v in ch["bbox"]])
            t = "".join(chars)
            if t.strip():
                out.append({"text": t, "rect": [round(v, 2) for v in ln["bbox"]], "chars": boxes})
    return out


def lines_to_text(lines):
    """Join lines with newlines; return text and per-line start offsets."""
    starts, parts, pos = [], [], 0
    for ln in lines:
        starts.append(pos)
        parts.append(ln["text"])
        pos += len(ln["text"]) + 1
    return "\n".join(parts), starts


def _render_real(doc, prose, out_pdf, img_dir):
    import pymupdf
    pdf = pymupdf.open()
    sans = str(deps.font_path("sans"))
    truth, distract, units = [], [], []
    for pi, pg in enumerate(doc["pages"]):
        page = pdf.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_font(fontname="dvs", fontfile=sans)
        rng = random.Random(stable_hash(doc["doc_id"], pi))
        if pg["kind"] == "scan":
            img, boxes = _draw_lines_image(pg["lines"], pg["items"], pg.get("hand"), True, rng)
            data, size, boxes = _damage(img, pg["damage"], rng, boxes)
            rect, s = _placed_rect([0, 0, PAGE_W, PAGE_H], size)
            page.insert_image(pymupdf.Rect(*rect), stream=data)
            u = {"unit": f"{doc['doc_id']}_{pi}_0", "page": pi, "modality": "scan", "damage": pg["damage"],
                 "rect": rect, "hand": bool(pg.get("hand"))}
            units.append(u)
            for b in boxes:
                x0, y0, x1, y1 = b["box"]
                pb = [rect[0] + x0 * s, rect[1] + y0 * s, rect[0] + x1 * s, rect[1] + y1 * s]
                truth.append({"type": b["item"]["type"], "value": b["item"]["value"], "page": pi, "modality": "scan",
                              "damage": pg["damage"], "unit": u["unit"], "box": [round(v, 2) for v in pb]})
            continue
        lines = page_text_lines(pg, prose)
        top, bottom = 54.0, PAGE_H - 54.0
        photo = pg.get("photo")
        text_rect = pymupdf.Rect(54, top, PAGE_W - 54, 430 if photo else bottom)
        small = any(len(row) > 5 for row in ((pg.get("table") or {}).get("rows") or [[]]))
        fs = 6.5 if small else (8.5 if pg.get("table") else 10)
        rc = page.insert_textbox(text_rect, "\n".join(lines), fontsize=fs, fontname="dvs")
        if rc < 0:
            page.insert_textbox(text_rect, "\n".join(lines), fontsize=fs * 0.8, fontname="dvs")
        if photo:
            img, boxes = _draw_lines_image(photo["lines"], photo["items"], False, False, rng)
            data, size, boxes = _damage(img, photo["damage"], rng, boxes)
            rect, s = _placed_rect([110, 450, 502, 730], size)
            page.insert_image(pymupdf.Rect(*rect), stream=data)
            u = {"unit": f"{doc['doc_id']}_{pi}_0", "page": pi, "modality": "photo", "damage": photo["damage"],
                 "rect": rect, "hand": False}
            units.append(u)
            for b in boxes:
                x0, y0, x1, y1 = b["box"]
                pb = [rect[0] + x0 * s, rect[1] + y0 * s, rect[0] + x1 * s, rect[1] + y1 * s]
                truth.append({"type": b["item"]["type"], "value": b["item"]["value"], "page": pi,
                              "modality": "photo", "damage": photo["damage"], "unit": u["unit"],
                              "box": [round(v, 2) for v in pb]})
        # text-layer truth from what PyMuPDF extracts
        tl = extract_text_lines(page)
        ptext, starts = lines_to_text(tl)
        _text_truth(pg, ptext, starts, tl, pi, truth, distract)
    pdf.save(out_pdf, garbage=3, deflate=True)
    return truth, distract, units


def _char_boxes(tl, starts, s, e):
    boxes = []
    for ln, st in zip(tl, starts):
        lo, hi = max(s, st), min(e, st + len(ln["text"]))
        if lo < hi:
            for k in range(lo - st, hi - st):
                if k < len(ln.get("chars") or []):
                    boxes.append(ln["chars"][k])
    from .common import union_box
    return union_box(boxes)


def _text_truth(pg, ptext, starts, tl, pi, truth, distract):
    seen = set()
    for it in page_planned_items(pg):
        key = (it["type"], it["value"])
        if key in seen:
            continue
        seen.add(key)
        for s, e in _find_all(ptext, it["value"]):
            rec = {"type": it["type"], "value": it["value"], "page": pi, "modality": "text", "damage": "L0",
                   "start": s, "end": e, "box": _char_boxes(tl, starts, s, e)}
            (distract if it["type"] == "DISTRACTOR" else truth).append(rec)
    # facts (utility gold) are not PII; distractors from slot values typed DISTRACTOR handled above


# ================================================================ stand-in rendering (dry runs)
def _render_standin(doc, prose):
    pages, truth, distract, units = [], [], [], []
    for pi, pg in enumerate(doc["pages"]):
        if pg["kind"] == "scan":
            rect = [0, 0, PAGE_W, PAGE_H]
            u = {"unit": f"{doc['doc_id']}_{pi}_0", "page": pi, "modality": "scan", "damage": pg["damage"],
                 "rect": rect, "hand": bool(pg.get("hand")), "gt_lines": pg["lines"]}
            units.append(u)
            _standin_unit_truth(u, pg["lines"], pg["items"], truth)
            pages.append({"lines": [], "image_units": [u["unit"]]})
            continue
        lines = page_text_lines(pg, prose)
        tl = []
        y = 54.0
        for t in lines:
            tl.append({"text": t, "rect": [54.0, y, 54.0 + 4.5 * len(t), y + 11.0],
                       "chars": [[54.0 + 4.5 * k, y, 54.0 + 4.5 * (k + 1), y + 11.0] for k in range(len(t))]})
            y += 12.0
        iu = []
        if pg.get("photo"):
            ph = pg["photo"]
            rect = [110.0, 450.0, 502.0, 730.0]
            u = {"unit": f"{doc['doc_id']}_{pi}_0", "page": pi, "modality": "photo", "damage": ph["damage"],
                 "rect": rect, "hand": False, "gt_lines": ph["lines"]}
            units.append(u)
            iu.append(u["unit"])
            _standin_unit_truth(u, ph["lines"], ph["items"], truth)
        ptext, starts = lines_to_text(tl)
        _text_truth(pg, ptext, starts, tl, pi, truth, distract)
        pages.append({"lines": tl, "image_units": iu})
    return {"pages": pages}, truth, distract, units


def standin_line_rect(u, k, n):
    x0, y0, x1, y1 = u["rect"]
    h = (y1 - y0) / max(n, 1)
    return [x0 + 10, y0 + k * h, x1 - 10, y0 + (k + 1) * h]


def _standin_unit_truth(u, lines, items, truth):
    for k, line in enumerate(lines):
        r = standin_line_rect(u, k, len(lines))
        for it in items:
            for m in re.finditer(re.escape(it["value"]), line):
                w = (r[2] - r[0]) / max(len(line), 1)
                truth.append({"type": it["type"], "value": it["value"], "page": u["page"], "modality": u["modality"],
                              "damage": u["damage"], "unit": u["unit"],
                              "box": [r[0] + w * m.start(), r[1], r[0] + w * m.end(), r[3]]})


# ================================================================ stage
def run(ctx) -> dict:
    from . import plan as planmod
    from . import prose as prosemod
    deps.ensure()
    mode = ctx.mode
    prose = prosemod.resolve_blocks(ctx, mode)
    docs = planmod.docs_for(mode)
    wd = work_dir(mode)
    (wd / "raw").mkdir(exist_ok=True)
    truth_all, distract_all, units_all, standin = [], [], [], {}
    real = real_backend()
    for k, d in enumerate(docs):
        if ctx.hb:
            ctx.hb.touch(stage="s03_corpus", done=k, total=len(docs))
        if real:
            t, ds, us = _render_real(d, prose, str(wd / "raw" / f"{d['doc_id']}.pdf"), wd)
        else:
            vdoc, t, ds, us = _render_standin(d, prose)
            standin[d["doc_id"]] = vdoc
        for n, x in enumerate(t):
            x["doc"] = d["doc_id"]
            x["id"] = f"{d['doc_id']}:t{n}"
        for n, x in enumerate(ds):
            x["doc"] = d["doc_id"]
            x["id"] = f"{d['doc_id']}:d{n}"
        for u in us:
            u["doc"] = d["doc_id"]
        truth_all += t
        distract_all += ds
        units_all += us
    md = mode_dir(mode)
    dump(md / "truth.json.gz", truth_all)
    dump(md / "distractors.json.gz", distract_all)
    dump(md / "units.json.gz", units_all)
    dump(md / "prose_resolved.json.gz", prose)
    if not real:
        dump(wd / "standin_docs.json.gz", standin)
    # planned vs found: every planned value must occur at least once where it was planted
    planned_missing = _planned_missing(docs, truth_all)
    llm_blocks = [v for v in prose.values() if v["source"] != "not_sampled"]
    rejected = [v for v in llm_blocks if v["source"] != "llm"]
    img = sum(1 for x in truth_all if x["modality"] != "text")
    return {"docs": len(docs), "pages": sum(len(d["pages"]) for d in docs), "truth_items": len(truth_all),
            "image_items": img, "image_share": round(img / max(len(truth_all), 1), 4),
            "distractors": len(distract_all), "units": len(units_all), "planned_missing": planned_missing[:20],
            "planned_missing_n": len(planned_missing), "blocks_sent": len(llm_blocks),
            "blocks_rejected": len(rejected),
            "rejected_share": round(len(rejected) / max(len(llm_blocks), 1), 4),
            "damage_counts": {L: sum(1 for x in truth_all if x["damage"] == L and x["modality"] != "text")
                              for L in DAMAGE}}


def _planned_missing(docs, truth):
    have = {(x["doc"], x["page"], x["type"], x["value"]) for x in truth}
    miss = []
    for d in docs:
        for pi, pg in enumerate(d["pages"]):
            if pg["kind"] == "scan":
                items = pg["items"]
            else:
                items = [i for i in page_planned_items(pg) if i["type"] != "DISTRACTOR"]
                items += (pg.get("photo") or {}).get("items") or []
            for it in items:
                if (d["doc_id"], pi, it["type"], it["value"]) not in have:
                    miss.append(f"{d['doc_id']}/p{pi}/{it['type']}:{it['value']}")
    return miss


def gate_check(ctx, m) -> list[str]:
    fails = []
    if m["planned_missing_n"]:
        fails.append(f"{m['planned_missing_n']} planted values not found where planted, e.g. {m['planned_missing'][:3]}")
    if not 0.25 <= m["image_share"] <= 0.35:
        fails.append(f"share of PII in images {m['image_share']} outside 0.25-0.35")
    if ctx.mode == "full" and m["rejected_share"] > 0.10:
        fails.append(f"prose rejection share {m['rejected_share']} > 0.10 after the asks")
    return fails


def coverage(ctx, mode):
    from . import plan as planmod
    units = []
    for d in planmod.docs_for(mode):
        units.append({"doctype": d["kind"]})
        for pg in d["pages"]:
            if pg["kind"] == "scan":
                units.append({"modality": "scan", "damage": pg["damage"]})
            elif pg.get("photo"):
                units.append({"modality": "photo", "damage": pg["photo"]["damage"]})
    return units


def ensure_raw(mode) -> int:
    """A relaunched instance has no work/ folder: re-render any missing raw PDF (deterministic: same plan, same
    prose from runs/, same seeded damage), so later stages find their inputs. Returns the number re-rendered."""
    if not real_backend():
        return 0
    from . import plan as planmod
    prose = load(mode_dir(mode) / "prose_resolved.json.gz")
    wd = work_dir(mode)
    (wd / "raw").mkdir(exist_ok=True)
    n = 0
    for d in planmod.docs_for(mode):
        p = wd / "raw" / f"{d['doc_id']}.pdf"
        if not p.exists():
            _render_real(d, prose, str(p), wd)
            n += 1
    return n


def load_truth(mode):
    md = mode_dir(mode)
    return load(md / "truth.json.gz", []), load(md / "distractors.json.gz", []), load(md / "units.json.gz", [])
