"""Detectors and OCR engines behind one interface. Real backend: Presidio + spaCy (S2), GLiNER-PII (S3),
OpenAI Privacy Filter (gate and shadow), RapidOCR with preprocessing retries (ingest OCR), EasyOCR
(independent OCR), MiniLM embeddings. Stand-in backend (dry runs only): deterministic substitutes with the
same shapes, so every later stage runs unchanged."""
from __future__ import annotations

import hashlib
import math
import random
import re

from . import deps
from .common import PF_MAP, real_backend, stable_hash
from .regexpack import Pack

GLINER_LABELS = {"person": "PERSON", "phone number": "PHONE", "email": "EMAIL", "address": "ADDRESS",
                 "date of birth": "DOB", "insurance number": "POLICY_NO", "claim number": "CLAIM_NO",
                 "tax identification number": "FEIN", "vehicle identification number": "VIN",
                 "license plate number": "PLATE", "agent code": "AGENT_CODE", "driver's license number": "DL_NO"}
PRESIDIO_MAP = {"PERSON": "PERSON", "URL": "URL", "CREDIT_CARD": "ACCOUNT", "IBAN_CODE": "ACCOUNT",
                "US_SSN": "ACCOUNT", "US_BANK_NUMBER": "ACCOUNT", "US_PASSPORT": "ACCOUNT", "US_ITIN": "ACCOUNT",
                "IP_ADDRESS": "URL"}
PRESIDIO_DROP = {"PhoneRecognizer", "EmailRecognizer", "UsLicenseRecognizer"}   # duplicated by S1


def _windows(text: str, size: int, overlap: int):
    """Character windows aligned to whitespace: yields (offset, chunk)."""
    if len(text) <= size:
        yield 0, text
        return
    pos = 0
    while pos < len(text):
        end = min(len(text), pos + size)
        if end < len(text):
            sp = text.rfind(" ", pos + size // 2, end)
            end = sp if sp > pos else end
        yield pos, text[pos:end]
        if end >= len(text):
            break
        nxt = end - overlap
        sp = text.find(" ", nxt)
        pos = sp + 1 if 0 <= sp < end else nxt


def _merge_frag(spans, text, gap=1):
    """Join adjacent fragments of the same type (token pieces from token classifiers)."""
    spans = sorted(spans, key=lambda s: s["start"])
    out = []
    for s in spans:
        if out and s["type"] == out[-1]["type"] and s["start"] - out[-1]["end"] <= gap and \
                text[out[-1]["end"]:s["start"]].strip() == "":
            out[-1]["end"] = max(out[-1]["end"], s["end"])
            out[-1]["score"] = min(out[-1]["score"], s["score"])
        else:
            out.append(dict(s))
    for s in out:                                 # trim surrounding whitespace
        while s["start"] < s["end"] and text[s["start"]].isspace():
            s["start"] += 1
        while s["end"] > s["start"] and text[s["end"] - 1].isspace():
            s["end"] -= 1
    return [s for s in out if s["end"] > s["start"]]


def _dedupe(spans):
    seen, out = set(), []
    for s in sorted(spans, key=lambda x: (x["start"], x["end"], x["type"])):
        k = (s["start"], s["end"], s["type"])
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


class Real:
    def __init__(self):
        deps.ensure()
        self._pf = self._gl = self._an = self._nlp = self._rapid = self._easy = self._emb = None
        self.s1 = Pack()

    # ---------------- detectors
    def presidio(self):
        if self._an is None:
            from presidio_analyzer import AnalyzerEngine
            an = AnalyzerEngine()
            for r in list(an.registry.recognizers):
                if type(r).__name__ in PRESIDIO_DROP:
                    an.registry.remove_recognizer(r.name)
            self._an = an
            self._nlp = an.nlp_engine.nlp["en"]
        return self._an

    def s2(self, text):
        an = self.presidio()
        out = []
        for off, chunk in _windows(text, 20000, 200):
            for r in an.analyze(text=chunk, language="en"):
                t = PRESIDIO_MAP.get(r.entity_type)
                if t:
                    out.append({"start": off + r.start, "end": off + r.end, "type": t, "score": round(float(r.score), 3),
                                "src": "S2"})
        return _dedupe(out)

    def orgloc(self, text):
        """ORG and LOCATION spans from the same spaCy model (used only by the blanket policy P1)."""
        self.presidio()
        out = []
        for off, chunk in _windows(text, 20000, 200):
            for e in self._nlp(chunk).ents:
                if e.label_ in ("ORG", "GPE", "LOC", "FAC"):
                    out.append({"start": off + e.start_char, "end": off + e.end_char,
                                "type": "ORG" if e.label_ == "ORG" else "LOCATION", "score": 1.0, "src": "S2"})
        return _dedupe(out)

    def s3(self, text):
        if self._gl is None:
            from gliner import GLiNER
            self._gl = GLiNER.from_pretrained(deps.model_path("gliner_pii"), local_files_only=True)
        out = []
        for off, chunk in _windows(text, 900, 120):
            if not chunk.strip():
                continue
            for e in self._gl.predict_entities(chunk, list(GLINER_LABELS), threshold=0.5):
                out.append({"start": off + e["start"], "end": off + e["end"], "type": GLINER_LABELS[e["label"]],
                            "score": round(float(e["score"]), 3), "src": "S3"})
        return _dedupe(out)

    def pf(self, text):
        if self._pf is None:
            import torch
            from transformers import pipeline
            self._pf = pipeline("token-classification", model=deps.model_path("privacy_filter"),
                                aggregation_strategy="simple", dtype=torch.bfloat16, device="cpu")
        out = []
        for off, chunk in _windows(text, 4000, 300):
            if not chunk.strip():
                continue
            raw = []
            for e in self._pf(chunk):
                t = PF_MAP.get(e["entity_group"])
                if t:
                    raw.append({"start": off + int(e["start"]), "end": off + int(e["end"]), "type": t,
                                "score": round(float(e["score"]), 3), "src": "PF"})
            out += _merge_frag(raw, text)
        return _dedupe(out)

    # ---------------- OCR
    def rapid(self):
        if self._rapid is None:
            from rapidocr import RapidOCR
            self._rapid = RapidOCR()
        return self._rapid

    def _rapid_once(self, arr):
        r = self.rapid()(arr)
        lines = []
        if r is None or r.boxes is None:
            return lines
        for box, txt, sc in zip(r.boxes, r.txts, r.scores):
            lines.append({"text": str(txt), "quad": [[float(x), float(y)] for x, y in box], "conf": float(sc)})
        return lines

    def ocr_ingest(self, img):
        """RapidOCR; a region with mean line confidence < 0.80 is retried with deskew, CLAHE contrast and 2x
        upscale (up to three retries), keeping the highest-confidence result. Quads in original pixels."""
        import cv2
        import numpy as np
        arr = np.array(img.convert("RGB"))
        best = self._rapid_once(arr)
        plain = [dict(l) for l in best]
        tries = [{"variant": "plain", "conf": _mean_conf(best), "lines": len(best), "plain": plain}]
        if _mean_conf(best) >= 0.80 and best:
            return best, tries
        cur = arr
        variants = []
        ang = _median_angle(best)
        h, w = arr.shape[:2]
        if abs(ang) > 0.5:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            rot = cv2.warpAffine(cur, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            Mi = cv2.invertAffineTransform(M)
            variants.append(("deskew", rot, lambda q, Mi=Mi: _affine(q, Mi)))
            cur = rot
            base_map = lambda q, Mi=Mi: _affine(q, Mi)  # noqa: E731
        else:
            base_map = lambda q: q  # noqa: E731
        lab = cv2.cvtColor(cur, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        clahe = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
        variants.append(("clahe", clahe, base_map))
        up = cv2.resize(clahe, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        variants.append(("upscale", up, lambda q, f=base_map: f([[x / 2.0, y / 2.0] for x, y in q])))
        for name, im, fmap in variants[:3]:
            got = self._rapid_once(im)
            for ln in got:
                ln["quad"] = fmap(ln["quad"])
            tries.append({"variant": name, "conf": _mean_conf(got), "lines": len(got)})
            if _mean_conf(got) > _mean_conf(best):
                best = got
        return best, tries

    def ocr_indep(self, img):
        import numpy as np
        if self._easy is None:
            import easyocr
            self._easy = easyocr.Reader(["en"], gpu=False, verbose=False,
                                        model_storage_directory=str(deps.HF_HOME / "easyocr"))
        arr = np.array(img.convert("RGB"))
        words = [{"text": str(t), "quad": [[float(x), float(y)] for x, y in q], "conf": float(c)}
                 for q, t, c in self._easy.readtext(arr)]
        return _group_words(words)

    # ---------------- embeddings
    def wp_count(self, texts):
        """MiniLM word pieces per text (no special tokens): the unit chunks are cut in (amendment A3)."""
        if getattr(self, "_tok", None) is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(deps.model_path("minilm"), local_files_only=True)
        return [len(self._tok(t, add_special_tokens=False)["input_ids"]) for t in texts]

    def embed(self, texts):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer
            self._emb = SentenceTransformer(deps.model_path("minilm"), device="cpu")
        v = self._emb.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, x)) for x in v]


def _mean_conf(lines):
    return sum(l["conf"] for l in lines) / len(lines) if lines else 0.0


def _median_angle(lines):
    angs = []
    for l in lines:
        (x0, y0), (x1, y1) = l["quad"][0], l["quad"][1]
        if x1 - x0 > 5:
            angs.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
    if not angs:
        return 0.0
    angs.sort()
    return angs[len(angs) // 2]


def _affine(q, M):
    return [[M[0][0] * x + M[0][1] * y + M[0][2], M[1][0] * x + M[1][1] * y + M[1][2]] for x, y in q]


def _group_words(words):
    """EasyOCR word boxes -> lines (same baseline band), words ordered left to right."""
    def cy(w):
        return sum(p[1] for p in w["quad"]) / 4

    def hh(w):
        ys = [p[1] for p in w["quad"]]
        return max(ys) - min(ys)
    words = sorted(words, key=lambda w: (cy(w), w["quad"][0][0]))
    lines = []
    for w in words:
        for ln in lines:
            if abs(cy(w) - ln["cy"]) < 0.5 * max(hh(w), ln["h"]):
                ln["words"].append(w)
                ln["cy"] = (ln["cy"] * (len(ln["words"]) - 1) + cy(w)) / len(ln["words"])
                break
        else:
            lines.append({"cy": cy(w), "h": hh(w), "words": [w]})
    out = []
    for ln in lines:
        ws = sorted(ln["words"], key=lambda w: min(p[0] for p in w["quad"]))
        text, wb, pos = "", [], 0
        for w in ws:
            if text:
                text += " "
                pos += 1
            wb.append({"start": pos, "end": pos + len(w["text"]), "quad": w["quad"]})
            text += w["text"]
            pos += len(w["text"])
        xs = [p[0] for w in ws for p in w["quad"]]
        ys = [p[1] for w in ws for p in w["quad"]]
        out.append({"text": text, "quad": [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]],
                    "conf": sum(w["conf"] for w in ws) / len(ws), "words": wb})
    return out


# ======================================================================== stand-in backend
_DROP = {"L0": 0.02, "L1": 0.06, "L2": 0.18, "L3": 0.40}


class StandIn:
    """Deterministic substitutes (dry runs only). OCR reads the planted lines and corrupts characters at a rate
    set by the damage level; detectors are the S1 pack plus a name lexicon with fixed miss rates."""

    def __init__(self):
        from .plan import get_plan
        self.s1 = Pack()
        names = set()
        for bz in get_plan()["businesses"]:
            for p in bz["persons"] + bz["workers"]:
                names.add(p["name"])
            for c in bz["claims"]:
                names.add(c["claimant"])
            names.add(bz["inspector"])
        self.names = sorted(names, key=len, reverse=True)

    def _names(self, text, src, miss):
        out = []
        for n in self.names:
            for m in re.finditer(re.escape(n), text):
                if stable_hash(src, n, m.start()) % 100 >= miss:
                    out.append({"start": m.start(), "end": m.end(), "type": "PERSON", "score": 0.9, "src": src})
        return out

    def s2(self, text):
        return _dedupe(self._names(text, "S2", 15))

    def orgloc(self, text):
        out = []
        for m in re.finditer(r"\b[A-Z][a-z]+ (?:Cold Storage|Logistics|Fabrication|Packaging|Plastics|Foods|"
                             r"Distribution|Metalworks|Printing|Millwork|Freight|Components|Chemicals|Supply|"
                             r"Textiles) (?:LLC|Inc\.|Co\.|Corp\.)", text):
            out.append({"start": m.start(), "end": m.end(), "type": "ORG", "score": 1.0, "src": "S2"})
        return out

    def s3(self, text):
        sp = [dict(s, src="S3") for s in self.s1.detect(text) if stable_hash("s3", s["start"]) % 100 >= 25]
        return _dedupe(sp + self._names(text, "S3", 20))

    def pf(self, text):
        sp = [dict(s, src="PF", type=("ACCOUNT" if s["type"] in ("POLICY_NO", "CLAIM_NO", "FEIN", "VIN",
                                                                     "AGENT_CODE", "DL_NO", "PLATE") else s["type"]))
              for s in self.s1.detect(text) if stable_hash("pf", s["start"], s["end"]) % 100 >= 10]
        return _dedupe(sp + self._names(text, "PF", 10))

    def _ocr(self, unit, salt):
        rng = random.Random(stable_hash(unit["unit"], salt))
        drop = _DROP[unit["damage"]] * (1.3 if unit.get("hand") else 1.0)
        from .render import standin_line_rect
        lines = []
        n = len(unit["gt_lines"])
        for k, t in enumerate(unit["gt_lines"]):
            chars = []
            for c in t:
                r = rng.random()
                if r < drop / 2:
                    continue
                if r < drop:
                    c = rng.choice("0O1lI5S8B ")
                chars.append(c)
            x0, y0, x1, y1 = standin_line_rect(unit, k, n)
            lines.append({"text": "".join(chars), "quad": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                          "conf": max(0.3, 1.0 - drop - rng.random() * 0.1)})
        return lines

    def ocr_ingest_unit(self, unit):
        lines = self._ocr(unit, "rapid")
        return lines, [{"variant": "plain", "conf": 0.9, "lines": len(lines), "plain": [dict(l) for l in lines]}]

    def ocr_indep_unit(self, unit):
        return self._ocr(unit, "easy")

    def wp_count(self, texts):
        return [int(math.ceil(1.3 * len(t.split()))) for t in texts]

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 128
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


_B = {}


def get():
    if "b" not in _B:
        _B["b"] = Real() if real_backend() else StandIn()
    return _B["b"]
