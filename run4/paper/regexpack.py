"""S1: the regex, checksum and dictionary recognizer pack written for this study (insurance identifiers plus
contact details). Pure Python, so it runs everywhere; RQ5 extends it with a deny-list and induced patterns."""
from __future__ import annotations

import re

from .plan import vin_valid

FEIN_PREFIXES = {f"{p:02d}" for p in list(range(1, 7)) + list(range(10, 17)) + list(range(20, 28)) +
                 list(range(30, 49)) + list(range(50, 69)) + list(range(71, 78)) + list(range(80, 89)) +
                 list(range(90, 96)) + [98, 99]}

_P = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+"), None),
    ("PHONE", re.compile(r"(?<![\w-])(?:\(\d{3}\)\s?|\d{3}[\-. ])\d{3}[\-. ]\d{4}(?![\w-])"), None),
    ("POLICY_NO", re.compile(r"\b(?:CPP|BOP|WC|CA|GL|UMB)[ \-]\d{6,7}-\d{2}\b"), None),
    ("CLAIM_NO", re.compile(r"\bCL-\d{2}-\d{7}\b|\b(?:19|20)\d{2}-WC-\d{6}\b"), None),
    ("AGENT_CODE", re.compile(r"\bAGT-\d{5}\b|\bPRD \d{4}-\d{2}\b"), None),
    ("VIN", re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b"), "vin"),
    ("FEIN", re.compile(r"(?<![\w-])\d{2}-\d{7}(?![\w-])"), "fein"),
    ("DOB", re.compile(r"(?i:\b(?:dob|d\.o\.b\.|date of birth|born)\b)[\s:]{0,4}(\d{1,2}/\d{1,2}/\d{2,4})"), 1),
    ("DL_NO", re.compile(r"(?i:driver'?s?\s+licen[cs]e(?:\s+no\.?)?|\bdl\b)[\s:#]{0,5}([A-Z]\d{3}-\d{4}-\d{4})"), 1),
    ("PLATE", re.compile(r"(?i:\bplate\b|\blicense plate\b|\btag\b)[\s:#]{0,4}([A-Z]{2,3}[ \-]?\d{4,5})\b"), 1),
    ("ADDRESS", re.compile(r"\b\d{3,5}\s+(?:[NSEW]\s+)?[A-Z][a-z]+\s+(?:St|Ave|Rd|Dr|Ln|Ct|Blvd|Way)\b"
                           r"(?:,\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+)?,\s*[A-Z]{2}(?:\s*\d{5})?)?"), None),
]


class Pack:
    def __init__(self, deny: dict | None = None, patterns: list | None = None):
        self.deny = deny or {}               # normalized value -> type
        self.extra = [(t, re.compile(p)) for t, p in (patterns or [])]

    def detect(self, text: str) -> list[dict]:
        out = []
        for typ, rx, mode in _P:
            for m in rx.finditer(text):
                if isinstance(mode, int):
                    s, e = m.start(mode), m.end(mode)
                else:
                    s, e = m.start(), m.end()
                val = text[s:e]
                if mode == "vin" and not vin_valid(val):
                    continue
                if mode == "fein" and val[:2] not in FEIN_PREFIXES:
                    continue
                out.append({"start": s, "end": e, "type": typ, "score": 1.0, "src": "S1"})
        for typ, rx in self.extra:
            for m in rx.finditer(text):
                out.append({"start": m.start(), "end": m.end(), "type": typ, "score": 0.9, "src": "S1"})
        if self.deny:
            low = text.casefold()
            for v, typ in self.deny.items():
                if len(v) < 5:
                    continue
                for m in re.finditer(re.escape(v), low):
                    out.append({"start": m.start(), "end": m.end(), "type": typ, "score": 0.9, "src": "S1"})
        return _dedupe(out)


def _dedupe(spans):
    spans = sorted(spans, key=lambda x: (x["start"], -(x["end"] - x["start"])))
    out = []
    for s in spans:
        if out and s["start"] >= out[-1]["start"] and s["end"] <= out[-1]["end"]:
            continue
        out.append(s)
    return out


def induce_pattern(value: str) -> str:
    """Character-class shape of a value as a regex (letters -> [A-Z]/[a-z], digits -> \\d, rest literal)."""
    out, prev, n = [], None, 0
    def cls(c):
        if c.isdigit():
            return r"\d"
        if c.isupper():
            return "[A-Z]"
        if c.islower():
            return "[a-z]"
        return re.escape(c)
    for c in value:
        k = cls(c)
        if k == prev:
            n += 1
        else:
            if prev is not None:
                out.append(prev + (f"{{{n}}}" if n > 1 else ""))
            prev, n = k, 1
    if prev is not None:
        out.append(prev + (f"{{{n}}}" if n > 1 else ""))
    return r"(?<![\w])" + "".join(out) + r"(?![\w])"
