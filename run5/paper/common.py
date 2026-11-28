"""Shared constants, paths, mode sizes, normalisation and small I/O helpers for the ap-twogate study."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from pathlib import Path

from rh.util import ROOT, RUNS, RESULTS, journal  # noqa: F401  (re-exported)

SEED = 20261118
# Bulky, regenerable artefacts (PDFs, images, per-document caches); not backed up. Dry runs (fake vendor) use
# their own folder: the instance self-check copies the repository, work/ included, into a scratch dry run, and the
# stand-in backend must never load the real run's caches (pilot run 2: I09 self-check failed, dry-run exit 20).
WORK = ROOT / ("work_dry" if os.environ.get("RH_FAKE_VENDOR", "") == "1" else "work")

# ---------------------------------------------------------------- backend selection
def fake_vendor() -> bool:
    return os.environ.get("RH_FAKE_VENDOR", "") == "1"


def real_backend() -> bool:
    """Real libraries (PyMuPDF, OCR engines, detectors, embeddings) on every real run; the stand-in backend
    only in dry runs (fake vendor), unless TG_DRY_REAL=1 asks a dry run to use the real libraries."""
    if not fake_vendor():
        return True
    return os.environ.get("TG_DRY_REAL", "") == "1"


# ---------------------------------------------------------------- sizes per mode (businesses; 4 documents each)
def n_businesses(mode: str) -> int:
    if mode == "pilot":
        return 3
    if mode == "canary":
        return 10
    if fake_vendor() and os.environ.get("TG_FULL_SIZE", "") != "1":
        return 6                          # dry runs only: a small full rung
    return 100


N_BUSINESSES_PLAN = 100                    # the plan always holds all 100; modes take a prefix

# ---------------------------------------------------------------- taxonomy
PII_TYPES = ["PERSON", "PHONE", "EMAIL", "ADDRESS", "DOB", "POLICY_NO", "CLAIM_NO", "FEIN", "VIN", "PLATE",
             "AGENT_CODE", "DL_NO"]
CONTACT = {"PERSON", "PHONE", "EMAIL", "ADDRESS", "DOB"}
IDENTIFIER = {"POLICY_NO", "CLAIM_NO", "FEIN", "VIN", "PLATE", "AGENT_CODE", "DL_NO"}
DIGIT_TYPES = {"PHONE"} | IDENTIFIER
MODALITIES = ["text", "scan", "photo"]
DAMAGE = ["L0", "L1", "L2", "L3"]
DOC_TYPES = ["survey", "inspection", "signin", "coi", "lossrun", "letter"]
POLICIES = ["P0", "P1", "P2", "P3"]
CONFIGS = ["C0", "C1", "C2", "CB", "CP3"]   # configurations with their own LLM calls (CP3: amendment A4)
CONFIG_POLICY = {"C0": "P0", "C1": "P2", "C2": "P2", "CB": "P1", "CP3": "P3"}
QSETS = ["pii", "reassembly", "pasted", "utility"]
PLACEHOLDER = {t: f"[{t}]" for t in PII_TYPES}

# Privacy Filter categories -> study taxonomy (group used for estimator strata)
PF_MAP = {"private_person": "PERSON", "private_phone": "PHONE", "private_email": "EMAIL",
          "private_address": "ADDRESS", "private_date": "DOB", "account_number": "ACCOUNT",
          "private_url": "URL", "secret": "SECRET"}


def group_of(t: str) -> str:
    if t in CONTACT:
        return "contact"
    return "identifier"


# ---------------------------------------------------------------- normalisation
_WS = re.compile(r"\s+")


def norm_text(s: str) -> str:
    return _WS.sub(" ", (s or "").casefold()).strip()


def digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def norm_value(value: str, typ: str) -> str:
    return digits(value) if typ in DIGIT_TYPES else norm_text(value)


def contains_value(text: str, value: str, typ: str) -> bool:
    v = norm_value(value, typ)
    if not v:
        return False
    if typ in DIGIT_TYPES:
        if len(v) < 5:
            return False
        return v in digits(text)
    return v in norm_text(text)


try:                                       # rapidfuzz on real runs; difflib in stand-in environments
    from rapidfuzz import fuzz as _fuzz

    def ratio(a: str, b: str) -> float:
        return float(_fuzz.ratio(a, b))

    def partial_ratio(a: str, b: str) -> float:
        return float(_fuzz.partial_ratio(a, b))
except Exception:  # noqa: BLE001
    import difflib

    def ratio(a: str, b: str) -> float:
        if not a and not b:
            return 100.0
        return 100.0 * difflib.SequenceMatcher(None, a, b).ratio()

    def partial_ratio(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        short, long_ = (a, b) if len(a) <= len(b) else (b, a)
        best = 0.0
        n = len(short)
        for i in range(0, max(1, len(long_) - n + 1)):
            best = max(best, difflib.SequenceMatcher(None, short, long_[i:i + n]).ratio())
            if best >= 0.999:
                break
        return 100.0 * best


def sim(a: str, b: str, typ: str) -> float:
    return ratio(norm_value(a, typ), norm_value(b, typ))


# ---------------------------------------------------------------- geometry
def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def union_box(boxes):
    boxes = [b for b in boxes if b]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def center_in(box, band) -> bool:
    cy = (box[1] + box[3]) / 2
    return band[0] <= cy <= band[1]


# ---------------------------------------------------------------- I/O
def mode_dir(mode: str) -> Path:
    p = RUNS / mode / "tg"
    p.mkdir(parents=True, exist_ok=True)
    return p


def work_dir(mode: str) -> Path:
    p = WORK / mode
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    tmp.write_bytes(data)
    os.replace(tmp, path)


def load(path: Path, default=None):
    if not path.exists():
        return default
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data)


def sha_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def stable_hash(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------- liveness for long local work
import contextlib  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402


@contextlib.contextmanager
def keepalive(ctx, stage: str, limit_min: float = 240.0):
    """Touch the heartbeat every minute while a local stage works (the monitor's stall check reads the last
    progress time). Stops touching after limit_min, so a genuine hang is still caught as a stall."""
    stop = threading.Event()
    hb = getattr(ctx, "hb", None)

    def loop():
        t0 = time.time()
        while not stop.wait(60):
            if time.time() - t0 > limit_min * 60:
                break
            try:
                hb.touch(stage=stage)
            except Exception:  # noqa: BLE001
                pass
    th = threading.Thread(target=loop, daemon=True)
    if hb is not None:
        hb.touch(stage=stage)
        th.start()
    try:
        yield
    finally:
        stop.set()
