"""Study dependencies: the instance's harness venv has no pip and installs no paper packages, so the study
installs its pinned packages itself into a private directory, downloads model weights at pinned revisions and
checks their sha256. Idempotent: every stage calls ensure(); a relaunched instance installs again."""
from __future__ import annotations

import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .common import ROOT, journal, mode_dir, real_backend, dump

REQ = Path(__file__).with_name("requirements-study.txt")
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
DEPS_DIR = Path(os.environ.get("TG_DEPS_DIR", str(Path.home() / f".tg_deps_py{sys.version_info[0]}{sys.version_info[1]}")))
HF_HOME = Path(os.environ.get("TG_HF_HOME", str(ROOT / "work" / "hf")))

MODELS = {
    "privacy_filter": {"repo": "openai/privacy-filter", "revision": "7ffa9a043d54d1be65afb281eddf0ffbe629385b",
                       "sha256": {"model.safetensors": "06f66b87650b988b04e218285f9fe3df6a4943416b6ffa8171f07bc56cf12a9d"}},
    "gliner_pii": {"repo": "urchade/gliner_multi_pii-v1", "revision": "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d",
                   "sha256": {}},
    "minilm": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
               "sha256": {}},
    # GLiNER builds its tokenizer from its base encoder's repository by name: pinned here, tokenizer files only
    "mdeberta": {"repo": "microsoft/mdeberta-v3-base", "revision": "a0484667b22365f84929a935b5e50a51f71f159d",
                 "sha256": {}, "patterns": ["*.json", "*.model", "*.txt"], "main_ref": True},
}
IMPORTS = ["pymupdf", "PIL", "numpy", "rapidocr", "easyocr", "presidio_analyzer", "spacy", "en_core_web_lg",
           "gliner", "transformers", "torch", "sentence_transformers", "faker", "rapidfuzz"]
_DONE = {"ok": False}


def _importable() -> list[str]:
    missing = []
    for m in IMPORTS:
        try:
            importlib.import_module(m)
        except Exception:  # noqa: BLE001
            missing.append(m)
    return missing


def _add_path() -> None:
    p = str(DEPS_DIR)
    if DEPS_DIR.exists() and p not in sys.path:
        sys.path.insert(0, p)
        importlib.invalidate_caches()


def _pip_cmds():
    """Install routes, in order: the venv's own pip; a helper venv made with the system python (same minor
    version); the pip zipapp from bootstrap.pypa.io."""
    yield [sys.executable, "-m", "pip"]
    helper = Path.home() / f".tg_pipvenv_py{sys.version_info[0]}{sys.version_info[1]}"
    sysp = shutil.which(f"python{sys.version_info[0]}.{sys.version_info[1]}") or shutil.which("python3")
    if sysp:
        if not (helper / "bin" / "pip").exists():
            subprocess.run([sysp, "-m", "venv", str(helper)], capture_output=True, text=True, timeout=600)
        if (helper / "bin" / "pip").exists():
            yield [str(helper / "bin" / "python"), "-m", "pip"]
    zipapp = Path.home() / "pip.pyz"
    try:
        if not zipapp.exists():
            urllib.request.urlretrieve("https://bootstrap.pypa.io/pip/pip.pyz", zipapp)
        yield [sys.executable, str(zipapp)]
    except Exception:  # noqa: BLE001
        return


def install() -> str:
    DEPS_DIR.mkdir(parents=True, exist_ok=True)
    errors = []
    for cmd in _pip_cmds():
        probe = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=120)
        if probe.returncode != 0:
            errors.append(f"{cmd[:2]}: {probe.stderr.strip()[-200:]}")
            continue
        args = cmd + ["install", "--no-input", "--disable-pip-version-check", "--target", str(DEPS_DIR),
                      "--upgrade", "--extra-index-url", TORCH_INDEX, "-r", str(REQ)]
        journal("DEPS", "installing study packages with " + " ".join(cmd[:3]))
        r = subprocess.run(args, capture_output=True, text=True, timeout=5400)
        if r.returncode == 0:
            return " ".join(cmd[:3])
        errors.append(f"{' '.join(cmd[:3])}: {r.stderr.strip()[-600:]}")
    raise RuntimeError("could not install the study packages: " + " | ".join(errors))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_models() -> dict:
    os.environ["HF_HOME"] = str(HF_HOME)
    from huggingface_hub import snapshot_download
    rec = {}
    for key, m in MODELS.items():
        path = Path(snapshot_download(m["repo"], revision=m["revision"], allow_patterns=_patterns(key)))
        if m.get("main_ref"):
            # libraries that resolve this repository by name (revision 'main') must land on the pinned snapshot
            ref = path.parents[1] / "refs" / "main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(m["revision"])
        for fname, want in m["sha256"].items():
            got = _sha256(path / fname)
            if got != want:
                raise RuntimeError(f"{m['repo']}@{m['revision'][:8]} {fname}: sha256 {got[:12]} != pinned {want[:12]}")
        rec[key] = {"repo": m["repo"], "revision": m["revision"], "path": str(path)}
    return rec


def ensure(mode: str | None = None) -> dict:
    """Make the real study stack importable (real runs); a no-op for the stand-in backend."""
    if _DONE["ok"] or not real_backend():
        return {}
    _add_path()
    route = "preinstalled"
    if _importable():
        route = install()
        _add_path()
    missing = _importable()
    if missing:
        raise RuntimeError(f"study packages still missing after install: {missing}")
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    models = fetch_models()
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    versions = {}
    for m in IMPORTS:
        mod = sys.modules.get(m) or importlib.import_module(m)
        versions[m] = getattr(mod, "__version__", getattr(mod, "VersionBind", ""))
    rec = {"route": route, "deps_dir": str(DEPS_DIR), "python": sys.version.split()[0], "versions": versions,
           "models": models}
    if mode:
        dump(mode_dir(mode) / "deps.json", rec)
    _DONE["ok"] = True
    from . import plan as planmod
    planmod.reset_cache()
    return rec


def _patterns(key):
    if key == "privacy_filter":
        return ["*.json", "model.safetensors", "*.txt", "*.model"]
    return MODELS[key].get("patterns")


def model_path(key: str) -> str:
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    from huggingface_hub import snapshot_download
    m = MODELS[key]
    return snapshot_download(m["repo"], revision=m["revision"], local_files_only=True, allow_patterns=_patterns(key))


def font_path(kind: str) -> Path:
    from rh import datapins
    return datapins.path({"sans": "font_dejavu_sans", "serif": "font_dejavu_serif", "caveat": "font_caveat"}[kind])
