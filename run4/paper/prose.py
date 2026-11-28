"""s02 prose: the model writes non-identifying risk-engineering prose with slot placeholders only; a validator
keeps every unplanted identifier out, so the planted PII (filled into the slots afterwards) is the exact truth."""
from __future__ import annotations

import re

from . import plan as planmod

MODEL = "claude-haiku-5-5"
ATTEMPTS = 3                                            # first ask + up to 2 asks again

PREFIX = (
    "You write one passage of plain prose for a commercial insurance risk-control document.\n"
    "Rules, all mandatory:\n"
    "1. Use every slot you are given exactly as written, braces included (for example {PERSON_1}). Each slot "
    "must appear at least once. Do not invent other slots.\n"
    "2. Never write any personal name, company name, place name, street, phone number, email address, web "
    "address, date, year, policy or claim number, or any other number. People, places and identifiers appear "
    "only through the slots.\n"
    "3. Do not capitalise any word except the first word of a sentence and acronyms such as NFPA or OSHA.\n"
    "4. No headings, lists, bullet points, markdown, quotes around the whole text, or notes about these rules.\n"
    "5. Write in a neutral, professional loss-control engineering register.\n"
    "Reply with the passage only.\n"
)

SLOT_RE = re.compile(r"\{([A-Z]+_?\d*)\}")


def item_text(blk: dict) -> str:
    slots = " ".join("{" + k + "}" for k in blk["slots"])
    return (f"Document type: {blk['doctype']}. Section: {blk['section']}.\n"
            f"Write about {blk['words']} words. Content: {blk['guide']}.\n"
            f"Slots to use: {slots}")


def build(ctx) -> list[dict]:
    p = planmod.get_plan()
    cells = []
    for blk in planmod.blocks_for(ctx.mode, p):
        for attempt in range(1, ATTEMPTS + 1):          # attempts 2 and 3 are used only if earlier ones fail
            cells.append({"cell_id": f"prose|{blk['block_id']}|a{attempt}", "model": MODEL, "arm": "prose",
                          "prefix": PREFIX, "item": item_text(blk),
                          "meta": {"block_id": blk["block_id"], "doctype": blk["doctype"], "doc_id": blk["doc_id"],
                                   "page": blk["page"], "attempt": attempt}})
    return cells


def schema(text: str) -> dict:
    """A reply parses if it is non-empty prose; slot completeness and leakage are judged by the validator
    in s03 (a rejected block is asked again there, then replaced by a template)."""
    t = (text or "").strip()
    if len(t) < 40:
        raise ValueError("reply too short")
    return {"text": t}


# ---------------------------------------------------------------- validator
_STOP = set("""a an the and or of in on at to for by with from as is are was were be been being this that these
those it its their there here which who whom whose what when where why how all any each every some no not nor
but if then than so such very more most less least other another same own only also both either neither
north south east west northern southern eastern western upper lower main new old next last first second third
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december spring summer autumn fall winter will mark grant hall wood young rose lane
bill frank jack joy hope faith grace rich dean chase page park king long short white black green brown gray
grey bell rice cook miller baker turner hunter carter mason porter fisher walker cooper shepherd brook brooks
hill dale glen ray guy price love major minor field fields stone stones ford banks bush wells west waters
chamber marsh moore more best bond cash case clay cross day dawn dell drew earl ernest fair fay hale hart
holly hunt ivy jean jewel judge june kay lee lord mann march marshall may mercy miles moss noble paris penny
pierce pool reed rock rowe sage sharp sky snow sterling storm summers tate todd trace troy vale ward weaver
wolf worth york fire safety risk control plant site loss survey inspection report section manager supervisor
operations""".split())


def _lexicon():
    """Personal-name tokens from Faker's providers in every Latin-script locale (real runs), else the built-in
    lists; common English words are removed so ordinary prose is not rejected."""
    toks = set()
    try:
        import importlib
        import pkgutil

        import faker.providers.person as person_pkg
        for mod in pkgutil.iter_modules(person_pkg.__path__):
            try:
                m = importlib.import_module(f"faker.providers.person.{mod.name}")
                prov = getattr(m, "Provider", None)
                if prov is None:
                    continue
                for attr in ("first_names", "first_names_male", "first_names_female", "last_names",
                             "first_names_nonbinary"):
                    v = getattr(prov, attr, None)
                    if isinstance(v, dict):
                        v = list(v.keys())
                    for x in v or []:
                        for t in str(x).split():
                            if t.isalpha() and t.isascii() and len(t) >= 3:
                                toks.add(t.casefold())
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    for x in planmod._FB_FIRST + planmod._FB_LAST:
        toks.add(x.casefold())
    return toks - _STOP


_LEX = None


def lexicon():
    global _LEX
    if _LEX is None:
        _LEX = _lexicon()
    return _LEX


_DIGITS6 = re.compile(r"\d[\d\s\-./]{4,}\d")
_URLISH = re.compile(r"(@|https?://|www\.|\.com\b|\.org\b|\.net\b)", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def validate(text: str, slots: dict) -> list[str]:
    """Reasons to reject a block (empty list = accept)."""
    reasons = []
    found = set(SLOT_RE.findall(text))
    missing = [k for k in slots if k not in found]
    if missing:
        reasons.append("missing slots " + ",".join(missing))
    extra = [k for k in found if k not in slots]
    if extra:
        reasons.append("unknown slots " + ",".join(extra))
    bare = SLOT_RE.sub(" ", text)
    if _DIGITS6.search(bare) or re.search(r"\d{6,}", bare):
        reasons.append("digit run")
    if re.search(r"\b(19|20)\d{2}\b", bare):
        reasons.append("year-like number")
    if _URLISH.search(bare):
        reasons.append("email or url")
    lex = lexicon()
    sentences = re.split(r"(?<=[.!?])\s+", bare)
    for s in sentences:
        words = _WORD.findall(s)
        for j, w in enumerate(words):
            if j == 0 or not w[0].isupper() or w.isupper():
                continue
            if w.casefold() in lex:
                reasons.append(f"name-like token {w!r}")
                break
            if j + 1 < len(words) and words[j + 1][0].isupper() and not words[j + 1].isupper():
                reasons.append(f"capitalised bigram {w} {words[j + 1]}")
                break
    return reasons


# ---------------------------------------------------------------- templates (fallback, and stand-in replies)
_TEMPLATES = {
    "default": "During the visit to {SITE} the surveyor reviewed {section} with the operating team. "
               "The review covered current practices, recent changes and the controls that are in place. "
               "Records were generally available and staff described the routine checks they perform. "
               "Several items were discussed in detail and the team agreed to keep the findings under review.",
}


def template_text(blk: dict) -> str:
    base = _TEMPLATES["default"].replace("{section}", blk["section"])
    extra = []
    for k in blk["slots"]:
        if k in ("SITE", "CITY", "YEAR"):
            continue
        if k.startswith("AREA_"):
            n = k.split("_")[1]
            extra.append(f"In the {{AREA_{n}}} the surveyor recorded the deficiency \"{{CONDITION_{n}}}\".")
        elif k.startswith("CONDITION_"):
            continue
        elif k.startswith("PERSON_"):
            extra.append(f"The named contact for this item is {{{k}}}.")
        elif k.startswith("PHONE_"):
            extra.append(f"The contact can be reached at {{{k}}}.")
        elif k.startswith("EMAIL_"):
            extra.append(f"Written updates go to {{{k}}}.")
        elif k.startswith("SERIAL_"):
            extra.append(f"The equipment tag reads {{{k}}}.")
        elif k.startswith("CODE_"):
            extra.append(f"The applicable standard is {{{k}}}.")
        else:
            extra.append(f"Reference: {{{k}}}.")
    if "CITY" in blk["slots"]:
        extra.append("The facility is located in {CITY}.")
    if "YEAR" in blk["slots"]:
        extra.append("The visit took place in {YEAR}.")
    return base + " " + " ".join(extra)


def fill(text: str, slots: dict) -> str:
    def rep(m):
        k = m.group(1)
        v = slots.get(k)
        if v is None:
            return m.group(0)
        return v["value"] if isinstance(v, dict) else str(v)
    return SLOT_RE.sub(rep, text)


def fake_reply(item: str) -> str:
    """Deterministic stand-in reply for dry runs: a template passage using exactly the requested slots."""
    m = re.search(r"Slots to use: (.*)$", item, re.M)
    slots = SLOT_RE.findall(m.group(1)) if m else []
    sec = re.search(r"Section: ([^.]*)\.", item)
    blk = {"section": sec.group(1) if sec else "the site", "slots": {k: None for k in slots}}
    return template_text(blk)


def resolve_blocks(ctx, mode: str) -> dict:
    """block_id -> {"text": filled prose, "source": llm|template, "reasons": [...]}, using the s02 replies of
    this mode (blocks the pilot/canary subsample did not send use the template, source 'not_sampled')."""
    rows: dict = {}
    for r in ctx.stage_rows("s02_prose", mode):
        m = r.get("meta") or {}
        rows.setdefault(m.get("block_id"), {})[int(m.get("attempt", 1))] = r      # last row per cell wins
    out = {}
    for blk in planmod.blocks_for(mode):
        attempts = rows.get(blk["block_id"], {})
        source, reasons, raw, used = "not_sampled", [], None, 0
        for a in sorted(attempts):
            r = attempts[a]
            if r["status"] != "ok":
                reasons.append(f"a{a}:{r['status']}")
                continue
            cand = (r.get("parsed") or {}).get("text") or r.get("text") or ""
            why = validate(cand, blk["slots"])
            if not why:
                source, raw, used = "llm", cand, a
                break
            reasons.append(f"a{a}:" + "; ".join(why))
        if source != "llm" and attempts:
            source = "rejected"
        text = raw if source == "llm" else template_text(blk)
        out[blk["block_id"]] = {"text": fill(text, blk["slots"]), "source": source, "reasons": reasons,
                                "attempt": used}
    return out
