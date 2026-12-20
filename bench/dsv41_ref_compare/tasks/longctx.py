"""Long-context task: multi-needle retrieval, aggregation and state tracking over ~128K- and ~350K-token documents.

Every other task of the harness is short; this one covers the long-context blind spot with HARD (not single-needle) but EXACTLY gradable items.

Per length ONE document is generated deterministically (fixed seed): natural prose from the wikitext-2 raw train split (detokenised, articles in a
seeded hash order) with short planted notes between paragraphs. The document is the byte-identical START of the single user message of the three
requests of that length (``prefix_group`` = ``longctx128`` / ``longctx350``) so the prefix cache is hit; instructions + questions come AFTER it.

  r1  multi_needle    10 key -> value facts at depths 3 %..97 % (ten attribute families, varied phrasing), plus 5 look-alike decoys
                      (same attribute, digit-swapped key such as Velmora-17 / Velmora-71, different value)
  r2  aggregation     count / sum / max / min / arg-max over [TAG] entries scattered through the document; every asked tag has look-alike
                      siblings ([LEDGER-K3] vs [LEDGER-K8] vs [LEDGER-R3]) that must be ignored
  r3  state_tracking  final value / state of 10 entities (accounts, storage bays, valves, airships) after 4-7 ordered changes each, scattered
                      through the document, including overwrites / recounts / resets; the last change is placed at varied depths

Each request asks 10 questions and must be answered with ONE JSON object {"q1": .., "q10": ..} (a ```json fence or surrounding prose is tolerated);
every key is graded independently: numbers by numeric equality, strings after strip + casefold. Items: ``longctx128:r1:q1`` .. ``longctx350:r3:q10``
(3 requests x 10 items x 2 lengths = 60 items). Every answer comes from random identifiers / numbers planted in the document (no world knowledge).

``build(n, seed)``: n = number of REQUESTS PER LENGTH (None = all 3 -> 6 requests; build(1) = the r1 request of each length). Requests are returned
grouped by prefix_group (128k first); within a group the order r1, r2, r3 is fixed, so build(k) is a subset of build(k + 1) and ids never depend on n.

Documents are cached on disk at ``results/_cache/longctx_v<GEN_VERSION>_<length>_seed<seed>.json`` (``results/`` is git-ignored; delete the file to
force a rebuild) and memoised in-process, so build() is cheap to call twice. The filler corpus is ``Salesforce/wikitext`` / wikitext-2-raw-v1 / train,
pinned to a hub revision (one-off ~5 MB download). Token counts are tiktoken ``cl100k_base``, an approximation (the DeepSeek tokenizer differs by
+-15 %; the runner records the server-reported prompt_tokens); target + count are recorded in ``Request.strata``.

Self-test: ``python -m tasks.longctx`` (offline once the corpus is cached; ~10-30 s).
"""
from __future__ import annotations

import ast
import bisect
import hashlib
import json
import math
import os
import random
import re
import time

from common import RESULTS, Request, Response

NAME = "longctx"
GEN_VERSION = 1                       # bump when the generator changes: the cache key includes it
SEED = 20261220
LENGTHS = (("128k", 128_000), ("350k", 350_000))   # target cl100k tokens of the shared DOCUMENT (the questions add ~0.5 K)
PREFIX_GROUP = {"128k": "longctx128", "350k": "longctx350"}
RTYPES = ("r1", "r2", "r3")
KINDS = {"r1": "multi_needle", "r2": "aggregation", "r3": "state_tracking"}
GEN = {"max_tokens": 700, "temperature": 0.0, "thinking": "off"}
N_Q = 10
TOKEN_TOLERANCE = 0.003               # |doc tokens - target| <= 0.3 % of the target
CACHE_DIR = os.path.join(RESULTS, "_cache")
CORPUS_REPO = "Salesforce/wikitext"
CORPUS_CONFIG = "wikitext-2-raw-v1"
CORPUS_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"   # pinned hub commit -> byte-identical documents on every machine
CORPUS_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
DOC_OPEN = "<document>\n\n"
DOC_CLOSE = "\n\n</document>"

# ----------------------------------------------------------------------------------------------------------------------------- planted templates
# r1: (family, value kind, question, templates).  {K} = key, {V} = value.  Several phrasings per family so no single marker token finds them.
R1_FAMILIES = [
    ("calibration", "int6", "What is the calibration code for station {K}?", [
        "The calibration code for station {K} is {V}.",
        "Station {K} uses the calibration code {V}, according to the maintenance register.",
        "For the record, the calibration code assigned to station {K} is {V}.",
    ]),
    ("locker", "int6", "What is the locker combination at the {K} depot?", [
        "The locker combination at the {K} depot is {V}.",
        "Staff at the {K} depot open the main locker with the combination {V}.",
        "At the {K} depot, the locker combination was recorded as {V}.",
    ]),
    ("registration", "code", "What registration mark does the barge {K} carry?", [
        "The barge {K} carries the registration mark {V}.",
        "Painted on the hull of the barge {K} is its registration mark, {V}.",
        "Registry records list the barge {K} under the mark {V}.",
    ]),
    ("archive_pin", "int6", "What is the access PIN for the {K} archive?", [
        "The access PIN for the {K} archive is {V}.",
        "Visitors to the {K} archive must enter the access PIN {V}.",
        "The {K} archive can only be entered with the access PIN {V}.",
    ]),
    ("watchword", "word", "What is the watchword at outpost {K}?", [
        "The watchword at outpost {K} is {V}.",
        "Sentries at outpost {K} answer only to the watchword {V}.",
        "Anyone approaching outpost {K} must give the watchword {V}.",
    ]),
    ("serial", "code", "What serial number is stamped on beacon {K}?", [
        "Beacon {K} is stamped with the serial number {V}.",
        "The serial number stamped on beacon {K} reads {V}.",
        "Inspectors confirmed that beacon {K} bears the serial number {V}.",
    ]),
    ("ticket", "int6", "What is the number of the ferry ticket reserved for passenger {K}?", [
        "The ferry ticket reserved for passenger {K} is number {V}.",
        "Passenger {K} holds the reserved ferry ticket number {V}.",
        "A ferry ticket, number {V}, was reserved for passenger {K}.",
    ]),
    ("channel", "int3", "On which channel does relay {K} transmit?", [
        "Relay {K} transmits on channel {V}.",
        "The operators tuned relay {K} to transmit on channel {V}.",
        "Channel {V} is the one on which relay {K} transmits.",
    ]),
    ("deposit_box", "int4", "What is the number of the deposit box kept by client {K}?", [
        "Client {K} keeps deposit box number {V}.",
        "The deposit box kept by client {K} is number {V}.",
        "Deposit box {V} belongs to client {K}.",
    ]),
    ("password", "word", "What password does the terminal named {K} accept?", [
        "The terminal named {K} accepts the password {V}.",
        "To log in at the terminal named {K}, one types the password {V}.",
        "The password {V} unlocks the terminal named {K}.",
    ]),
]

# r2: tag families.  {T} = tag, {P} = party, {A} = amount.  Exactly one number per entry (the amount).
R2_FAMILIES = {
    "LEDGER": {"party": "company", "unit": "crowns", "lo": 12, "hi": 98, "templates": [
        "[{T}] {P} paid {A} crowns into the harbour fund.",
        "[{T}] A payment of {A} crowns was received from {P}.",
        "[{T}] {P} settled its account with {A} crowns.",
        "[{T}] Received from {P}: {A} crowns.",
    ]},
    "MANIFEST": {"party": "company", "unit": "crates", "lo": 6, "hi": 60, "templates": [
        "[{T}] {P} shipped {A} crates of dried fish.",
        "[{T}] {A} crates were loaded aboard for {P}.",
        "[{T}] Cargo note: {P} sent {A} crates of copper wire.",
        "[{T}] {P} dispatched {A} crates on the morning tide.",
    ]},
    "CENSUS": {"party": "settlement", "unit": "households", "lo": 40, "hi": 480, "templates": [
        "[{T}] The enumerators counted {A} households in {P}.",
        "[{T}] {P} reported {A} households to the census office.",
        "[{T}] In {P}, {A} households were recorded.",
        "[{T}] Census return from {P}: {A} households.",
    ]},
}
# (family, slot, n-records range); slot 0/1 = asked tags, slot 2 = look-alike distractor tag that is never asked about
R2_TAGS = [("LEDGER", 0, (5, 7)), ("LEDGER", 1, (3, 5)), ("LEDGER", 2, (2, 3)),
           ("MANIFEST", 0, (4, 6)), ("MANIFEST", 1, (3, 5)), ("MANIFEST", 2, (2, 3)),
           ("CENSUS", 0, (3, 5)), ("CENSUS", 1, (4, 7)), ("CENSUS", 2, (2, 3))]
R2_QUESTIONS = [("LEDGER", 0, "count"), ("LEDGER", 0, "sum"), ("LEDGER", 1, "max"), ("LEDGER", 1, "argmax"),
                ("MANIFEST", 0, "count"), ("MANIFEST", 0, "sum"), ("MANIFEST", 1, "min"),
                ("CENSUS", 0, "max"), ("CENSUS", 0, "argmax"), ("CENSUS", 1, "count")]
R2_QTEXT = {
    "count": "How many entries are tagged [{T}]?",
    "sum": "What is the total number of {unit} over all entries tagged [{T}]?",
    "max": "What is the largest number of {unit} in any single entry tagged [{T}]?",
    "min": "What is the smallest number of {unit} in any single entry tagged [{T}]?",
    "argmax": "Which {party} is named in the entry tagged [{T}] that has the largest number of {unit}?",
}
COMPANY_SUFFIX = ["Mills", "Trading", "Brothers", "Cooperative", "Foundry", "Shipping", "Ropeworks", "Salters"]

# r3: state families.  {E} = entity, {V} = absolute value, {D} = delta, {S} = valve position, {L} = location.
R3_TEMPLATES = {
    "account": {
        "init": ["Account {E} was opened with a balance of {V} credits."],
        "inc": ["Account {E} received a deposit of {D} credits.", "The balance of account {E} changed by +{D} credits.",
                "{D} credits were transferred into account {E}."],
        "dec": ["A withdrawal of {D} credits was made from account {E}.", "The balance of account {E} changed by -{D} credits.",
                "Account {E} was charged a fee of {D} credits."],
        "set": ["Account {E} was reset by the auditors to a balance of exactly {V} credits.",
                "After a correction, the balance of account {E} was overwritten with {V} credits."],
    },
    "bay": {
        "init": ["Storage bay {E} held {V} drums at the start of the season."],
        "inc": ["{D} drums were added to storage bay {E}.", "A delivery brought {D} more drums into storage bay {E}."],
        "dec": ["{D} drums were taken out of storage bay {E}.", "Storage bay {E} shipped out {D} drums."],
        "set": ["A full recount of storage bay {E} found exactly {V} drums."],
    },
    "valve": {
        "init": ["The {E} valve was installed in the {S} position."],
        "set": ["The {E} valve was set to {S}.", "Engineers switched the {E} valve to {S}.",
                "After an inspection, the {E} valve was left {S}.", "Maintenance crews moved the {E} valve to {S}."],
        "reset": ["The {E} valve was reset to its default position, CLOSED."],
    },
    "airship": {
        "init": ["The airship {E} was moored at {L}."],
        "move": ["The airship {E} flew on to {L}.", "The airship {E} relocated to {L}.",
                 "Bad weather forced the airship {E} to divert to {L}.", "The airship {E} came to rest at {L}."],
    },
}
R3_ENTITIES = (("account", 3), ("bay", 2), ("valve", 3), ("airship", 2))
R3_QTEXT = {
    "account": "What is the balance of account {E}, in credits, after the last change to it in the document?",
    "bay": "How many drums are in storage bay {E} after the last change to it in the document?",
    "valve": "In which position is the {E} valve after its last change in the document? Answer OPEN, CLOSED or THROTTLED.",
    "airship": "Where is the airship {E} after its last recorded move in the document?",
}
VALVE_STATES = ("OPEN", "CLOSED", "THROTTLED")
PLACE_SUFFIX = ["Field", "Landing", "Haven", "Crossing", "Point"]

# ------------------------------------------------------------------------------------------------------------------------------- instructions
INTRO = ("The text between <document> and </document> above is a long compilation of encyclopedia articles. Short notes that are not part of "
         "the articles have been inserted between paragraphs at many places.")
SPECIFIC = {
    "r1": ("Some of these notes record codes, combinations, numbers and passwords that belong to named stations, depots, vessels, archives and "
           "similar things. Several names look alike: a note only counts for the exact name that is asked about."),
    "r2": ("Some of these notes are entries that begin with a tag in square brackets, for example [ABC-1]. An entry belongs to a tag only if it "
           "carries exactly that tag; tags that merely look similar are different tags and must be ignored."),
    "r3": ("Some of these notes record changes to accounts, storage bays, valves and airships. Apply the changes in the order in which they "
           "appear in the document: a reset, recount, correction or overwrite replaces the previous value, and later changes apply on top of it."),
}
ANSWER_FORMAT = ("Answer the ten questions below using only information stated in the document. Reply with exactly one JSON object and "
                 "nothing else, with the keys \"q1\" to \"q10\":\n"
                 "{\"q1\": <answer>, \"q2\": <answer>, ..., \"q10\": <answer>}\n"
                 "Write numeric answers as JSON numbers (digits only: no units, no thousands separators) and text answers as JSON strings, "
                 "spelled exactly as in the document.")


def _suffix(rtype: str, questions: list) -> str:
    lines = ["", "", INTRO + " " + SPECIFIC[rtype], "", ANSWER_FORMAT, "", "Questions:"]
    lines += ["q%d: %s" % (i + 1, q) for i, q in enumerate(questions)]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------------------------- tokenizer
_ENC = None


def _encoder():
    global _ENC
    if _ENC is None:
        # keep the one-off cl100k download out of the (pruned) temp dir; results/ is git-ignored
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(CACHE_DIR, "tiktoken"))
        import tiktoken
        _ENC = tiktoken.get_encoding("cl100k_base")
    return _ENC


def _ntok(text: str) -> int:
    return len(_encoder().encode_ordinary(text))


# ------------------------------------------------------------------------------------------------------------------------------- filler corpus
_CORPUS = None
_HEAD = re.compile(r"^((?:= )+)(.*?)((?: =)+)$")


def _detok(s: str) -> str:
    """Undo the wikitext tokenisation (`` @-@ ``, space before punctuation, split contractions) -> natural prose."""
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([.,;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{$]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", s)
    s = re.sub(r"(\w)s ' ", r"\1s' ", s)
    s = re.sub(r'" ([^"\n]*?) "', r'"\1"', s)
    return " ".join(s.split())


def _parse_wikitext(lines: list) -> list:
    """Rows of the raw split -> [(title, [block, ...])]; a block is one paragraph with any preceding (markdown) headings glued to it, so a planted
    note is never inserted between a heading and its paragraph."""
    articles: list = []
    title, blocks, pending = None, [], []
    for raw in lines:
        line = (raw or "").strip()
        if not line:
            continue
        m = _HEAD.match(line)
        if m and len(m.group(1)) == len(m.group(3)):
            level = len(m.group(1)) // 2
            text = _detok(m.group(2).strip())
            if level == 1:
                if title is not None and blocks:
                    articles.append((title, blocks))
                title, blocks, pending = text, [], ["# " + text]
            else:
                pending.append("#" * min(level, 4) + " " + text)
            continue
        para = _detok(line)
        if title is None or len(para) < 40:
            continue
        if pending:
            para = "\n\n".join(pending + [para])
            pending = []
        blocks.append(para)
    if title is not None and blocks:
        articles.append((title, blocks))
    return articles


def _load_corpus():
    """(articles, casefolded full text) of the pinned wikitext-2-raw-v1 train split (the full text is used to reject planted names that occur in it)."""
    global _CORPUS
    if _CORPUS is not None:
        return _CORPUS
    lines = None
    err = None
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        path = hf_hub_download(CORPUS_REPO, CORPUS_FILE, repo_type="dataset", revision=CORPUS_REVISION)
        lines = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    except Exception as e:                      # fall back to `datasets` (same files, same revision)
        err = e
        try:
            import datasets
            lines = list(datasets.load_dataset(CORPUS_REPO, CORPUS_CONFIG, split="train", revision=CORPUS_REVISION)["text"])
        except Exception as e2:
            raise RuntimeError("longctx: cannot load the filler corpus %s/%s@%s (%r; %r)" % (CORPUS_REPO, CORPUS_CONFIG, CORPUS_REVISION, err, e2))
    articles = _parse_wikitext(lines)
    full_cf = "\n".join(_detok(x) for x in lines if x and x.strip()).casefold()
    _CORPUS = (articles, full_cf)
    return _CORPUS


def _block_stream(articles: list, length: str, seed: int):
    """Deterministic, seed- and length-specific article order (sha1), all blocks of each article in their natural order."""
    keyed = []
    for idx, (title, blocks) in enumerate(articles):
        if len(blocks) < 3:
            continue
        txt = "".join(blocks)
        if len(txt.encode("utf-8")) - len(txt) > 0.02 * len(txt):    # skip articles heavy in non-Latin script
            continue
        keyed.append((hashlib.sha1(("%s:%s:%s:%d" % (seed, length, title, idx)).encode()).hexdigest(), idx))
    keyed.sort()
    for _, idx in keyed:
        yield from articles[idx][1]


# ------------------------------------------------------------------------------------------------------------------------------- planting plan
_ONSET = ["b", "br", "d", "dr", "f", "g", "gr", "h", "k", "kr", "l", "m", "n", "p", "r", "s", "st", "t", "tr", "v", "z"]
_VOWEL = ["a", "e", "i", "o", "u", "ae", "ia", "ou"]
_CODA = ["", "", "", "n", "r", "l", "s", "m", "nd", "rk", "th"]
_CODE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"      # no I / O


class _Namer:
    """Pronounceable pseudo-words that occur nowhere in the corpus (substring test) and are not substrings of one another."""

    def __init__(self, rng: random.Random, corpus_cf: str):
        self.rng, self.corpus_cf, self.used = rng, corpus_cf, []

    def word(self) -> str:
        for _ in range(20000):
            w = "".join(self.rng.choice(_ONSET) + self.rng.choice(_VOWEL) + self.rng.choice(_CODA) for _ in range(self.rng.randint(2, 3)))
            if not 5 <= len(w) <= 10:
                continue
            cf = w.casefold()
            if cf in self.corpus_cf or any(cf in u or u in cf for u in self.used):
                continue
            self.used.append(cf)
            return w
        raise RuntimeError("longctx: pseudo-name generator exhausted")

    def code(self) -> str:
        for _ in range(20000):
            r = self.rng
            c = "%s%s-%d%s" % (r.choice(_CODE_LETTERS), r.choice(_CODE_LETTERS), r.randint(100, 999), r.choice(_CODE_LETTERS))
            if c.casefold() not in self.corpus_cf and c.casefold() not in self.used:
                self.used.append(c.casefold())
                return c
        raise RuntimeError("longctx: code generator exhausted")


class _Plan:
    def __init__(self, rng: random.Random, corpus_cf: str):
        self.rng = rng
        self.names = _Namer(rng, corpus_cf)
        self.planted: list = []
        self.texts: set = set()
        self.pending: set = set()                 # rendered by fresh() but not planted yet

    def fresh(self, templates: list, **kw):
        """A rendering of one of ``templates`` (random order) that is neither planted nor pending yet (and reserve it), or None."""
        order = list(templates)
        self.rng.shuffle(order)
        for t in order:
            s = t.format(**kw)
            if s not in self.texts and s not in self.pending:
                self.pending.add(s)
                return s
        return None

    def plant(self, group: str, text: str, frac: float, **meta) -> None:
        if text in self.texts:
            raise RuntimeError("longctx: duplicate planted text %r" % text)
        self.pending.discard(text)
        self.texts.add(text)
        self.planted.append(dict(group=group, text=text, frac=round(frac, 6), seq=len(self.planted), **meta))


def _pack(qs: list) -> dict:
    out: dict = {"questions": [], "answers": {}, "types": {}, "detail": {}}
    for i, (q, a, t, det) in enumerate(qs):
        k = "q%d" % (i + 1)
        out["questions"].append(q)
        out["answers"][k] = a
        out["types"][k] = t
        out["detail"][k] = det
    return out


def _r1_value(p: _Plan, kind: str, avoid: set):
    r = p.rng
    while True:
        if kind == "int6":
            v = r.randint(100000, 999999)
        elif kind == "int4":
            v = r.randint(2100, 9999)
        elif kind == "int3":
            v = r.randint(100, 999)
        elif kind == "code":
            v = p.names.code()
        else:
            v = p.names.word().lower()
        if v not in avoid:
            avoid.add(v)
            return v


def _plan_r1(p: _Plan) -> dict:
    r = p.rng
    depths = [0.03 + i * (0.94 / 9) for i in range(10)]
    r.shuffle(depths)
    decoy_fams = set(r.sample(range(len(R1_FAMILIES)), 5))
    values: set = set()
    qs = []
    for i, (fam, kind, question, templates) in enumerate(R1_FAMILIES):
        base = p.names.word().capitalize()
        d1, d2 = r.sample(range(1, 10), 2)
        key = "%s-%d%d" % (base, d1, d2)
        value = _r1_value(p, kind, values)
        tpl = r.choice(templates)
        p.plant("r1", tpl.format(K=key, V=value), depths[i], role="needle", key=key)
        det = {"family": fam, "key": key, "depth": round(depths[i], 4), "decoy": None}
        if i in decoy_fams:
            dkey = "%s-%d%d" % (base, d2, d1)
            dval = _r1_value(p, kind, values)
            dfrac = depths[i]
            while abs(dfrac - depths[i]) < 0.1:
                dfrac = r.uniform(0.02, 0.98)
            dtpl = r.choice([t for t in templates if t != tpl])
            p.plant("r1", dtpl.format(K=dkey, V=dval), dfrac, role="decoy", key=dkey)
            det["decoy"] = {"key": dkey, "value": dval, "depth": round(dfrac, 4)}
        qs.append((question.format(K=key), value, "number" if kind.startswith("int") else "string", det))
    r.shuffle(qs)
    return _pack(qs)


def _plan_r2(p: _Plan) -> dict:
    r = p.rng
    letters = "BCDFGHJKLMNPRSTVWXZ"
    l1, l2 = r.sample(letters, 2)
    d1, d2 = r.sample("23456789", 2)
    tags = {"LEDGER": ("LEDGER-%s%s" % (l1, d1), "LEDGER-%s%s" % (l1, d2), "LEDGER-%s%s" % (l2, d1))}
    d1, d2 = r.sample("23456789", 2)
    a1, a2 = r.sample("ABCDEFGH", 2)
    tags["MANIFEST"] = ("MANIFEST-%s%s" % (d1, a1), "MANIFEST-%s%s" % (d1, a2), "MANIFEST-%s%s" % (d2, a1))
    l1, l2 = r.sample(letters, 2)
    d1, d2 = r.sample("23456789", 2)
    tags["CENSUS"] = ("CENSUS-%s%s" % (l1, d1), "CENSUS-%s%s" % (l2, d1), "CENSUS-%s%s" % (l1, d2))
    records: dict = {}
    for fam, slot, (lo, hi) in R2_TAGS:
        cfg = R2_FAMILIES[fam]
        tag = tags[fam][slot]
        recs = []
        for amount in r.sample(range(cfg["lo"], cfg["hi"] + 1), r.randint(lo, hi)):      # distinct amounts: max / min / arg-max are unique
            base = p.names.word().capitalize()
            party = base if cfg["party"] == "settlement" else "%s %s" % (base, r.choice(COMPANY_SUFFIX))
            frac = r.uniform(0.02, 0.98)
            p.plant("r2", r.choice(cfg["templates"]).format(T=tag, P=party, A=amount), frac, role="record", tag=tag)
            recs.append({"party": party, "amount": amount, "frac": round(frac, 4)})
        records[tag] = recs
    qs = []
    for fam, slot, op in R2_QUESTIONS:
        cfg = R2_FAMILIES[fam]
        tag = tags[fam][slot]
        amounts = [x["amount"] for x in records[tag]]
        if op == "count":
            ans = len(amounts)
        elif op == "sum":
            ans = sum(amounts)
        elif op == "max":
            ans = max(amounts)
        elif op == "min":
            ans = min(amounts)
        else:
            ans = max(records[tag], key=lambda x: x["amount"])["party"]
        q = R2_QTEXT[op].format(T=tag, unit=cfg["unit"], party=cfg["party"])
        det = {"family": fam, "tag": tag, "op": op, "n_records": len(amounts), "lookalikes": [t for t in tags[fam] if t != tag]}
        qs.append((q, ans, "string" if op == "argmax" else "number", det))
    r.shuffle(qs)
    return _pack(qs)


def _span(r: random.Random, k: int) -> list:
    """k sorted depths with >= 1.2 % spacing inside a random window, so the LAST change is not always near the end of the document."""
    for _ in range(10000):
        hi = r.uniform(0.40, 0.98)
        lo = r.uniform(0.01, hi - 0.30)
        xs = sorted(r.uniform(lo, hi) for _ in range(k))
        if all(b - a >= 0.012 for a, b in zip(xs, xs[1:])):
            return xs
    raise RuntimeError("longctx: cannot place updates")


def _plan_r3(p: _Plan) -> dict:
    r = p.rng
    qs = []
    for kind, count in R3_ENTITIES:
        T = R3_TEMPLATES[kind]
        places = ["%s %s" % (p.names.word().capitalize(), s) for s in r.sample(PLACE_SUFFIX, 5)] if kind == "airship" else None
        for _ in range(count):
            E = p.names.word().capitalize()
            ops: list = []
            texts: list = []
            if kind in ("account", "bay"):
                n = r.randint(4, 7) if kind == "account" else r.randint(4, 6)
                if kind == "account":
                    val, set_at = r.randrange(200, 910, 10), r.randrange(1, n)
                else:
                    val, set_at = r.randint(40, 160), (r.randrange(1, n) if r.random() < 0.6 else -1)
                texts.append(T["init"][0].format(E=E, V=val))
                ops.append(["init", val])
                for j in range(n):
                    while True:
                        if j == set_at:
                            v = r.randrange(100, 910, 10) if kind == "account" else r.randint(20, 150)
                            if v == val:
                                continue
                            s = p.fresh(T["set"], E=E, V=v)
                            op, new = ["set", v], v
                        else:
                            d = r.randrange(20, 410, 10) if kind == "account" else r.randint(3, 40)
                            sign = 1 if (r.random() < 0.5 or val - d < 0) else -1
                            s = p.fresh(T["inc" if sign > 0 else "dec"], E=E, D=d)
                            op, new = ["inc" if sign > 0 else "dec", d], val + sign * d
                        if s is not None:
                            break
                    texts.append(s)
                    ops.append(op)
                    val = new
                answer, typ = val, "number"
            elif kind == "valve":
                state = r.choice(VALVE_STATES)
                texts.append(T["init"][0].format(E=E, S=state))
                ops.append(["init", state])
                n = r.randint(4, 7)
                reset_at = r.randrange(1, n) if r.random() < 0.6 else -1
                for j in range(n):
                    if j == reset_at and state != "CLOSED":
                        state = "CLOSED"
                        texts.append(T["reset"][0].format(E=E))
                        ops.append(["reset", state])
                    else:
                        state = r.choice([s for s in VALVE_STATES if s != state])
                        texts.append(p.fresh(T["set"], E=E, S=state))
                        ops.append(["set", state])
                answer, typ = state, "string"
            else:
                loc = r.choice(places)
                texts.append(T["init"][0].format(E=E, L=loc))
                ops.append(["init", loc])
                n = r.randint(3, 6)
                for j in range(n):
                    loc = r.choice([x for x in places if x != loc])
                    texts.append(p.fresh(T["move"], E=E, L=loc))
                    ops.append(["move", loc])
                answer, typ = loc, "string"
            fracs = _span(r, len(texts))
            for t, f in zip(texts, fracs):
                if t is None:
                    raise RuntimeError("longctx: no unused phrasing left for %s %s" % (kind, E))
                p.plant("r3", t, f, role=kind, entity=E)
            det = {"type": kind, "entity": E, "n_changes": len(texts) - 1, "ops": ops,
                   "has_overwrite": any(o[0] in ("set", "reset") for o in ops[1:]) if kind != "valve" else any(o[0] == "reset" for o in ops),
                   "first_depth": round(fracs[0], 4), "last_depth": round(fracs[-1], 4)}
            if kind == "airship":
                det["places"] = places
            qs.append((R3_QTEXT[kind].format(E=E), answer, typ, det))
    r.shuffle(qs)
    return _pack(qs)


# ------------------------------------------------------------------------------------------------------------------------------- assembly
def _render(blocks: list, toks: list, planted_sorted: list) -> str:
    """Insert every planted note before the filler block at its depth fraction (by filler tokens); several notes at one gap keep plan order."""
    cum = [0]
    for t in toks:
        cum.append(cum[-1] + t)
    total, nb = cum[-1], len(blocks)
    ins: dict = {}
    for pl in planted_sorted:
        g = min(max(bisect.bisect_left(cum, pl["frac"] * total), 1), nb - 1)
        ins.setdefault(g, []).append(pl["text"])
    pieces: list = []
    for i, b in enumerate(blocks):
        pieces.extend(ins.get(i, ()))
        pieces.append(b)
    return DOC_OPEN + "\n\n".join(pieces) + DOC_CLOSE


def _assemble(stream, planted: list, target: int):
    enc = _encoder()
    planted_sorted = sorted(planted, key=lambda x: (x["frac"], x["seq"]))
    budget = target - sum(len(enc.encode_ordinary(x["text"])) + 1 for x in planted) - _ntok(DOC_OPEN + DOC_CLOSE)
    blocks: list = []
    toks: list = []
    it = iter(stream)

    def grow(k: int) -> None:                    # make sure at least k blocks are available
        while len(blocks) < k:
            try:
                b = next(it)
            except StopIteration:
                raise RuntimeError("longctx: corpus exhausted at %d blocks" % len(blocks))
            blocks.append(b)
            toks.append(len(enc.encode_ordinary(b)) + 1)

    m, acc = 0, 0
    while acc < budget:
        grow(m + 1)
        acc += toks[m]
        m += 1
    best = None
    tol = TOKEN_TOLERANCE * target
    for _ in range(12):
        doc = _render(blocks[:m], toks[:m], planted_sorted)
        n = len(enc.encode_ordinary(doc))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (doc, n, m)
        diff = n - target
        if abs(diff) <= tol:
            break
        if diff > 0:                             # drop trailing blocks, aiming at the middle of the tolerance band
            removed = 0
            while m > 10 and removed + toks[m - 1] <= diff:
                m -= 1
                removed += toks[m]
            if removed == 0:
                m -= 1
        else:
            added = 0
            while True:
                grow(m + 1)
                if added + toks[m] > -diff and added > 0:
                    break
                added += toks[m]
                m += 1
    return best


def _generate(length: str, target: int, seed: int) -> dict:
    t0 = time.time()
    articles, corpus_cf = _load_corpus()
    p = _Plan(random.Random("longctx:v%d:%s:%s" % (GEN_VERSION, length, seed)), corpus_cf)
    requests = {"r1": _plan_r1(p), "r2": _plan_r2(p), "r3": _plan_r3(p)}
    doc, ntok, nblocks = _assemble(_block_stream(articles, length, seed), p.planted, target)
    for pl in p.planted:                          # actual depth (characters) of each note in the final document
        pl["char_depth"] = round(doc.find(pl["text"]) / len(doc), 4)
    return {
        "version": GEN_VERSION, "length": length, "seed": seed, "target_tokens": target,
        "corpus": "%s/%s@%s (train)" % (CORPUS_REPO, CORPUS_CONFIG, CORPUS_REVISION),
        "document": doc, "doc_tokens": ntok, "doc_chars": len(doc), "filler_blocks": nblocks,
        "sha256": hashlib.sha256(doc.encode("utf-8")).hexdigest(),
        "planted": p.planted, "requests": requests, "gen_seconds": round(time.time() - t0, 2),
    }


_MEMO: dict = {}


def _cache_path(length: str, seed: int) -> str:
    return os.path.join(CACHE_DIR, "longctx_v%d_%s_seed%s.json" % (GEN_VERSION, length, seed))


def _doc_record(length: str, seed: int) -> dict:
    """The generated document + plan of one length: in-process memo -> disk cache -> generate (and write the cache)."""
    key = (length, seed)
    if key in _MEMO:
        return _MEMO[key]
    target = dict(LENGTHS)[length]
    path = _cache_path(length, seed)
    rec = None
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
            ok = (rec.get("version") == GEN_VERSION and rec.get("length") == length and rec.get("seed") == seed
                  and rec.get("target_tokens") == target
                  and hashlib.sha256(rec["document"].encode("utf-8")).hexdigest() == rec.get("sha256"))
            if not ok:
                rec = None
        except Exception:
            rec = None
    if rec is None:
        rec = _generate(length, target, seed)
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = "%s.tmp%d" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False)
        os.replace(tmp, path)
    _MEMO[key] = rec
    return rec


# ------------------------------------------------------------------------------------------------------------------------------- protocol
def _make_request(rec: dict, rtype: str) -> Request:
    length = rec["length"]
    pg = PREFIX_GROUP[length]
    rq = rec["requests"][rtype]
    items = ["%s:%s:q%d" % (pg, rtype, i + 1) for i in range(N_Q)]
    content = rec["document"] + _suffix(rtype, rq["questions"])
    gold = {
        "answers": rq["answers"], "types": rq["types"], "item_ids": {"q%d" % (i + 1): items[i] for i in range(N_Q)},
        "questions": rq["questions"], "detail": rq["detail"],
        "doc_sha256": rec["sha256"], "doc_tokens_tiktoken": rec["doc_tokens"], "prompt_tokens_tiktoken": rec["doc_tokens"] + _ntok_suffix(content, rec),
        "target_tokens": rec["target_tokens"], "gen_version": GEN_VERSION, "corpus": rec["corpus"],
    }
    return Request(
        id="%s:%s:%s" % (NAME, length, rtype), task=NAME,
        messages=[{"role": "user", "content": content}],
        gen=dict(GEN), gold=gold, items=items,
        strata={"kind": KINDS[rtype], "length": length, "target_tokens": rec["target_tokens"], "doc_tokens_tiktoken": rec["doc_tokens"]},
        cost_hint=200, prefix_group=pg,
    )


def _ntok_suffix(content: str, rec: dict) -> int:
    try:
        return _ntok(content[len(rec["document"]):])
    except Exception:
        return 0


def build(n: int | None = None, seed: int = SEED) -> list:
    """n = requests PER LENGTH (None = all 3). Grouped by prefix_group (128k then 350k); r1, r2, r3 within a group."""
    k = len(RTYPES) if n is None else max(0, min(len(RTYPES), int(n)))
    out = []
    if k == 0:
        return out
    for length, _target in LENGTHS:
        rec = _doc_record(length, seed)
        for rtype in RTYPES[:k]:
            out.append(_make_request(rec, rtype))
    return out


# ------------------------------------------------------------------------------------------------------------------------------- grading
_QKEY = re.compile(r"^\s*q\s*0*(\d{1,3})\s*$", re.I)


def _brace_end(s: str, j: int):
    depth, quote, esc = 0, None, False
    for k in range(j, min(len(s), j + 50000)):
        c = s[k]
        if quote:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return k
    return None


def _dict_candidates(text: str) -> list:
    """Every dict literal in ``text`` (strict JSON first, then a lenient Python-literal parse), plus dicts nested one level down."""
    dec = json.JSONDecoder()
    found: list = []
    i = 0
    while True:
        j = text.find("{", i)
        if j < 0:
            break
        obj, end = None, None
        try:
            obj, end = dec.raw_decode(text, j)
        except ValueError:
            k = _brace_end(text, j)
            if k is not None:
                frag = text[j:k + 1]
                frag = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", frag)))
                try:
                    obj, end = ast.literal_eval(frag), k + 1
                except Exception:
                    obj = None
        if isinstance(obj, dict):
            found.append(obj)
            found.extend(v for v in obj.values() if isinstance(v, dict))
            i = end
        else:
            i = j + 1
    return found


def _extract_answers(text: str) -> dict:
    """The answer object: the dict with the most q<n> keys (the last one on ties), keys normalised to 'q<n>'."""
    best, best_n = {}, 0
    for cand in _dict_candidates(text):
        norm = {}
        for k, v in cand.items():
            m = _QKEY.match(str(k))
            if m:
                norm["q%d" % int(m.group(1))] = v
        if norm and len(norm) >= best_n:
            best, best_n = norm, len(norm)
    return best


def _as_number(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, str):
        s = v.strip().strip("\"'`").strip()
        s = re.sub(r"(?<=\d)[,_ ](?=\d{3}(?!\d))", "", s)                  # thousands separators
        m = re.fullmatch(r"[^\d+\-.]{0,3}([+-]?\d+(?:\.\d+)?)(?:\s*[A-Za-z%]+)?\.?", s)
        if m:
            return float(m.group(1))
    return None


def _norm_str(v) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    s = " ".join(s.split()).strip().strip("\"'`").strip()
    s = s.rstrip(".").strip()
    return s.casefold()


def _answer_ok(gold, typ: str, ans) -> bool:
    try:
        if typ == "number":
            a = _as_number(ans)
            return a is not None and abs(a - float(gold)) <= 1e-6 * max(1.0, abs(float(gold)))
        return _norm_str(ans) == _norm_str(gold)
    except Exception:
        return False


def grade(req: Request, resp: Response) -> dict:
    out = {it: False for it in req.items}
    try:
        if resp is None or resp.error or resp.truncated:
            return out
        text = resp.content if isinstance(resp.content, str) else ""
        if not text.strip():
            return out
        ans = _extract_answers(text)
        if not ans:
            return out
        g = req.gold or {}
        answers, types = g.get("answers") or {}, g.get("types") or {}
        ids = g.get("item_ids") or {"q%d" % (i + 1): it for i, it in enumerate(req.items)}
        for q, item in ids.items():
            if item in out and q in ans and q in answers:
                out[item] = _answer_ok(answers[q], types.get(q, "string"), ans[q])
    except Exception:
        pass
    return out


# ------------------------------------------------------------------------------------------------------------------------------- self-test
def _tpl_regex(tpl: str, fixed: dict, groups: dict):
    pat = re.escape(tpl)
    for ph, lit in fixed.items():
        pat = pat.replace(re.escape("{%s}" % ph), re.escape(str(lit)))
    for ph, rx in groups.items():
        pat = pat.replace(re.escape("{%s}" % ph), "(?P<%s>%s)" % (ph, rx))
    return re.compile(pat)


def _parse_one(par: str, templates: list, fixed: dict, groups: dict):
    for t in templates:
        m = _tpl_regex(t, fixed, groups).fullmatch(par)
        if m:
            return m.groupdict()
    return None


def _rederive(rec: dict) -> dict:
    """Recompute every gold answer from the DOCUMENT TEXT alone (paragraph scan in document order + template regexes): independent of the
    plan bookkeeping that produced the gold."""
    doc = rec["document"]
    paras = doc.split("\n\n")
    fam = {f[0]: f for f in R1_FAMILIES}
    out: dict = {}
    for rtype in RTYPES:
        res = {}
        for q, det in rec["requests"][rtype]["detail"].items():
            if rtype == "r1":
                _, kind, _, templates = fam[det["family"]]
                hits = [x for x in paras if det["key"] in x]
                assert len(hits) == 1, (det["key"], hits)
                g = _parse_one(hits[0], templates, {"K": det["key"]}, {"V": r"[A-Za-z0-9-]+"})
                assert g, hits[0]
                res[q] = int(g["V"]) if kind.startswith("int") else g["V"]
            elif rtype == "r2":
                cfg = R2_FAMILIES[det["family"]]
                hits = [x for x in paras if x.startswith("[%s] " % det["tag"])]
                assert doc.count("[%s]" % det["tag"]) == len(hits) == det["n_records"], det
                recs = []
                for h in hits:
                    g = _parse_one(h, cfg["templates"], {"T": det["tag"]}, {"P": r".+?", "A": r"\d+"})
                    assert g, h
                    recs.append((g["P"], int(g["A"])))
                amounts = [a for _, a in recs]
                op = det["op"]
                res[q] = {"count": lambda: len(amounts), "sum": lambda: sum(amounts), "max": lambda: max(amounts),
                          "min": lambda: min(amounts), "argmax": lambda: max(recs, key=lambda x: x[1])[0]}[op]()
            else:
                E, kind = det["entity"], det["type"]
                T = R3_TEMPLATES[kind]
                hits = [x for x in paras if E in x]
                assert doc.count(E) == len(hits) == det["n_changes"] + 1, (E, len(hits), det["n_changes"])
                groups = {"V": r"\d+", "D": r"\d+", "S": "OPEN|CLOSED|THROTTLED", "L": r".+?"}
                state = None
                for idx, h in enumerate(hits):
                    hit = None
                    for op_name, tpls in T.items():
                        g = _parse_one(h, tpls, {"E": E}, groups)
                        if g is not None:
                            hit = (op_name, g)
                            break
                    assert hit, h
                    op_name, g = hit
                    assert (op_name == "init") == (idx == 0), (E, idx, h)
                    if op_name in ("init", "set") and kind in ("account", "bay"):
                        state = int(g["V"])
                    elif op_name == "inc":
                        state += int(g["D"])
                    elif op_name == "dec":
                        state -= int(g["D"])
                    elif op_name == "reset":
                        state = "CLOSED"
                    elif kind == "valve":
                        state = g["S"]
                    else:
                        state = g["L"]
                res[q] = state
        out[rtype] = res
    return out


def _check_record(rec: dict, reqs: list) -> None:
    doc = rec["document"]
    length = rec["length"]
    assert doc.startswith(DOC_OPEN) and doc.endswith(DOC_CLOSE)
    assert hashlib.sha256(doc.encode("utf-8")).hexdigest() == rec["sha256"]
    # shared prefix: byte-identical document at the start of every request of this length, instructions after it
    assert len(reqs) == 3 and {r.prefix_group for r in reqs} == {PREFIX_GROUP[length]}
    for r in reqs:
        c = r.messages[0]["content"]
        assert len(r.messages) == 1 and r.messages[0]["role"] == "user"
        assert c.startswith(doc) and c[len(doc):].startswith("\n\nThe text between <document>"), r.id
        assert c.encode("utf-8")[:len(doc.encode("utf-8"))] == doc.encode("utf-8")
        assert r.strata["doc_tokens_tiktoken"] == rec["doc_tokens"] and r.strata["target_tokens"] == rec["target_tokens"]
        assert len(r.items) == N_Q and len(set(r.items)) == N_Q and r.gold["doc_sha256"] == rec["sha256"]
    # every planted note exactly once, in plan (depth) order
    pos = []
    for pl in rec["planted"]:
        assert doc.count(pl["text"]) == 1, pl["text"]
        assert "\n\n" + pl["text"] + "\n\n" in doc, pl["text"]                  # a stand-alone paragraph
        pos.append(((pl["frac"], pl["seq"]), doc.find(pl["text"])))
    pos.sort()
    assert all(a[1] < b[1] for a, b in zip(pos, pos[1:])), "planted notes out of depth order"
    for pl in rec["planted"]:
        if pl["group"] == "r1":
            assert doc.count(pl["key"]) == 1, pl["key"]
    # needle depth spread 3 %..97 %
    nd = sorted(pl["char_depth"] for pl in rec["planted"] if pl.get("role") == "needle")
    assert len(nd) == 10 and 0.02 <= nd[0] <= 0.05 and 0.95 <= nd[-1] <= 0.985, nd
    # gold recomputed from the document text alone == gold
    re_ans = _rederive(rec)
    for rtype in RTYPES:
        gold = rec["requests"][rtype]["answers"]
        assert re_ans[rtype] == gold, (length, rtype, re_ans[rtype], gold)
        types = rec["requests"][rtype]["types"]
        for q, v in gold.items():
            assert (types[q] == "number") == (isinstance(v, int) and not isinstance(v, bool)), (rtype, q, v)
    # token count re-measured
    n = _ntok(doc)
    assert n == rec["doc_tokens"], (n, rec["doc_tokens"])
    assert abs(n - rec["target_tokens"]) <= TOKEN_TOLERANCE * rec["target_tokens"] + 1, (n, rec["target_tokens"])


def _wrong(v, typ):
    return (v + 1) if typ == "number" else (str(v) + "x")


def _check_grading(req: Request) -> None:
    g = req.gold
    ans, types = g["answers"], g["types"]
    allt = {i: True for i in req.items}
    allf = {i: False for i in req.items}
    perfect = json.dumps(ans)
    assert grade(req, Response(content=perfect, finish_reason="stop")) == allt, req.id
    as_strings = json.dumps({k: str(v) for k, v in ans.items()})                 # numbers as numeric strings are accepted
    assert grade(req, Response(content=as_strings, finish_reason="stop")) == allt, req.id
    shouty = json.dumps({k.upper(): (v.upper() if isinstance(v, str) else v) for k, v in ans.items()}, indent=2)
    assert grade(req, Response(content=shouty, finish_reason="stop")) == allt, req.id
    fenced = "Here are my answers.\n\n```json\n%s\n```\n" % json.dumps(ans, indent=2)
    assert grade(req, Response(content=fenced, finish_reason="stop")) == allt, req.id
    prose = "Sure! Based on the document: %s -- I hope this helps." % perfect
    assert grade(req, Response(content=prose, finish_reason="stop")) == allt, req.id
    pyish = "{%s,}" % ", ".join("'%s': %r" % (k, v) for k, v in ans.items())    # python-literal style with a trailing comma
    assert grade(req, Response(content=pyish, finish_reason="stop")) == allt, req.id
    for i, q in enumerate(sorted(ans, key=lambda s: int(s[1:]))):
        bad = dict(ans)
        bad[q] = _wrong(ans[q], types[q])
        exp = dict(allt)
        exp[req.items[i]] = False
        assert grade(req, Response(content=json.dumps(bad), finish_reason="stop")) == exp, (req.id, q)
    missing = {k: v for k, v in ans.items() if k != "q10"}
    exp = dict(allt)
    exp[req.items[9]] = False
    assert grade(req, Response(content=json.dumps(missing), finish_reason="stop")) == exp
    for resp in (Response(content=perfect, finish_reason="length"),                  # truncated
                 Response(content=perfect, error="HTTP 502"),                         # transport error
                 Response(content="", finish_reason="stop"),                          # empty
                 Response(content="   \n", finish_reason="stop"),
                 Response(content="I could not find these values in the document.", finish_reason="stop"),
                 Response(content=perfect[: len(perfect) // 2], finish_reason="stop"),  # cut-off JSON
                 Response(content="{{{ ]] q1: ???", finish_reason="stop"),
                 Response(content=json.dumps(list(ans.values())), finish_reason="stop"),
                 Response(content="", reasoning=perfect, finish_reason="stop")):      # answer only in the reasoning channel
        assert grade(req, resp) == allf, (req.id, resp)


def selftest() -> None:
    t0 = time.time()
    reqs = build(None)
    t_build = time.time() - t0
    t1 = time.time()
    again = build(None)
    t_again = time.time() - t1
    assert [r.to_json() for r in again] == [r.to_json() for r in reqs]
    assert t_again < 1.0, t_again
    # disk cache path: drop the memo, reload from results/_cache
    _MEMO.clear()
    t2 = time.time()
    reloaded = build(None)
    t_disk = time.time() - t2
    assert [r.to_json() for r in reloaded] == [r.to_json() for r in reqs]
    # protocol shape + stable subsets
    assert len(reqs) == 6 and len({r.id for r in reqs}) == 6
    items = [i for r in reqs for i in r.items]
    assert len(items) == 60 and len(set(items)) == 60
    assert items[0] == "longctx128:r1:q1" and items[-1] == "longctx350:r3:q10"
    for k in (0, 1, 2, 3):
        sub = build(k)
        assert len(sub) == 2 * k
        assert {r.id for r in sub} <= {r.id for r in reqs}
        for length, _ in LENGTHS:
            full_ids = [r.id for r in reqs if r.strata["length"] == length]
            assert [r.id for r in sub if r.strata["length"] == length] == full_ids[:k]
    for r in reqs:
        assert r.task == NAME and r.gen == GEN and r.tools is None
    summary = []
    for length, target in LENGTHS:
        rec = _doc_record(length, SEED)
        group = [r for r in reqs if r.strata["length"] == length]
        _check_record(rec, group)
        for r in group:
            _check_grading(r)
        summary.append("%s doc=%d tok (target %d, %+.2f %%), prompt~%d tok, %d chars, %d planted notes"
                       % (length, rec["doc_tokens"], target, 100.0 * (rec["doc_tokens"] - target) / target,
                          max(r.gold["prompt_tokens_tiktoken"] for r in group), rec["doc_chars"], len(rec["planted"])))
    # determinism: regenerate the 128k document from scratch, compare with the cache
    t3 = time.time()
    fresh = _generate("128k", 128_000, SEED)
    assert fresh["sha256"] == _doc_record("128k", SEED)["sha256"] and fresh["requests"] == _doc_record("128k", SEED)["requests"]
    t_regen = time.time() - t3
    print("OK longctx: 6 requests / 60 items; %s; build %.1fs, memo %.3fs, disk %.2fs, regen-128k %.1fs (identical), total %.1fs"
          % ("; ".join(summary), t_build, t_again, t_disk, t_regen, time.time() - t0))


if __name__ == "__main__":
    selftest()
