# semantic_extractor.py
#
# Module B — NVIDIA Nemotron-120B structured supply-chain extraction.
#
# Reconstruction (2026-05-16):
#   * Deep auditor-grade Pydantic schema (data categories, stated purpose,
#     cross-border transfer, relationship typing incl. joint_controller).
#   * Whole-policy extraction: extract_supply_chain() now accepts the FULL
#     policy text, chunks it internally under Nemotron's context budget,
#     pre-filters chunks to third-party-relevant passages (token economy),
#     extracts per chunk, then de-duplicates and merges entities across
#     chunks into a single coherent supply chain.
#
#   The previous design was fed only analyzer.py's truncated examples[:3]
#   (~600 chars of a multi-thousand-word policy) by batch_collect.py, which
#   starved the 120B model and produced 0-1 entities per company. The feed
#   is now the full policy; this module does the heavy lifting safely.

import os
import re
from functools import lru_cache
from pydantic import BaseModel, Field
from typing import List, Optional, Literal

# ── TEMP telemetry switch ─────────────────────────────────────────────────────
# Set SC_TRACE=1 to print pre-filter / chunking diagnostics. Off by default so
# production runs stay quiet. Remove this block + the _trace() calls once the
# pre-filter behaviour is confirmed.
SC_TRACE = os.environ.get("SC_TRACE", "") == "1"


def _trace(msg: str) -> None:
    if SC_TRACE:
        # ASCII-only: this repo runs on a GBK (Windows China) console that
        # raises UnicodeEncodeError on box-drawing / check glyphs.
        print(f"  [SC-TRACE] {msg}", flush=True)

# ==============================================================================
# 1. DEEP PYDANTIC SCHEMA (auditor-grade)
# ==============================================================================
# 'unknown' is an explicit member of relationship_type so the model always has
# a valid escape hatch — this prevents instructor validation retries/crashes on
# genuinely ambiguous passages instead of forcing a wrong 'processor' default.


class ThirdPartyEntity(BaseModel):
    source_quote: str = Field(
        min_length=10, max_length=800,
        description="Verbatim continuous passage containing the recipient and disclosure.",
    )
    third_party_name: str = Field(
        ...,
        description=(
            "The exact named entity or specific category "
            "(e.g., 'Google Analytics', 'advertising partners'). "
            "Do not extract the company itself."
        ),
    )
    relationship_type: Literal[
        "buyer", "processor", "ai_trainer", "joint_controller", "unknown"
    ] = Field(..., description="The legal/functional relationship.")
    data_categories_shared: List[str] = Field(
        ...,
        description=(
            "List of specific data types shared with this entity "
            "(e.g., 'IP address', 'location', 'browsing history')."
        ),
    )
    stated_purpose: str = Field(
        ...,
        description=(
            "The reason provided for sharing this data "
            "(e.g., 'cross-context behavioral advertising', 'cloud hosting')."
        ),
    )
    cross_border_transfer: Optional[bool] = Field(
        None,
        description=(
            "True if the policy explicitly mentions transferring data to this "
            "entity across international borders."
        ),
    )


class DataSupplyChain(BaseModel):
    entities: List[ThirdPartyEntity]


# ==============================================================================
# 2. LLM CLIENT
# ==============================================================================

MODEL_NAME = "nvidia/nemotron-3-super-120b-a12b"

@lru_cache(maxsize=1)
def _client():
    import instructor
    from openai import OpenAI

    return instructor.from_openai(OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=os.environ["NVIDIA_API_KEY"],
        timeout=300.0,
        max_retries=1,
    ))


# ==============================================================================
# 3. INTERNAL CHUNKING + RELEVANCE PRE-FILTER
# ==============================================================================
# Nemotron-3-super-120b has a large context window, but structured-output
# fidelity degrades and cost rises with very long inputs. We therefore window
# the policy into ~chunks and only spend tokens on chunks that actually contain
# third-party-sharing language.

# Words per chunk. ~1100 words ≈ ~1500 tokens of legal English — comfortably
# inside the model budget while keeping each extraction focused and accurate.
CHUNK_WORDS = 1100
# Sentence overlap between consecutive chunks so an entity introduced at a
# chunk boundary is not split away from its purpose/data clause.
CHUNK_OVERLAP_SENTS = 2

# A chunk is only sent to the LLM if it contains at least one of these signals.
RELEVANCE_PATTERN = re.compile(
    r"\b(shar(e|ed|ing)|disclos(e|ed|ing|ure)|provide[sd]?\s+to|"
    r"transfer(red|s|ring)?|sell|sold|sale|third[\s-]?part(y|ies)|"
    r"service provider|sub[\s-]?processor|processor|vendor|supplier|"
    r"partner|affiliate|subsidiar(y|ies)|advertis|analytics|"
    r"on our behalf|recipient|data broker|train(ing)?\s+(our|its|the)?\s*"
    r"(model|ai|llm)|process(es|ed|ing)?\s+(your|personal)\s+data)\b",
    re.IGNORECASE,
)

_SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+")


def _split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]
    return [p for p in parts if len(p) > 2]


def _chunk_policy(full_text: str) -> List[str]:
    """Window the full policy into overlapping, relevance-filtered chunks."""
    sentences = _split_sentences(full_text)
    if not sentences:
        return []

    chunks: List[str] = []
    cur: List[str] = []
    cur_words = 0

    for sent in sentences:
        w = len(sent.split())
        if cur and cur_words + w > CHUNK_WORDS:
            chunks.append(" ".join(cur))
            # carry an overlap tail into the next window
            cur = cur[-CHUNK_OVERLAP_SENTS:] if CHUNK_OVERLAP_SENTS else []
            cur_words = sum(len(s.split()) for s in cur)
        cur.append(sent)
        cur_words += w

    if cur:
        chunks.append(" ".join(cur))

    total = len(chunks)
    # Token economy: only keep chunks that actually discuss third parties.
    relevant, dropped = [], []
    for c in chunks:
        (relevant if RELEVANCE_PATTERN.search(c) else dropped).append(c)

    # Safety net: if the filter is too aggressive (e.g. unusual phrasing),
    # fall back to the full set rather than extracting nothing.
    fellback = not relevant
    sent = chunks if fellback else relevant

    _trace(f"policy words={len(full_text.split())}  "
           f"sentences={len(sentences)}")
    _trace(f"chunks generated   : {total}")
    _trace(f"dropped by prefilter: {len(dropped)}")
    _trace(f"sent to Nemotron   : {len(sent)}"
           + ("  (SAFETY-NET fallback: filter matched 0, sending ALL)"
              if fellback else ""))
    for i, c in enumerate(dropped):
        _trace(f"  - DROPPED chunk[{i}] ({len(c.split())}w): "
               f"{c[:160].strip()!r}")
    return sent


# ==============================================================================
# 4. CROSS-CHUNK MERGE / DE-DUPLICATION
# ==============================================================================

def _ground(rows, chunk, text):
    """Reject unsupported quotes and retain exact offsets for accepted mentions."""
    accepted = []
    for item in rows:
        quote = item.get("source_quote", "").strip()
        name = item.get("third_party_name", "").strip()
        if not quote or not name or quote not in chunk or quote not in text:
            continue
        if not re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", quote, re.I):
            continue
        start = text.index(quote)
        accepted.append(dict(item, source_quote=quote, source_start=start, source_end=start+len(quote)))
    return accepted


def _merge_entities(raw: List[dict]) -> List[dict]:
    """Deduplicate overlap without combining different roles or passages."""
    seen = set()
    rows = []
    for item in raw:
        key = (item["third_party_name"].casefold(), item["relationship_type"], item["source_quote"])
        if key not in seen:
            rows.append(item)
            seen.add(key)
    return rows


# ==============================================================================
# 5. SYSTEM PROMPT (auditor-grade)
# ==============================================================================

def _system_prompt(company_name: str) -> str:
    return (
        "You are a senior data-protection auditor performing a forensic review "
        f"of {company_name}'s privacy policy to map its COMPLETE data supply "
        "chain. You parse deliberately vague legal language with rigor and you "
        "never let hedging phrasing ('may', 'such as', 'including but not "
        "limited to', 'trusted partners') cause you to omit a disclosed "
        "recipient.\n\n"
        "TASK\n"
        "From the passage below, extract EVERY distinct external recipient of "
        "personal data — whether named (e.g. 'Google Analytics', 'Stripe') or "
        "described only as a category (e.g. 'advertising partners', 'service "
        "providers', 'affiliates'). Extract each one separately; do not collapse "
        "distinct recipients into a single generic blob.\n\n"
        "RELATIONSHIP CLASSIFICATION — DEFINITIONAL TEST\n"
        "Apply this decision test to EACH recipient. The pivotal question is: "
        "WHO controls the data once the recipient has it?\n"
        "- 'processor': a vendor that may use the data ONLY to perform a "
        "service FOR the company, under the company's instructions, and may "
        "NOT use it for its own goals. Examples: AWS/cloud hosting, payment "
        "processing, email/SMS delivery, customer-support tooling, basic "
        "first-party analytics, security scanning. Litmus: if the recipient "
        "would have to delete the data when the contract ends and cannot "
        "exploit it independently, it is a processor.\n"
        "- 'buyer': the passage explicitly describes a purchase or sale of "
        "data to this recipient. Independent use alone is insufficient. "
        "Do not label legal disclosures, inbound sources, a sale of the "
        "company or a statutory opt-out notice as evidence of a purchase.\n"
        "- 'ai_trainer': receives data specifically to train, fine-tune, or "
        "improve machine-learning / foundation / generative-AI models.\n"
        "- 'joint_controller': the recipient and the company TOGETHER decide "
        "the purposes/means of processing — co-branded services, ad "
        "co-controllership, shared-decision data exchanges (e.g. a credit "
        "bureau and a furnisher jointly determining reporting).\n"
        "- 'unknown': a recipient is clearly disclosed but the passage gives "
        "genuinely insufficient context to assign any role above. Use this "
        "instead of guessing. NEVER invent a relationship. Do NOT use "
        "'processor' as a lazy default — 'unknown' is the correct fallback "
        "when the role is unclear.\n\n"
        "Use only evidence in the passage. Never infer a role from "
        "industry or company identity. Exclude denials and inbound-only sources. "
        "For each row copy source_quote exactly, including the recipient name "
        "and the language describing disclosure. Do not translate names or quotes.\n"
        "STRICT LOCAL ATTRIBUTION (ANTI-LAZINESS — CRITICAL)\n"
        "Only extract data categories that are EXPLICITLY linked to the "
        "SPECIFIC recipient in the CURRENT text passage. If the text says "
        "'we share data with X' but does not specify WHAT data goes to X, you "
        "MUST set data_categories_shared to an empty list []. If the passage "
        "only loosely implies a type, you may use ['unspecified']. Do NOT "
        "copy a global enumeration (e.g. a CCPA 'categories of personal "
        "information we collect' list, or a master data-types section) onto "
        "every recipient. A recipient gets a category ONLY if the passage "
        "ties that category to THAT recipient. Identical long category lists "
        "repeated across multiple recipients is a forensic error and will be "
        "rejected.\n\n"
        "FIELD RULES\n"
        "- data_categories_shared: SPECIFIC data types the passage attributes "
        "to THIS recipient, in the policy's own terms (e.g. 'IP address', "
        "'precise location', 'credit history', 'SSN'). Empty list [] if the "
        "passage does not say what this recipient receives.\n"
        "- stated_purpose: the passage's stated reason for THIS sharing, "
        "tightly paraphrased (e.g. 'creditworthiness evaluation', 'cloud "
        "hosting', 'fraud prevention'). If none stated, use 'not stated'.\n"
        "- cross_border_transfer: true ONLY if the passage explicitly ties "
        "this recipient to an international/cross-border transfer (outside "
        "EEA, SCCs, Data Privacy Framework, transfer to the US). Else null.\n\n"
        "HARD CONSTRAINTS\n"
        f"1. NEVER extract '{company_name}', its own brands/products, or 'you'/"
        "'the user' as a third party. Only OUTSIDE organizations.\n"
        "2. If the passage names no external recipient, return an empty list. "
        "Do not fabricate entities to fill the schema.\n"
        "3. Keep names and quotations in the original language. Use English for "
        "other fields.\n"
        "4. Be exhaustive on RECIPIENTS but conservative on ATTRIBUTION: list "
        "every distinct recipient, but only the data/purpose the passage "
        "actually ties to each one."
    )


# ==============================================================================
# 6. PUBLIC API
# ==============================================================================

def _extract_one_chunk(chunk: str, company_name: str) -> Optional[List[dict]]:
    """Return None for failed chunks, preserving successful empty lists."""
    try:
        result = _client().chat.completions.create(
            model=MODEL_NAME,
            response_model=DataSupplyChain,
            max_retries=1,
            # Deterministic: identical policy text must yield identical
            # extraction across runs, or the research dataset is not
            # reproducible. temperature=0 also tightens instruction-following
            # for the classification rules in the system prompt.
            temperature=0,
            messages=[
                {"role": "system", "content": _system_prompt(company_name)},
                {"role": "user", "content": chunk},
            ],
        )
        return [e.model_dump() for e in result.entities]
    except Exception as e:  # noqa: BLE001 — one bad chunk must not sink the company
        print(f"      [!] chunk extraction failed: {type(e).__name__}")
        return None


def extract_supply_chain(text: str, company_name: str) -> dict:
    """
    Extract the full data supply chain from an ENTIRE privacy policy.

    Accepts the complete policy text (not truncated snippets). Internally:
      1. windows the policy into overlapping ~1100-word chunks,
      2. drops chunks with no third-party-sharing language (token economy),
      3. runs Nemotron-120B structured extraction per chunk,
      4. merges + de-duplicates entities across chunks.

    Returns {"entities": [...], "_meta": {...}} — _meta is diagnostic and is
    ignored by the downstream pipeline's .get("entities", []).
    """
    _trace("=" * 60)
    _trace(f"EXTRACT SUPPLY CHAIN :: {company_name}")
    _trace("=" * 60)
    if not text or not text.strip():
        _trace("ABORT: empty text passed to extractor")
        return {"entities": []}

    chunks = _chunk_policy(text)
    if not chunks:
        _trace("ABORT: 0 chunks after splitting (no sentences found)")
        return {"entities": []}

    raw: List[dict] = []
    failures = []
    rejected = 0
    for i, ch in enumerate(chunks, 1):
        print(f"      - supply-chain chunk {i}/{len(chunks)} "
              f"({len(ch.split())} words)")
        result = _extract_one_chunk(ch, company_name)
        if result is None:
            failures.append(i)
        else:
            grounded = _ground(result, ch, text)
            rejected += len(result) - len(grounded)
            raw.extend(grounded)

    entities = _merge_entities(raw)
    _trace(f"raw entities={len(raw)}  ->  merged={len(entities)}")
    for e in entities:
        _trace(f"  * {e['third_party_name']!r} [{e['relationship_type']}] "
               f"cats={e.get('data_categories_shared')}")
    _trace("=" * 60)
    return {
        "entities": entities,
        "_meta": {
            "chunks_sent": len(chunks),
            "chunks_failed": failures,
            "rejected_unanchored": rejected,
            "raw_entities": len(raw),
            "merged_entities": len(entities),
        },
    }
