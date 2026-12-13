# Research data dictionary

All committed outputs refer to [prepared_reports_final](../prepared_reports_final). The [manifest](../nlp_outputs_final/research/manifest.json) records the schema version, topics, row counts and SHA-256 hashes of the research CSVs. Each file is UTF-8 with BOM and standard CSV quoting. Spreadsheet-sensitive text starting with `=`, `+`, `-` or `@` after whitespace gets a leading apostrophe. Recover exact text from the source by offset.

## Choosing a table

| Output | Grain and key | Use |
| --- | --- | --- |
| [cases](../nlp_outputs_final/research/cases.csv) | One authored scope comparison per case_id | Read the question, then quote_1 and optional quote_2. Some pairs are far apart in the same document. |
| [companies](../nlp_outputs_final/research/companies.csv) | One source per company | Read document_scope, quality_flags, extraction_status and first_case before filtering on topic cues. |
| [company_aggregated](../nlp_outputs_final/company_aggregated.csv) | Company plus optional legacy metrics | Joins the research table to old chunk statistics. See the migration notes below. |
| [evidence](../nlp_outputs_final/research/evidence.csv) | One company, section, topic and exact quote per evidence_id | Inspect stance, triggering match, nearby terms and first occurrence. One clause can support several searches. |
| [topic_matrix](../nlp_outputs_final/research/topic_matrix.csv) | Company × topic, including zero matches | Follow sample_id to evidence_id. Counts reconcile with the evidence table. |
| [control_context](../nlp_outputs_final/research/control_context.csv) | One control match per control_id | Join to evidence_id. The next clause can qualify the first or switch subjects. Check both before combining. |
| [durations](../nlp_outputs_final/research/durations.csv) | One numeric expression per evidence_id and offset | Preserve original units, limits, extra periods and lifecycle verbs. Offset here is relative to quote. |
| [recipient_check](../nlp_outputs_final/research/recipient_check.csv) | One saved extractor row | Review original model fields, name_mentions, match_status, sale_contexts and review_reason. |
| changes.csv | One added or removed company, topic, stance and quote | Generated with --previous. Ignores movement and duplicate counts. No causal interpretation. |

## Trace a result

```python
import csv, hashlib, json
from pathlib import Path

base = Path("nlp_outputs_final/research")
with (base / "cases.csv").open(encoding="utf-8-sig", newline="") as f:
    case = next(r for r in csv.DictReader(f) if r["case_id"] == "anthropic-01")
doc = json.loads((Path("prepared_reports_final") / case["source_file"]).read_text(encoding="utf-8"))
text = doc["analysis"]["full_text"]
assert hashlib.sha256(text.encode()).hexdigest() == case["text_sha256"]
for n in (1, 2):
    quote = text[int(case[f"start_{n}"]):int(case[f"end_{n}"])]
    assert quote == case[f"quote_{n}"]
    print(quote)
```

Offsets count Python Unicode code points, zero-based and end-exclusive, in the saved full_text field. They do not address raw HTML. Section labels come from ordered exact body matches. Unknown headings stay blank. Public URLs omit credentials, query parameters and fragments. Old fallback and archive URLs were not recorded, so the primary URL alone cannot establish which page supplied the text.

## Screening and limits

The [patterns](../privacy_analyzer/practices.py) split on punctuation and selected conjunctions, keep short clauses, and scan the full snapshot. English has the broadest coverage. A small number of Chinese patterns help surface candidates. Data, parties, purposes and controls in a row are co-occurring terms. The engine does not establish who sent what to whom. Long flattened tables over 800 characters and questions receive a review label. Rules may miss cross-sentence references and assign the wrong scope to negation. Durations use local verbs and exclude common lookback, age and response windows. Read the source before treating a number as a maximum. The same deadline can recur in two different sections.

The topic status is a navigation aid. With both a denial and statement or conditional cue, it reads `compare_scope`. Otherwise the order is denial, statement, conditional, control, limitation. `review_only` covers questions, references, long passages or knowledge-qualified claims. `no_match` only means the patterns found nothing. Use the counts to see secondary labels. Do not rank companies by the number of matches.

Recipient checks search for a case-insensitive literal name with flexible whitespace. The displayed passage prefers one with a sharing or collection verb, then the shortest. A missing name can reflect paraphrase, translation or a changed document. A verb can denote an incoming source. Sale-context counts cover all name-matched segments up to 800 characters containing transaction words, including denials and business sales. The displayed quote can differ from the sale context. A new extractor quote is preferred when its offsets and recipient match. New extractions preserve separate roles and passages and record rejected quotes in the JSON. Historical rows have no such anchors, so direct count comparisons across extractor versions are unreliable.

## Extending the corpus

[notes.json](notes.json) is a versioned set of AI-authored readings of this snapshot. A note is used only if the filename stem, company and SHA-256 of full_text agree. Each case contains one or two character ranges. Append new cases to preserve existing sequence IDs. On text changes the tool suppresses stale readings and flags the document. Inspect the new text before replacing the ranges and hash. The automatic CSVs work without notes.

To reproduce an earlier run use the corresponding Git revision, input snapshots, notes and code together. The canonical output command is run from the repository root.

```bash
python nlp_pipeline_final.py --reuse-chunks nlp_outputs_final/chunks_analyzed.csv --output-dir nlp_outputs_final
git diff --exit-code -- nlp_outputs_final
```

## CSV migration

Read fields by header. The old `monetization_intent` has been replaced by `has_model_buyer_or_trainer`. The indicator reflects model roles only. Entity counts describe exported rows, including generic groups. The legacy `shares_*` columns check category keywords in extractor output and remain blank if no categories exist. Missing opacity, name ratios, intent percentages and cross-border percentages remain blank when their denominators are zero. `n_cross_border_known` and `n_cross_border_unknown` refer to the model field. `intent_classified` includes only recognized labels. Zero coverage differs from zero prevalence. The archived chunks remain unchanged so the earlier calculation can be audited.
