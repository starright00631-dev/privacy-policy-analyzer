"""Build reproducible, quote-backed research tables from saved policy snapshots."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .practices import RULES, TERMS, digest, segments, stance, terms, windows

VERSION = "2.0.0"
REVIEW = {"review", "reference", "knowledge_qualified"}
FLOW = re.compile(r"\b(?:share[ds]?|sharing|disclos(?:e[ds]?|ing)|transfer(?:s|red|ring)?|provid(?:e[ds]?|ing)|receive[ds]?|obtain(?:ed|s)?|collect(?:ed|s)?)\b", re.I)
HEADERS = {
    "cases": "company category case_id topic scope question_zh reading_zh quote_1 start_1 end_1 quote_2 start_2 end_2 document_scope source_file text_sha256",
    "evidence": "company category evidence_id topic stance match quote start end section occurrences " + " ".join(TERMS) + " source_file",
    "durations": "company evidence_id action expression value unit modifier subtype verb offset quote",
    "recipient_check": "company recipient model_role model_data model_purpose model_cross_border review_reason sale_contexts match_status name_mentions start end quote",
    "topic_matrix": "company category topic status unique_quotes statements conditional denials controls limitations other sample_id",
    "control_context": "company control_id topic subject_hints qualification_hints quote next_clause next_start next_end source_file",
    "changes": "company change topic stance quote source_hash",
}


def csv_cell(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def write_table(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({key: csv_cell(v) for key, v in row.items()})


def public_url(url):
    # Collection URLs can include per-session parameters. Keep the exact file as provenance.
    parts = urlsplit(url or "")
    return urlunsplit((parts.scheme, parts.netloc.split("@")[-1], parts.path, "", ""))


def ranges(analysis):
    text = analysis["full_text"]
    pos = 0
    for section in analysis.get("sections", []):
        body = section.get("text")
        if body:
            i = text.find(body, pos)
            if i >= 0:
                pos = i + len(body)
                yield i, pos, section.get("heading", "")


def screen(company, category, path, analysis, spans):
    text = analysis["full_text"]
    sections = list(ranges(analysis))
    unique = {}
    for start, end in spans:
        quote = text[start:end]
        section = next((s for i, j, s in sections if i <= start and end <= j), "")
        for topic, pattern in RULES.items():
            # Flattened tables can prepend "Selling personal data" to a denial.
            match = pattern.search(quote)
            if topic == "sale" and match:
                direct = re.search(r"\b(?:not|never|don['’]t|doesn['’]t)\b.{0,40}?\b(?:sell|sold)\b", quote, re.I)
                if direct:
                    match = pattern.search(quote, direct.start()) or match
            if not match:
                continue
            key = (topic, section, quote)
            if key in unique:
                unique[key]["occurrences"] += 1
                continue
            eid = digest(json.dumps([company, *key], ensure_ascii=False))[:20]
            unique[key] = dict(company=company, category=category, source_file=path.name,
                               evidence_id=eid, topic=topic, stance=stance(topic, quote, match),
                               quote=quote, match=match[0], start=start, end=end, section=section,
                               occurrences=1, **terms(quote))
    return list(unique.values())


def summarize(company, category, topic, rows):
    counts = Counter(r["stance"] for r in rows)
    denials = counts["denial"] + counts["qualified_denial"]
    seen = set(counts) - REVIEW
    if not rows:
        status = "no_match"
    elif not seen:
        status = "review_only"
    elif denials and seen & {"statement", "conditional"}:
        status = "compare_scope"
    elif denials:
        status = "denial_cue"
    elif "statement" in seen:
        status = "statement_cue"
    elif "conditional" in seen:
        status = "conditional_cue"
    elif "control" in seen:
        status = "control_cue"
    else:
        status = "limitation_cue"
    sample = next((r for r in rows if r["stance"] in seen), rows[0] if rows else {})
    return dict(company=company, category=category, topic=topic, status=status,
                unique_quotes=len(rows), statements=counts["statement"],
                conditional=counts["conditional"], denials=denials, controls=counts["control"],
                limitations=counts["limitation"], other=sum(counts[k] for k in REVIEW),
                sample_id=sample.get("evidence_id", ""))


def check_recipient(company, entity, spans, text):
    """A matching name does not validate a model's role, purpose or data claim."""
    name = entity["third_party_name"].strip()
    if not name:
        raise ValueError(f"{company}: empty recipient")
    pattern = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, name.split())) + r"(?!\w)", re.I)
    mentions = list(pattern.finditer(text))
    candidates = []
    for m in mentions:
        for i, j in spans:
            if i <= m.start() and m.end() <= j:
                quote = text[i:j]
                # Prefer compact local context, never infer sender or recipient from this.
                candidates.append((not bool(FLOW.search(quote)), len(quote), i, j))
                break
    row = dict(company=company, recipient=name, model_role=entity.get("relationship_type"),
               model_data=" | ".join(entity.get("data_categories_shared") or []),
               model_purpose=entity.get("stated_purpose"),
               model_cross_border=entity.get("cross_border_transfer"), name_mentions=len(mentions),
               match_status="cross_boundary" if mentions else "no_literal_match")
    # Check *all* local mentions, not just the shortest one shown to reviewers.
    sale_contexts = {(i, j) for _, length, i, j in candidates
                     if length <= 800 and re.search(r"\b(?:sales?|sells?|sold|selling|resell|buyers?|monetary consideration)\b", text[i:j], re.I)}
    row["sale_contexts"] = len(sale_contexts)
    i, j = entity.get("source_start"), entity.get("source_end")
    if (isinstance(i, int) and isinstance(j, int) and 0 <= i < j <= len(text)
            and text[i:j] == entity.get("source_quote") and pattern.search(text[i:j])):
        row.update(match_status="quoted_name", start=i, end=j, quote=text[i:j])
    elif candidates:
        no_verb, length, i, j = min(candidates)
        status = "long_context" if length > 800 else "name_only" if no_verb else "name_and_verb"
        row.update(match_status=status, start=i, end=j, quote=text[i:j])
    if not candidates:
        reason = "locate_original_name"
    elif row["model_role"] == "buyer":
        if re.search(r"law enforcement|government authorities|regulators|civil litigants|public records", name, re.I):
            reason = "check_public_or_legal_role"
        elif any(re.search(r"\b(?:provide us with|we (?:collect|receive|obtain).{0,65}from)\b", text[i:j], re.I)
                 for _, length, i, j in candidates if length <= 800):
            reason = "check_flow_direction"
        elif sale_contexts:
            reason = "check_sale_definition_and_polarity"
        else:
            reason = "buyer_without_local_sale_cue"
    else:
        reason = "check_model_role"
    row["review_reason"] = reason
    return row


def case_rows(company, category, path, text, note):
    for idx, case in enumerate(note.get("cases", []), 1):
        case = case.copy()
        spans = case.pop("spans")
        if not 1 <= len(spans) <= 2:
            raise ValueError(f"{company}: expected one or two anchors")
        row = dict(company=company, category=category, source_file=path.name,
                   document_scope=note["scope"], text_sha256=note["text_sha256"],
                   case_id=f"{path.stem}-{idx:02d}", **case)
        for n, (i, j) in enumerate(spans, 1):
            if not 0 <= i < j <= len(text):
                raise ValueError(f"{company}: invalid annotation offset")
            row.update({f"quote_{n}": text[i:j], f"start_{n}": i, f"end_{n}": j})
        yield row


def reports(folder):
    paths = [p for p in sorted(folder.glob("*.json")) if p.name != "collection_log.json"]
    if not paths:
        raise ValueError(f"No reports in {folder}")
    seen = set()
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict) or not isinstance(report.get("analysis"), dict):
            raise ValueError(f"{path}: expected an analysis object")
        text = report["analysis"].get("full_text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}: missing analysis.full_text")
        company = report.get("company") or path.stem
        if company.casefold() in seen:
            raise ValueError(f"Duplicate company: {company}")
        seen.add(company.casefold())
        yield path, company, report.get("category") or "Unknown", report


def control_context(evidence, spans, text):
    """Expose adjacent text for review without assigning it to the same purpose."""
    following = {a: (c, d) for (a, _), (c, d) in zip(spans, spans[1:])}
    for row in evidence:
        if row["topic"] not in {"opt_out", "gpc", "dnt", "control_limits"}:
            continue
        i, j = following.get(row["start"], (None, None))
        subjects = [key for key in ("model_training", "model_improvement", "targeted_ads",
                                   "sale", "sharing", "deletion") if RULES[key].search(row["quote"])]
        yield dict(company=row["company"], control_id=row["evidence_id"], topic=row["topic"],
                   subject_hints=" | ".join(subjects), qualification_hints=row["qualifiers"],
                   quote=row["quote"], next_clause=text[i:j] if i is not None else "",
                   next_start=i, next_end=j, source_file=row["source_file"])


def analyze_folder(folder, notes):
    tables = {k: [] for k in HEADERS if k != "changes"}
    companies = []
    for path, company, category, report in reports(folder):
        analysis = report["analysis"]
        text = analysis["full_text"]
        sha = digest(text)
        note = notes.get(path.stem, {})
        flags = []
        if note and (sha != note["text_sha256"] or company != note["company"]):
            flags.append("stale_annotation")
            note = {}
        if not note:
            flags.append("scope_unchecked")
        zh = len(re.findall(r"[\u4e00-\u9fff]", text)) > len(text) * 0.15
        if zh:
            flags.append("limited_language_rules")
        elif len(text.split()) < 1000:
            flags.append("short_text")
        source = report.get("data_source", "unknown")
        if source != "live" and not report.get("retrieval_url"):
            flags.append("retrieval_url_unknown")
        spans = list(segments(text))
        if any(j-i > 800 for i, j in spans):
            flags.append("long_segments")
        evidence = screen(company, category, path, analysis, spans)
        tables["evidence"].extend(evidence)
        tables["control_context"].extend(control_context(evidence, spans, text))
        by_topic = defaultdict(list)
        durations = []
        for row in evidence:
            by_topic[row["topic"]].append(row)
            if row["topic"] in ("retention", "deletion") and row["stance"] != "review":
                for w in windows(row["quote"]):
                    if (w["action"] == "delete") == (row["topic"] == "deletion"):
                        durations.append(dict(company=company, evidence_id=row["evidence_id"],
                                              quote=row["quote"], **w))
        tables["durations"].extend(durations)
        matrix = [summarize(company, category, key, by_topic[key]) for key in RULES]
        tables["topic_matrix"].extend(matrix)
        cases = list(case_rows(company, category, path, text, note))
        tables["cases"].extend(cases)
        chain = analysis.get("semantic_supply_chain") or {}
        recipients = [check_recipient(company, e, spans, text) for e in chain.get("entities") or []]
        tables["recipient_check"].extend(recipients)
        statuses = Counter(r["match_status"] for r in recipients)
        companies.append(dict(
            company=company, category=category, document_scope=note.get("scope", "unchecked"),
            first_case=cases[0]["case_id"] if cases else "",
            finding_zh=cases[0]["reading_zh"] if cases else "",
            quality_flags=" | ".join(flags), segments=len(spans), evidence_rows=len(evidence),
            case_count=len(cases), duration_candidates=len(durations),
            topics_matched=sum(bool(r["unique_quotes"]) for r in matrix),
            topics_to_compare=" | ".join(r["topic"] for r in matrix if r["status"] == "compare_scope"),
            recipient_rows=len(recipients), recipient_no_literal_match=statuses["no_literal_match"],
            recipient_name_and_verb=statuses["name_and_verb"],
            buyer_rows_with_sale_cue=sum(r["model_role"] == "buyer" and r["sale_contexts"] > 0
                                         for r in recipients),
            extraction_status=("partial" if (chain.get("_meta", {}).get("chunks_failed")
                                              or chain.get("_meta", {}).get("rejected_unanchored"))
                               else "skipped" if chain.get("skipped") else "rows_present"
                               if recipients else "no_rows_or_unknown"),
            **{r["topic"] + "_cue": r["status"] for r in matrix},
            source_file=path.name, source_type=source, scraped_at=report.get("scraped_at"),
            source_url=public_url(report.get("source_url")),
            retrieval_url=public_url(report.get("retrieval_url") or
                                     (report.get("source_url") if source == "live" else "")),
            text_sha256=sha))
    tables["companies"] = companies
    return tables


def changes(old, new):
    """Compare exact candidate text, ignoring movement or repeated occurrences."""
    def indexed(tables):
        hashes = {c["company"]: c["text_sha256"] for c in tables["companies"]}
        return {(r["company"], r["topic"], r["stance"], r["quote"]): hashes[r["company"]]
                for r in tables["evidence"]}
    before, after = indexed(old), indexed(new)
    for key in sorted(before.keys() ^ after.keys()):
        company, topic, label, quote = key
        yield dict(company=company, topic=topic, stance=label, quote=quote,
                   change="removed" if key in before else "added",
                   source_hash=before.get(key) or after[key])


def build(folder, output, *, notes_path=None, previous=None):
    folder, output = Path(folder), Path(output)
    notes = json.loads(Path(notes_path).read_text(encoding="utf-8")) if notes_path else {}
    tables = analyze_folder(folder, notes)
    if previous:
        prior = analyze_folder(Path(previous), {})
        if {c["company"] for c in prior["companies"]} != {c["company"] for c in tables["companies"]}:
            raise ValueError("Compare the same companies to avoid confusing missing files with policy changes")
        tables["changes"] = list(changes(prior, tables))
    output.mkdir(parents=True, exist_ok=True)
    if not previous and (output / "changes.csv").exists():
        raise ValueError("Choose a fresh output directory or supply --previous for changes.csv")
    for name, rows in tables.items():
        fields = HEADERS[name].split() if name in HEADERS else list(rows[0])
        write_table(output / f"{name}.csv", rows, fields)
    manifest = dict(schema=VERSION, topics=list(RULES),
                    rows={k: len(v) for k, v in tables.items()},
                    annotation_sha256=digest(json.dumps(notes, sort_keys=True)),
                    output_sha256={k: sha256((output / f"{k}.csv").read_bytes()).hexdigest()
                                   for k in tables},
                    previous_text_sha256={r["company"]: r["text_sha256"]
                                          for r in prior["companies"]} if previous else {})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("prepared_reports_final"))
    p.add_argument("--out", type=Path, default=Path("nlp_outputs/research"))
    p.add_argument("--notes", type=Path, help="Snapshot-specific JSON annotations")
    p.add_argument("--previous", type=Path, help="Earlier JSON directory for clause differences")
    args = p.parse_args()
    notes = args.notes
    if notes is None and Path("research/notes.json").exists():
        notes = Path("research/notes.json")
    tables = build(args.reports, args.out, notes_path=notes, previous=args.previous)
    for name, rows in tables.items():
        print(f"{name:20} {len(rows):6}")


if __name__ == "__main__":
    main()
