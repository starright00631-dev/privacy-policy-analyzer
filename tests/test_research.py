import csv
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from privacy_analyzer.analyzer import analyze
from privacy_analyzer.practices import RULES, digest, segments, windows
from privacy_analyzer.reporter import print_report, save_json
from privacy_analyzer.research import build, check_recipient, csv_cell, screen, summarize

ROOT = Path(__file__).resolve().parents[1]


def candidates(text):
    return screen("Example", "Other", Path("sample.json"), {"full_text": text}, list(segments(text)))


class PracticeTests(TestCase):
    def test_mixed_scope_and_duplicates(self):
        text = ("We do not sell personal information. We do not sell personal information. "
                "We may sell personal information if you agree.")
        rows = [r for r in candidates(text) if r["topic"] == "sale"]
        self.assertEqual([r["stance"] for r in rows], ["denial", "conditional"])
        self.assertEqual(rows[0]["occurrences"], 2)
        self.assertEqual(summarize("X", "A", "sale", rows)["status"], "compare_scope")

    def test_qualifiers_and_rights(self):
        for text, expected in [
            ("We don’t “sell” Personal Data.", "denial"),
            ("You may opt out of the sale of personal information.", "control"),
            ("We do not sell your personal information except as allowed by law.", "qualified_denial"),
            ("Do Not Sell My Personal Information", "reference"),
            ("We do not have actual knowledge that we sell personal information.", "knowledge_qualified"),
            ("Sale of personal data: We do not sell personal data.", "denial"),
            ("Do we sell your personal data?", "review"),
        ]:
            with self.subTest(text=text):
                row = next(r for r in candidates(text) if r["topic"] == "sale")
                self.assertEqual(row["stance"], expected)

    def test_negation_boundary(self):
        hits = candidates("We never sell your personal data, but we share data with advertisers.")
        self.assertEqual([(r["topic"], r["stance"]) for r in hits],
                         [("sale", "denial"), ("sharing", "statement")])

    def test_hard_negatives(self):
        for topic, text in [
            ("model_training", "We train employees to answer questions about accounts."),
            ("sale", "If you sell furniture on Marketplace we collect personal information."),
            ("sale", "We may sell all or part of our business and transfer personal information."),
            ("dnt", "We do not track where a person is."),
            ("retention", "In the past 12 months we have collected personal data."),
            ("biometrics", "We use fingerprinting to recognize your browser."),
        ]:
            self.assertNotIn(topic, {r["topic"] for r in candidates(text)})

    def test_time_exclusions(self):
        for text in ["We respond to deletion requests within 30 days.",
                     "We retain information for users under 16 years of age.",
                     "We stored data in the preceding 12 months."]:
            self.assertEqual(list(windows(text)), [])

    def test_time_qualifiers(self):
        hits = list(windows("We retain records for approximately 3 months but no longer than 12 months."))
        self.assertEqual([r["modifier"] for r in hits], ["approximately", "no longer than"])
        hits = list(windows("After 18 months, data is aggregated and stored for up to 3 additional years."))
        self.assertEqual([(r["value"], r["subtype"]) for r in hits], [("3", "additional")])

    def test_unicode(self):
        text = "🗓 公告。我们可能会使用您的个人数据训练人工智能模型。"
        row = candidates(text)[0]
        self.assertEqual(row["quote"], text[row["start"]:row["end"]])
        self.assertEqual(row["stance"], "conditional")

    def test_roles_are_unverified(self):
        text = "We may provide information to law enforcement."
        row = check_recipient("X", {"third_party_name": "law enforcement", "relationship_type": "buyer"},
                              list(segments(text)), text)
        self.assertEqual(row["review_reason"], "check_public_or_legal_role")
        self.assertEqual(row["sale_contexts"], 0)

    def test_csv_escaping(self):
        self.assertEqual(csv_cell("  =1+2"), "'  =1+2")
        self.assertEqual(csv_cell(-2), -2)


class PipelineTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "source"
        self.folder.mkdir()
        self.out = self.root / "out"

    def save(self, text, filename="sample.json", folder=None):
        path = (folder or self.folder) / filename
        path.write_text(json.dumps({"company": "X", "analysis": {"full_text": text}}), encoding="utf-8")

    def test_new_document_not_annotated(self):
        self.save("We never sell personal data.")
        notes = self.root / "notes.json"
        notes.write_text(json.dumps({"sample": {"company": "X", "text_sha256": digest("old")}}))
        result = build(self.folder, self.out, notes_path=notes)
        self.assertIn("stale_annotation", result["companies"][0]["quality_flags"])
        self.assertFalse(result["cases"])
        self.assertEqual(len(result["topic_matrix"]), len(RULES))

    def test_missing_text(self):
        self.save(" ")
        with self.assertRaisesRegex(ValueError, "full_text"):
            build(self.folder, self.out)

    def test_duplicate_company(self):
        self.save("One.")
        self.save("Two.", "second.json")
        with self.assertRaisesRegex(ValueError, "Duplicate company"):
            build(self.folder, self.out)

    def test_diff_ignores_position(self):
        old = self.root / "old"
        old.mkdir()
        self.save("We sell personal information. We retain data for 30 days.", folder=old)
        self.save("We retain data for 30 days. We do not sell personal information.")
        result = build(self.folder, self.out, previous=old)
        self.assertEqual({(r["change"], r["stance"]) for r in result["changes"]},
                         {("added", "denial"), ("removed", "statement")})

    def test_diff_missing_report(self):
        old = self.root / "old"
        old.mkdir()
        self.save("We use encryption.", folder=old)
        (self.folder / "new.json").write_text('{"analysis":{"full_text":"We use encryption."}}')
        with self.assertRaisesRegex(ValueError, "same companies"):
            build(self.folder, self.out, previous=old)

    def test_one_url_report_roundtrip(self):
        url = "https://example.org/policy?session=secret"
        data = analyze("We collect location information from your device. We retain logs for 30 days.")
        with redirect_stdout(io.StringIO()):
            print_report(url, data)
            save_json(url, data, self.folder / "sample.json", source="fallback",
                      retrieval_url="https://example.org/notice")
        result = build(self.folder, self.out)
        self.assertEqual(result["companies"][0]["retrieval_url"], "https://example.org/notice")
        self.assertNotIn("secret", result["companies"][0]["source_url"])
        self.assertEqual(result["durations"][0]["value"], "30")


class CorpusTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        cls.tables = build(ROOT / "prepared_reports_final", cls.out, notes_path=ROOT / "research/notes.json")
        cls.text = {}
        for r in cls.tables["companies"]:
            doc = ROOT / "prepared_reports_final" / r["source_file"]
            cls.text[r["company"]] = json.loads(doc.read_text(encoding="utf-8"))["analysis"]["full_text"]

    def test_every_quote_and_key(self):
        self.assertEqual(len(self.text), 33)
        self.assertEqual(set(self.text), {c["company"] for c in self.tables["cases"]})
        ids = set()
        for r in self.tables["evidence"]:
            self.assertNotIn(r["evidence_id"], ids)
            ids.add(r["evidence_id"])
            self.assertIn(r["match"], r["quote"])
        for r in self.tables["evidence"] + self.tables["recipient_check"]:
            if "quote" in r:
                self.assertEqual(self.text[r["company"]][r["start"]:r["end"]], r["quote"])
        for r in self.tables["cases"]:
            for n in (1, 2):
                if f"quote_{n}" in r:
                    self.assertEqual(self.text[r["company"]][r[f"start_{n}"]:r[f"end_{n}"]], r[f"quote_{n}"])
        for r in self.tables["control_context"]:
            self.assertIn(r["control_id"], ids)
            if r["next_clause"]:
                self.assertEqual(self.text[r["company"]][r["next_start"]:r["next_end"]], r["next_clause"])
        for r in self.tables["durations"]:
            self.assertIn(r["evidence_id"], ids)
            self.assertTrue(r["quote"][r["offset"]:].startswith(r["expression"]))

    def test_matrix_reconciles(self):
        matrix = self.tables["topic_matrix"]
        self.assertEqual(len(matrix), len(RULES) * 33)
        self.assertEqual(sum(r["unique_quotes"] for r in matrix), len(self.tables["evidence"]))
        for row in matrix:
            self.assertEqual(row["unique_quotes"], sum(row[k] for k in
                             ["statements", "conditional", "denials", "controls", "limitations", "other"]))

    def test_corpus_regressions(self):
        labels = {(r["company"], r["topic"], r["start"]): r["stance"] for r in self.tables["evidence"]}
        for key, expected in [
            (("xAI", "model_training", 11765), "denial"),
            (("xAI", "model_training", 9503), "statement"),
            (("Anthropic", "model_training", 7897), "conditional"),
            (("Anthropic", "control_limits", 8028), "limitation"),
            (("OpenAI", "model_training", 8793), "control"),
            (("Perplexity", "gpc", 33359), "conditional"),
            (("Perplexity", "dnt", 33564), "denial"),
            (("Palantir", "sale", 2287), "qualified_denial"),
            (("LinkedIn", "model_training", 4415), "conditional"),
        ]:
            self.assertEqual(labels.get(key), expected, key)

    def test_committed_exports(self):
        for file in self.out.iterdir():
            expected = ROOT / "nlp_outputs_final/research" / file.name
            self.assertEqual(hashlib.sha256(file.read_bytes()).digest(),
                             hashlib.sha256(expected.read_bytes()).digest(), file.name)
            if file.suffix == ".csv":
                with file.open(encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        self.assertNotIn(None, row)
