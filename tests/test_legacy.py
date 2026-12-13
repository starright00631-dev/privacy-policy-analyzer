import importlib.util
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(importlib.util.find_spec("pandas"), "install the aggregate extra")
class AggregationTests(TestCase):
    def summary(self, labels, recipients=()):
        import pandas as pd
        from nlp_pipeline_final import aggregate

        rows = [dict(company="X", category="Example", grade_level=12, reading_ease=30,
                     consent_model="Unclear", section_heading="Example", section_count=1,
                     policy_date="Unknown", intent_label=label, vague_density=1,
                     dark_score=1, passive_ratio=0, avg_sent_depth=2) for label in labels]
        return aggregate(pd.DataFrame(rows), {"X": recipients}).iloc[0]

    def test_unavailable(self):
        import pandas as pd
        row = self.summary(["skipped", "Parse Error"])
        self.assertEqual(row.intent_status, "unavailable")
        for key in ("pct_advertising", "pct_ai_training", "pct_security", "pct_functionality",
                    "pct_third_party_sale", "supply_chain_opacity_score", "pct_cross_border",
                    "named_entity_ratio", "shares_sensitive"):
            self.assertTrue(pd.isna(row[key]), key)

    def test_partial(self):
        row = self.summary(["AI Model Training", "skipped", "Targeted Advertising", "Error"])
        self.assertEqual(row.intent_status, "partial")
        self.assertEqual(row.intent_coverage_pct, 50)
        self.assertEqual(row.pct_ai_training, 50)
        self.assertEqual(row.pct_advertising, 50)
        self.assertEqual(row.pct_security, 0)

    def test_cross_border_denominator(self):
        row = self.summary(["AI Model Training"], [
            {"third_party_name": "X", "cross_border_transfer": value} for value in [True, False, None]
        ])
        self.assertEqual(row.n_cross_border_known, 2)
        self.assertEqual(row.n_cross_border_unknown, 1)
        self.assertEqual(row.pct_cross_border, 50)


@skipUnless(importlib.util.find_spec("pydantic"), "install pydantic 2")
class ExtractionTests(TestCase):
    def test_partial_call_and_unmatched_quote(self):
        from privacy_analyzer import semantic_extractor as se
        from privacy_analyzer.research import check_recipient
        from privacy_analyzer.practices import segments

        quote = "We share your data with Example Ltd."
        text = "Welcome. " + quote + " We share data with partners."
        entity = dict(source_quote=quote, third_party_name="Example Ltd", relationship_type="unknown")
        fake = dict(entity, source_quote="We sell names to Example Ltd.")
        with patch.object(se, "_chunk_policy", return_value=[text, text, text]), \
             patch.object(se, "_extract_one_chunk", side_effect=[[entity, fake], None, [entity]]):
            result = se.extract_supply_chain(text, "X")
        self.assertEqual(result["_meta"]["chunks_failed"], [2])
        self.assertEqual(result["_meta"]["rejected_unanchored"], 1)
        self.assertEqual(len(result["entities"]), 1)
        row = check_recipient("X", result["entities"][0], list(segments(text)), text)
        self.assertEqual(row["match_status"], "quoted_name")
        self.assertEqual(text[row["start"]:row["end"]], quote)

    def test_conflicting_roles_survive(self):
        from privacy_analyzer.semantic_extractor import _merge_entities
        rows = [dict(third_party_name="A", relationship_type=r, source_quote="We share data with A.")
                for r in ["buyer", "processor", "buyer"]]
        self.assertEqual(len(_merge_entities(rows)), 2)
