from math import log1p, nextafter
from types import SimpleNamespace
import unittest

from scripts.analyze_mldr_diagnostics import (
    LEXICAL_GROUPS,
    analyze_ranking,
    lexical_coverage,
    lexical_group,
    summarize_competition,
)


class MldrDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.owners = {"gold": "source", "sibling": "source", "other": "different"}

    def test_document_hit_uses_chunk_owner_and_top_k(self):
        row = analyze_ranking(["sibling", "other", "gold"], "gold", self.owners)
        self.assertTrue(row.document_hit_at_1)
        self.assertTrue(row.document_hit_at_10)
        self.assertEqual(row.labeled_rank, 3)
        self.assertEqual(row.best_same_document_competitor_id, "sibling")
        self.assertEqual(row.rank_margin, -2)
        self.assertEqual(row.same_document_non_labeled_count, 1)
        outside = analyze_ranking(["other"] * 10 + ["gold"], "gold", self.owners)
        self.assertFalse(outside.document_hit_at_10)
        self.assertIsNone(outside.labeled_rank)

    def test_competition_denominators_and_censored_rank_margin(self):
        rankings = [["sibling", "other", "gold"], ["gold", "sibling"], ["sibling"], ["other"]]
        rows = [analyze_ranking(ranking, "gold", self.owners) for ranking in rankings]
        result = summarize_competition(rows)
        self.assertEqual(result["mean_same_document_non_labeled_at_10"], 0.75)
        self.assertEqual(result["fraction_top_1_same_document_non_labeled"], 0.5)
        self.assertEqual(result["fraction_labeled_in_top_10_with_same_document_above"], 0.25)
        self.assertEqual(result["fraction_same_document_above_given_labeled_hit_at_10"], 0.5)
        self.assertEqual(result["fraction_document_hit_but_labeled_miss_at_10"], 0.25)
        self.assertEqual(result["rank_margin_observed_queries"], 2)
        self.assertEqual(result["mean_competitor_rank_minus_labeled_rank"], -0.5)
        self.assertIsNone(rows[2].rank_margin)
        self.assertIsNone(summarize_competition(rows[2:])["fraction_same_document_above_given_labeled_hit_at_10"])

    def test_idf_coverage_uses_unique_non_stopword_terms_and_candidate_df(self):
        queries = [
            SimpleNamespace(query_id="q", text="What water enzyme ENZYME?"),
            SimpleNamespace(query_id="stop", text="What is this?"),
        ]
        chunks = {"a": "Enzyme", "b": "Water water", "c": "Water"}
        scores = lexical_coverage(queries, {"q": "a", "stop": "a"}, chunks)
        enzyme_idf = log1p(2.5 / 1.5)
        water_idf = log1p(1.5 / 2.5)
        self.assertAlmostEqual(scores["q"], enzyme_idf / (enzyme_idf + water_idf))
        self.assertEqual(scores["stop"], 0.0)

    def test_lexical_bins_are_right_inclusive_and_disjoint(self):
        self.assertEqual(lexical_group(0.0), LEXICAL_GROUPS[0])
        self.assertEqual(lexical_group(1.0), LEXICAL_GROUPS[3])
        for position, boundary in enumerate((0.25, 0.50, 0.75)):
            self.assertEqual(lexical_group(boundary), LEXICAL_GROUPS[position])
            self.assertEqual(lexical_group(nextafter(boundary, 1.0)), LEXICAL_GROUPS[position + 1])
