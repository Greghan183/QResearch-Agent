import unittest

from ingestion.corpus_quality import associate_equations, classify_page, formula_sequence_agreement, usable_box


def candidate(token, parser, box=(10, 20, 90, 40), page=1, version="2410.12551v1", latex="x"):
    return {"candidate_id": token, "version_id": version, "bbox": box, "page_number": page, "latex": latex,
            "source": {"parser_name": parser, "pdf_sha256": "sha"}}


class QualityTests(unittest.TestCase):
    def test_clean_page_is_accepted(self):
        self.assertEqual(classify_page("A normal page.", (), False, "standard"), ("accepted", []))

    def test_blank_and_extraction_error_rejected(self):
        self.assertEqual(classify_page(" ", (), False, "exploratory")[0], "rejected")
        self.assertEqual(classify_page("A page", ["extraction_error"], False, "exploratory")[0], "rejected")

    def test_private_use_and_replacement_are_quarantined(self):
        for text in ("one\ue000", "\ufffdtext", "a\ud800"):
            self.assertEqual(classify_page(text, (), False, "standard")[0], "needs_review")
            self.assertEqual(classify_page(text, (), False, "exploratory")[0], "accepted_with_warning")

    def test_layout_warning_is_stricter_in_scientific_mode(self):
        flags = ["uncertain_column_order"]
        self.assertEqual(classify_page("text", flags, False, "standard")[0], "accepted_with_warning")
        self.assertEqual(classify_page("text", flags, False, "strict_scientific")[0], "needs_review")

    def test_missing_locations_are_strictly_quarantined(self):
        self.assertEqual(classify_page("text", (), True, "strict_scientific"),
                         ("needs_review", ["missing_block_coordinates"]))

    def test_formula_density_alone_does_not_remove_text(self):
        self.assertEqual(classify_page("text", ["formula_dense"], False, "strict_scientific")[0],
                         "accepted_with_warning")

    def test_invalid_page_geometry_is_not_treated_as_located(self):
        for box in (None, [0, 1, 1, 1], [0, 0, 1, float("inf")], [-1, 0, 2, 2], [0, 0, 3, 2]):
            self.assertFalse(usable_box(box, 2, 2))
        self.assertTrue(usable_box([0, 0.5, 2, 2], 2, 2))

    def test_equations_pair_only_mutually_and_within_same_page(self):
        rows = [candidate("a", "mineru"),
                candidate("b", "docling", (11, 20, 90, 40)),
                candidate("c", "docling", page=2),
                candidate("d", "docling", version="2410.12551v2")]
        pairs = associate_equations(rows)
        self.assertEqual(set(pairs), {"a", "b"})
        self.assertEqual(pairs["a"][0], "b")
        self.assertGreater(pairs["a"][1], 0.9)

    def test_equations_never_cross_pdf_hashes(self):
        rows = [candidate("a", "mineru"), candidate("b", "docling")]
        rows[-1]["source"]["pdf_sha256"] = "different"
        self.assertEqual(associate_equations(rows), {})

    def test_ambiguous_near_tie_is_left_unpaired(self):
        rows = [candidate("a", "mineru"), candidate("b", "docling"), candidate("c", "docling")]
        self.assertEqual(associate_equations(rows), {})

    def test_overlapping_equations_can_disagree_in_sign(self):
        left = candidate("a", "mineru", latex=r"x^{-1}")
        right = candidate("b", "docling", latex=r"x^{1}")
        self.assertIn("a", associate_equations([left, right]))
        self.assertFalse(formula_sequence_agreement(left, right))
        right["latex"] = r"x ^ {-1}"
        self.assertTrue(formula_sequence_agreement(left, right))
        right["latex"] = None
        self.assertIsNone(formula_sequence_agreement(left, right))
