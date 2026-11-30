import unittest

from ingestion.classifier import Classifier
from literature_fixtures import record


class ClassifierTests(unittest.TestCase):
    def test_core_subspace_paper_has_both_labels_and_evidence(self):
        result = Classifier().classify(record())
        self.assertIn("QSV_CORE", result["relevance_labels"])
        self.assertIn("QEC_CORE", result["relevance_labels"])
        self.assertIn("quantum subspace verification", [m["keyword"] for m in result["matched_keywords"]])
        self.assertTrue(result["rule_version"])
        self.assertTrue(result["reason"])

    def test_state_verification_is_not_subspace_verification(self):
        result = Classifier().classify(record(title="Quantum state verification", abstract="Uses classical shadows"))
        self.assertIn("STATE_VERIFICATION", result["relevance_labels"])
        self.assertIn("QUANTUM_TOMOGRAPHY", result["relevance_labels"])
        self.assertNotIn("QSV_CORE", result["relevance_labels"])

    def test_custom_weights_and_irrelevant_text(self):
        paper = record(title="quantum state verification", abstract="")
        baseline = Classifier().classify(paper)
        adjusted = Classifier({"keyword_weights": {"quantum state verification": 8}}).classify(paper)
        self.assertGreater(adjusted["relevance_score"], baseline["relevance_score"])
        self.assertNotEqual(adjusted["config_hash"], baseline["config_hash"])
        unrelated = Classifier().classify(record(title="A classical sorting algorithm", abstract=""))
        self.assertEqual(unrelated["relevance_labels"], ["LOW_RELEVANCE"])
