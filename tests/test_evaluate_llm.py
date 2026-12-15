import copy
import unittest

from bluesky_discourse.evaluate_llm import align_labels, metrics, validate_predictions


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.gold = [{"annotation_id": "gold_1", "final_label": "Critique",
                      "annotation_text": "Post", "context_text": "Source"}]
        self.rows = [{**self.gold[0], "predicted_label": "Critique",
                      "llm_response": '{"Answer":"Critique","Reasoning":"Brief justification"}'}]

    def test_valid_alignment(self):
        self.assertEqual(validate_predictions(self.gold, self.rows), ["Critique"])

    def test_missing_duplicate_and_unknown_ids_rejected(self):
        for rows in ([], self.rows * 2, [{**self.rows[0], "annotation_id": "other"}]):
            with self.assertRaises(ValueError):
                validate_predictions(self.gold, rows)

    def test_gold_and_text_changes_rejected(self):
        for field in ("final_label", "annotation_text", "context_text"):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = "changed"
            with self.assertRaises(ValueError):
                validate_predictions(self.gold, rows)

    def test_response_mismatch_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["predicted_label"] = "Other"
        with self.assertRaises(ValueError):
            validate_predictions(self.gold, rows)

    def test_metrics_include_all_seven_categories(self):
        result = metrics(["Critique", "Other"], ["Critique", "Critique"])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3) / 7)
        self.assertAlmostEqual(result["weighted_f1"], 1 / 3)
        self.assertEqual(result["per_category"]["Other"]["f1"], 0)
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), 2)

    def test_unknown_categories_rejected(self):
        with self.assertRaises(ValueError):
            metrics(["Critique"], ["INVALID"])

    def test_alignment_preserves_predictions_originals_and_prior_labels(self):
        target = [{**self.gold[0], "final_label": "Contextualization"}]
        original = copy.deepcopy(self.rows)
        aligned, changes = align_labels(target, self.gold, self.rows)
        self.assertEqual(self.rows, original)
        self.assertEqual(aligned[0]["final_label"], "Contextualization")
        self.assertEqual(aligned[0]["previous_final_label"], "Critique")
        self.assertEqual(aligned[0]["predicted_label"], "Critique")
        self.assertEqual(aligned[0]["llm_response"], original[0]["llm_response"])
        self.assertEqual(len(changes), 1)

    def test_alignment_rejects_bad_original_gold(self):
        wrong_gold = [{**self.gold[0], "final_label": "Other"}]
        with self.assertRaises(ValueError):
            align_labels(self.gold, wrong_gold, self.rows)

    def test_alignment_rejects_changed_text_or_ids(self):
        for field in ("annotation_text", "context_text", "annotation_id"):
            target = [{**self.gold[0], field: "changed"}]
            with self.assertRaises(ValueError):
                align_labels(target, self.gold, self.rows)

    def test_alignment_rejects_already_aligned_input(self):
        rows = [{**self.rows[0], "previous_final_label": "Other"}]
        with self.assertRaises(ValueError):
            align_labels(self.gold, self.gold, rows)


if __name__ == "__main__":
    unittest.main()


