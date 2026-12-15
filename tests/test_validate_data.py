import csv
import hashlib
import json
import tempfile
import unittest
import importlib.util
import types
from pathlib import Path
from unittest.mock import patch

from bluesky_discourse.validate_data import validate
from bluesky_discourse.prepare_data import assign_folds, connected_groups, model_text, prepare
from bluesky_discourse.baseline import evaluate
from bluesky_discourse.train_tfidf import build_pipeline, evaluate_text
from bluesky_discourse.validate_data import LABELS
from bluesky_discourse.train_transformer import EncodedPosts, class_weights, make_weighted_loss, split_rows
from bluesky_discourse.train_transformer import MODEL_ID, MODEL_REVISION, summarize_runs
from bluesky_discourse.build_gold_v3 import build_rows, read_table
from bluesky_discourse.prepare_data import prepare_v3
from bluesky_discourse.train_transformer import EpochChoice, SELECTION_PROTOCOL, validation_split, check_selection_report, select_epoch_count
from bluesky_discourse.train_transformer import check_training_seed, summarize_seed_runs, training_arguments, run_mode


class ValidationTests(unittest.TestCase):
    def fixture(self, folder, duplicate=False):
        rows = []
        for index in range(500):
            group = ("paired_thread_source" if index < 200 else
                     "paired_thread_reply" if index < 400 else "independent_reply")
            rows.append({
                "annotation_id": f"gold_{index:04d}", "sample_group": group,
                "item_type": "original_post" if index < 200 else "reply",
                "language_hint": "en", "annotation_text": "Example text",
                "context_text": "Context" if index >= 200 else "",
                "uri": f"post:{index}", "root_uri": f"root:{index}",
                "source_uri": f"root:{index}", "parent_uri": "",
                "final_label": "Explanation",
                "final_label_source": "human_majority" if index < 442 else
                    "human_adjudication_with_llm_support",
            })
        if duplicate:
            rows[-1]["uri"] = rows[-2]["uri"]
        csv_path = folder / "gold.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
        manifest_path = folder / "manifest.json"
        manifest_path.write_text(json.dumps({
            "rows": 500, "unique_annotation_ids": 500,
            "final_label_distribution": {"Explanation": 500},
            "majority_resolved_rows": 442, "human_adjudicated_rows": 58,
            "outputs": {"csv": {"sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}},
        }), encoding="utf-8")
        return csv_path, manifest_path

    def test_valid_release_with_originals_without_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.fixture(Path(tmp))
            report = validate(*paths)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["unique_post_uris"], 500)

    def test_changed_input_fails_release_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, manifest_path = self.fixture(Path(tmp))
            with csv_path.open("ab") as stream:
                stream.write(b"\n")
            report = validate(csv_path, manifest_path)
            self.assertFalse(report["valid"])
            self.assertTrue(any("SHA-256" in error for error in report["errors"]))

    def test_duplicate_post_in_different_threads_blocks_splitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = validate(*self.fixture(Path(tmp), duplicate=True))
            self.assertFalse(report["valid"])
            self.assertEqual(report["unique_post_uris"], 499)
            self.assertTrue(any("different root_uri" in error for error in report["errors"]))

    def test_preparation_deduplicates_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.fixture(Path(tmp), duplicate=True)
            original = paths[0].read_bytes()
            rows, report = prepare(*paths)
            self.assertEqual(len(rows), 499)
            self.assertEqual(report["exclusions"][0]["excluded_annotation_id"], "gold_0499")
            self.assertEqual(original, paths[0].read_bytes())

    def test_links_on_excluded_duplicates_connect_both_contexts(self):
        rows = [
            {"annotation_id": "a", "uri": "post:a", "source_uri": "root:a", "root_uri": "root:a", "parent_uri": ""},
            {"annotation_id": "b", "uri": "post:a", "source_uri": "root:b", "root_uri": "root:b", "parent_uri": ""},
            {"annotation_id": "c", "uri": "root:b", "source_uri": "", "root_uri": "root:b", "parent_uri": ""},
        ]
        groups = connected_groups(rows)
        self.assertEqual(len(set(groups.values())), 1)
        self.assertEqual(groups, connected_groups(list(reversed(rows))))

    def test_reply_text_preserves_content_and_excludes_label_metadata(self):
        row = {
            "item_type": "reply",
            "annotation_text": "  Not\ntrue!\t#science @someone https://example.org \U0001f600 ",
            "context_text": " A  published\nresult. ",
            "final_label": "SECRET_LABEL", "llm_rationale": "SECRET_RATIONALE",
        }
        result = model_text(row)
        self.assertEqual(result["text_only"],
                         "[REPLY] Not true! #science @someone https://example.org \U0001f600")
        self.assertEqual(result["text_with_context"],
                         result["text_only"] + " [CONTEXT] A published result.")
        self.assertNotIn("SECRET", " ".join(result.values()))

    def test_original_ignores_context_and_missing_reply_context_is_safe(self):
        original = model_text({"item_type": "original_post", "annotation_text": "New paper", "context_text": "Unused"})
        self.assertEqual(original, {"text_only": "[ORIGINAL] New paper", "text_with_context": "[ORIGINAL] New paper"})
        reply = model_text({"item_type": "reply", "annotation_text": "Thanks", "context_text": " \n "})
        self.assertEqual(reply["text_only"], reply["text_with_context"])
        self.assertNotIn("[CONTEXT]", reply["text_with_context"])

    def test_folds_cover_items_keep_groups_and_repeat_with_fixed_seed(self):
        rows = [{"annotation_id": f"id_{index:03d}", "uri": f"uri:{index}",
                 "group_id": f"group:{index // 2}", "final_label": "A" if index % 2 else "B"}
                for index in range(60)]
        first = [dict(row) for row in rows]
        second = [dict(row) for row in reversed(rows)]
        report = assign_folds(first)
        second_report = assign_folds(second)
        self.assertEqual({row["fold"] for row in first}, set(range(5)))
        for group in {row["group_id"] for row in first}:
            self.assertEqual(len({row["fold"] for row in first if row["group_id"] == group}), 1)
        self.assertEqual({row["annotation_id"]: row["fold"] for row in first},
                         {row["annotation_id"]: row["fold"] for row in second})
        self.assertEqual(report["assignment_sha256"], second_report["assignment_sha256"])

    def test_fold_assignment_rejects_repeated_post_uri(self):
        rows = [{"annotation_id": "a", "uri": "same", "group_id": "g", "final_label": "A"},
                {"annotation_id": "b", "uri": "same", "group_id": "h", "final_label": "A"}]
        with self.assertRaisesRegex(ValueError, "unique post URIs"):
            assign_folds(rows)


class BaselineTests(unittest.TestCase):
    def fixture(self):
        # The global majority is Critique, but fold 0's training majority is Explanation.
        return [{"annotation_id": f"id_{index:02d}", "uri": f"uri:{index}",
                 "group_id": f"group:{index}", "fold": 0 if index < 10 else index - 9,
                 "final_label": "Critique" if index < 10 else "Explanation"}
                for index in range(14)]

    def test_majority_uses_training_labels_and_predicts_each_item_once(self):
        predictions, report = evaluate(self.fixture())
        self.assertEqual(len(predictions), 14)
        self.assertEqual(len({row["annotation_id"] for row in predictions}), 14)
        self.assertEqual({row["predicted_label"] for row in predictions if row["fold"] == 0}, {"Explanation"})
        self.assertEqual(report["overall_out_of_fold"]["accuracy"], 0.0)
        self.assertEqual(sum(map(sum, report["confusion_matrix"])), 14)

    def test_baseline_rejects_connected_group_crossing_folds(self):
        rows = self.fixture()
        rows[-1]["group_id"] = rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "multiple folds"):
            evaluate(rows)

    def test_changing_text_or_metadata_cannot_change_baseline_predictions(self):
        rows = self.fixture()
        before = evaluate(rows)[0]
        for row in rows:
            row.update(annotation_text="Arbitrary changed text", llm_suggested_label="Other")
        self.assertEqual(before, evaluate(rows)[0])


class TextClassifierTests(unittest.TestCase):
    def fixture(self):
        return [{"annotation_id": f"id_{fold}_{index}", "uri": f"uri:{fold}:{index}",
                 "group_id": f"group:{fold}:{index}", "fold": fold, "final_label": label,
                 "text_only": f"[REPLY] example {label}",
                 "text_with_context": f"[REPLY] example {label} [CONTEXT] paper"}
                for fold in range(5) for index, label in enumerate(sorted(LABELS))]

    def test_test_only_words_do_not_enter_vocabulary_or_change_idf(self):
        model = build_pipeline()
        model.fit(["methodological flaws", "detailed explanation"], ["Critique", "Explanation"])
        vectorizer = model.named_steps["tfidf"]
        vocabulary = dict(vectorizer.vocabulary_)
        idf = vectorizer.idf_.copy()
        model.predict(["unseenwordonlytest"])
        self.assertNotIn("unseenwordonlytest", vectorizer.vocabulary_)
        self.assertEqual(vocabulary, vectorizer.vocabulary_)
        self.assertTrue((idf == vectorizer.idf_).all())

    def test_text_evaluation_covers_items_and_ignores_label_metadata(self):
        rows = self.fixture()
        first, report = evaluate_text(rows, "text_only")
        self.assertEqual(len(first), 35)
        self.assertEqual(len({row["annotation_id"] for row in first}), 35)
        self.assertEqual(set(report["predicted_label_counts"]), LABELS)
        for row in rows:
            row.update(llm_suggested_label="Other", ramin_label="Other")
        self.assertEqual(first, evaluate_text(rows, "text_only")[0])

    def test_label_column_is_rejected_as_model_input(self):
        with self.assertRaisesRegex(ValueError, "not label/metadata"):
            evaluate_text(self.fixture(), "final_label")

    def test_text_evaluation_rejects_group_overlap(self):
        rows = self.fixture()
        rows[-1]["group_id"] = rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "multiple folds"):
            evaluate_text(rows, "text_with_context")


class TransformerTests(unittest.TestCase):
    def fixture(self):
        return TextClassifierTests().fixture()

    def test_split_keeps_test_items_out_of_training(self):
        train, test = split_rows(self.fixture(), 0, "text_only")
        self.assertEqual((len(train), len(test)), (28, 7))
        self.assertFalse({row["group_id"] for row in train} & {row["group_id"] for row in test})
        before = class_weights(train)
        for row in test:
            row["final_label"] = "Explanation"
        self.assertEqual(before, class_weights(train))

    def test_weights_match_inverse_training_frequency(self):
        train, _ = split_rows(self.fixture(), 0, "text_only")
        train.append(dict(train[0], annotation_id="extra"))
        weights = class_weights(train)
        from bluesky_discourse.train_transformer import LABEL_ORDER
        index = LABEL_ORDER.index(train[0]["final_label"])
        self.assertAlmostEqual(weights[index], 29 / (7 * 5))

    def test_labels_cannot_be_selected_as_transformer_input(self):
        with self.assertRaisesRegex(ValueError, "Only text_only"):
            split_rows(self.fixture(), 0, "final_label")

    def test_transformer_split_rejects_group_overlap(self):
        rows = self.fixture()
        rows[-1]["group_id"] = rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "multiple folds"):
            split_rows(rows, 0, "text_only")

    def test_dataset_contains_only_tokens_and_numeric_labels(self):
        def tokenizer(texts, **kwargs):
            self.assertEqual(texts, ["[REPLY] example Acknowledgment"])
            self.assertEqual(kwargs, {"truncation": True, "max_length": 256, "padding": False})
            return {"input_ids": [[101, 102]], "attention_mask": [[1, 1]]}
        dataset = EncodedPosts(tokenizer, self.fixture()[:1], "text_only")
        self.assertEqual(set(dataset[0]), {"input_ids", "attention_mask", "labels"})
        self.assertIsInstance(dataset[0]["labels"], int)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch is not installed")
    def test_weighted_loss_supports_backward_without_pretrained_download(self):
        import torch
        from types import SimpleNamespace
        logits = torch.zeros((2, 7), requires_grad=True)
        loss = make_weighted_loss([1.0] * 7)(SimpleNamespace(logits=logits), torch.tensor([0, 1]))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional transformer packages are not installed")
    def test_tiny_offline_distilbert_forward_backward_and_optimizer_step(self):
        import torch
        from transformers import DistilBertConfig, DistilBertForSequenceClassification
        config = DistilBertConfig(vocab_size=32, max_position_embeddings=16,
                                 n_layers=1, n_heads=2, dim=16, hidden_dim=32,
                                 num_labels=7, dropout=0.0, attention_dropout=0.0)
        config._attn_implementation = "eager"
        model = DistilBertForSequenceClassification(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        output = model(input_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]),
                       attention_mask=torch.ones((2, 3), dtype=torch.long))
        loss = make_weighted_loss([1.0] * 7)(output, torch.tensor([0, 1]))
        loss.backward()
        self.assertEqual(tuple(output.logits.shape), (2, 7))
        self.assertTrue(torch.isfinite(loss))
        before = model.classifier.weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.classifier.weight))


class TransformerSummaryTests(unittest.TestCase):
    def fixture(self, folder):
        rows = TextClassifierTests().fixture()
        csv_path = folder / "training.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
        preparation = {"training_rows": len(rows),
                       "training_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                       "folds": {"assignment_sha256": "synthetic-assignments"}}
        preparation_path = folder / "preparation.json"
        preparation_path.write_text(json.dumps(preparation), encoding="utf-8")
        for fold in range(5):
            run_folder = folder / f"distilbert_fold{fold}_text_only"
            run_folder.mkdir()
            test = [row for row in rows if row["fold"] == fold]
            predictions = [{"annotation_id": row["annotation_id"], "group_id": row["group_id"],
                            "fold": fold, "variant": "text_only", "actual_label": row["final_label"],
                            "predicted_label": row["final_label"], "correct": True} for row in test]
            predictions_path = run_folder / "predictions.csv"
            with predictions_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(predictions[0]), delimiter=";")
                writer.writeheader()
                writer.writerows(predictions)
            report = {
                "training_csv_sha256": preparation["training_csv_sha256"],
                "preparation_report_sha256": hashlib.sha256(preparation_path.read_bytes()).hexdigest(),
                "fold_assignment_sha256": "synthetic-assignments", "fold": fold,
                "text_column": "text_only", "status": "completed", "train_rows": 28, "test_rows": 7,
                "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                "checks": {"no_group_overlap": True, "test_not_used_for_training_or_selection": True,
                           "each_test_item_predicted_once": True},
                "training_arguments": {"learning_rate": 2e-5, "output_dir": str(run_folder)},
                "tokenization": {"max_length": 256, "truncation": True, "padding": "dynamic per batch"},
                "attention_implementation": "eager", "loss": "synthetic weighted loss",
                "versions": {"test": "synthetic"}, "source_sha256": {"test": "synthetic"},
                "training_seconds": 1.0,
                "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
            }
            (run_folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return csv_path, preparation_path, folder, "text_only"

    def test_summary_combines_exactly_one_prediction_per_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            predictions, report = summarize_runs(*self.fixture(Path(tmp)))
            self.assertEqual(len(predictions), 35)
            self.assertEqual(report["overall_out_of_fold"]["accuracy"], 1.0)
            self.assertEqual(report["overall_out_of_fold"]["macro_f1"], 1.0)
            self.assertEqual(report["total_training_seconds"], 5.0)

    def test_summary_requires_all_five_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            (Path(tmp) / "distilbert_fold4_text_only/report.json").unlink()
            with self.assertRaises(OSError):
                summarize_runs(*args)

    def test_summary_rejects_modified_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            path = Path(tmp) / "distilbert_fold4_text_only/predictions.csv"
            with path.open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "saved hash"):
                summarize_runs(*args)

    def test_summary_rejects_mixed_training_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            path = Path(tmp) / "distilbert_fold4_text_only/report.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["training_arguments"]["learning_rate"] = 1e-3
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "settings, versions, or source hashes differ"):
                summarize_runs(*args)

    def test_summary_rejects_missing_and_repeated_test_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.fixture(Path(tmp))
            folder = Path(tmp) / "distilbert_fold4_text_only"
            path = folder / "predictions.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                predictions = list(csv.DictReader(stream, delimiter=";"))
            predictions[-1] = dict(predictions[0])
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(predictions[0]), delimiter=";")
                writer.writeheader()
                writer.writerows(predictions)
            report_path = folder / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["predictions_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing, repeated, or unexpected"):
                summarize_runs(*args)


class GoldV3Tests(unittest.TestCase):
    def fixture(self):
        original = [{"annotation_id": f"gold_{i:04d}", "annotation_text": "Unchanged text",
                     "doi": "10.1234/example", "final_label": "Contextualization",
                     "final_label_source": "human_majority", "ramin_label": "Contextualization",
                     "sarah_label": "Contextualization", "fakhri_label": "Contextualization"}
                    for i in range(1, 30)]
        original.append(dict(original[0], annotation_id="gold_0043", doi="10.1126", final_label="Explanation"))
        reviewed = [dict(row, new_label_Contextualization="Contextualization" if i < 29 else "", Comment_on_="")
                    for i, row in enumerate(original)]
        reviewed[0]["new_label_Contextualization"] = "Announcement"
        return list(original[0]), original, reviewed

    def test_v3_changes_only_reviewed_final_labels_and_preserves_human_labels(self):
        columns, original, reviewed = self.fixture()
        rows, report = build_rows(columns, original, reviewed)
        self.assertEqual(report["reviewed_rows"], 29)
        self.assertEqual(report["changed_rows"], 1)
        self.assertEqual(rows[0]["final_label"], "Announcement")
        self.assertEqual(rows[0]["final_label_v2"], "Contextualization")
        self.assertEqual(rows[0]["final_label_source"], "posthoc_handbook_review")
        self.assertEqual(rows[0]["ramin_label"], original[0]["ramin_label"])
        self.assertEqual(original[0]["final_label"], "Contextualization")

    def test_confirmed_spreadsheet_doi_mistake_is_recorded_and_not_propagated(self):
        columns, original, reviewed = self.fixture()
        reviewed[-1]["doi"] = "101.126"
        rows, report = build_rows(columns, original, reviewed)
        self.assertEqual(rows[-1]["doi"], "10.1126")
        self.assertEqual(len(report["ignored_review_metadata_edits"]), 1)

    def test_unexpected_text_changes_are_rejected(self):
        columns, original, reviewed = self.fixture()
        reviewed[0]["annotation_text"] = "Altered text"
        with self.assertRaisesRegex(ValueError, "Unexpected original-field edit"):
            build_rows(columns, original, reviewed)

    def test_missing_review_decision_is_rejected(self):
        columns, original, reviewed = self.fixture()
        reviewed[0]["new_label_Contextualization"] = ""
        with self.assertRaisesRegex(ValueError, "Missing or invalid review label"):
            build_rows(columns, original, reviewed)

    def test_review_outside_contextualization_is_rejected(self):
        columns, original, reviewed = self.fixture()
        reviewed[-1]["new_label_Contextualization"] = "Other"
        with self.assertRaisesRegex(ValueError, "outside the agreed"):
            build_rows(columns, original, reviewed)

    def test_empty_spreadsheet_columns_are_ignored_but_filled_ones_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            path.write_text('annotation_id;;new_label_Contextualization\na;;Announcement\n', encoding="utf-8")
            columns, rows = read_table(path, review=True)
            self.assertNotIn("", columns)
            self.assertEqual(rows[0]["annotation_id"], "a")
            path.write_text('annotation_id;;new_label_Contextualization\na;unexpected;Announcement\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unnamed column content"):
                read_table(path, review=True)


class V3PreparationTests(unittest.TestCase):
    def fixture(self, folder):
        source_path, source_manifest_path = ValidationTests().fixture(folder, duplicate=True)
        with source_path.open(encoding="utf-8-sig", newline="") as stream:
            original = list(csv.DictReader(stream, delimiter=";"))
        other_labels = sorted(LABELS - {"Contextualization"})
        for index, row in enumerate(original):
            row["final_label"] = "Contextualization" if index < 29 else other_labels[index % 6]
        original[-1]["final_label"] = original[-2]["final_label"]
        self.write_csv(source_path, original)
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        source_manifest["outputs"]["csv"]["sha256"] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        from collections import Counter
        source_manifest["final_label_distribution"] = dict(Counter(row["final_label"] for row in original))
        source_manifest_path.write_text(json.dumps(source_manifest), encoding="utf-8")
        old_rows, old_report = prepare(source_path, source_manifest_path)
        old_csv = folder / "training_v2.csv"
        old_report_path = folder / "preparation_v2.json"
        self.write_csv(old_csv, old_rows)
        old_report["training_csv_sha256"] = hashlib.sha256(old_csv.read_bytes()).hexdigest()
        old_report_path.write_text(json.dumps(old_report), encoding="utf-8")
        reviewed = [dict(row, new_label_Contextualization="Announcement" if index < 17 else
                         "Contextualization" if index < 29 else "", Comment_on_="")
                    for index, row in enumerate(original)]
        revised, review_report = build_rows(list(original[0]), original, reviewed)
        revised_csv = folder / "gold_v3.csv"
        revised_manifest_path = folder / "gold_v3_manifest.json"
        self.write_csv(revised_csv, revised)
        revised_manifest = {
            **review_report, "version": 3, "rows": 500,
            "inputs": {"v2_csv_sha256": old_report["input_csv_sha256"],
                       "v2_manifest_sha256": old_report["input_manifest_sha256"]},
            "outputs": {"csv": {"sha256": hashlib.sha256(revised_csv.read_bytes()).hexdigest()}},
        }
        revised_manifest_path.write_text(json.dumps(revised_manifest), encoding="utf-8")
        return (revised_csv, revised_manifest_path, old_csv, old_report_path), old_rows

    def write_csv(self, path, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
            writer.writeheader()
            writer.writerows(rows)

    def test_v3_keeps_reference_ids_groups_folds_and_model_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, old_rows = self.fixture(Path(tmp))
            rows, report = prepare_v3(*args)
            self.assertEqual(len(rows), 499)
            self.assertEqual(report["changed_training_labels"], 17)
            self.assertEqual(report["label_counts"]["Contextualization"], 12)
            self.assertEqual([(row["annotation_id"], row["group_id"], row["fold"], row["text_only"], row["text_with_context"]) for row in rows],
                             [(row["annotation_id"], row["group_id"], row["fold"], row["text_only"], row["text_with_context"]) for row in old_rows])

    def test_v3_rejects_an_altered_release_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, _ = self.fixture(Path(tmp))
            with args[0].open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "CSV hash"):
                prepare_v3(*args)

    def test_v3_rejects_metadata_changes_even_if_manifest_hash_is_updated(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, _ = self.fixture(Path(tmp))
            _, revised = read_table(args[0])
            revised[0]["annotation_text"] = "Unexpected changed text"
            self.write_csv(args[0], revised)
            manifest = json.loads(args[1].read_text(encoding="utf-8"))
            manifest["outputs"]["csv"]["sha256"] = hashlib.sha256(args[0].read_bytes()).hexdigest()
            args[1].write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Original metadata differs"):
                prepare_v3(*args)

    def test_v3_rejects_reference_fold_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, _ = self.fixture(Path(tmp))
            _, reference = read_table(args[2])
            reference[0]["fold"] = str((int(reference[0]["fold"]) + 1) % 5)
            self.write_csv(args[2], reference)
            report = json.loads(args[3].read_text(encoding="utf-8"))
            report["training_csv_sha256"] = hashlib.sha256(args[2].read_bytes()).hexdigest()
            args[3].write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fold assignments do not match"):
                prepare_v3(*args)


class EpochSelectionTests(unittest.TestCase):
    def fixture(self):
        return [{"annotation_id": f"inner_{index:03d}", "uri": f"uri:{index}",
                 "group_id": f"group:{index // 2}", "final_label": sorted(LABELS)[index % 7],
                 "text_only": "Example text"} for index in range(140)]

    def test_inner_split_keeps_groups_separate_and_is_order_independent(self):
        rows = self.fixture()
        fit, validation, report = validation_split(rows)
        self.assertEqual({row["annotation_id"] for row in fit + validation}, {row["annotation_id"] for row in rows})
        self.assertFalse({row["group_id"] for row in fit} & {row["group_id"] for row in validation})
        self.assertEqual({row["final_label"] for row in fit}, LABELS)
        self.assertEqual({row["final_label"] for row in validation}, LABELS)
        self.assertEqual(report, validation_split(list(reversed(rows)))[2])

    def test_epoch_choice_keeps_earliest_best_and_stops_after_two_nonimprovements(self):
        tracker = EpochChoice()
        self.assertFalse(tracker.observe(1, 0.2))
        self.assertFalse(tracker.observe(2, 0.4))
        self.assertFalse(tracker.observe(3, 0.4))
        self.assertTrue(tracker.observe(4, 0.3))
        self.assertEqual(tracker.best_epoch, 2)

    def test_epoch_choice_rejects_invalid_metrics(self):
        with self.assertRaises(ValueError):
            EpochChoice().observe(1, float("nan"))
        with self.assertRaises(ValueError):
            EpochChoice().observe(2, 0.3)

    def selection_report(self):
        fit, _, split = validation_split(self.fixture())
        return {
            "selected_epochs": 2, "training_arguments": {"num_train_epochs": 2},
            "training_metrics": {"epoch": 2.0},
            "epoch_selection": {"protocol": dict(SELECTION_PROTOCOL), "split": split,
                "selected_epochs": 2, "best_validation_macro_f1": 0.4,
                "validation_history": [{"epoch": 1, "macro_f1": 0.2}, {"epoch": 2, "macro_f1": 0.4},
                                       {"epoch": 3, "macro_f1": 0.3}, {"epoch": 4, "macro_f1": 0.3}],
                "fit_class_weights": dict(zip(sorted(LABELS), class_weights(fit)))},
        }

    def test_selection_provenance_is_checked_against_outer_training_only(self):
        report = self.selection_report()
        check_selection_report(report, self.fixture())
        report["epoch_selection"]["split"]["validation_annotation_ids"].append("outer_test_item")
        with self.assertRaisesRegex(ValueError, "inner split differs"):
            check_selection_report(report, self.fixture())

    def test_refit_must_complete_the_selected_epochs(self):
        report = self.selection_report()
        report["training_metrics"]["epoch"] = 1.0
        with self.assertRaisesRegex(ValueError, "completed refit epochs differ"):
            check_selection_report(report, self.fixture())

    def test_selected_summary_permits_different_epoch_counts_but_separates_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = TransformerSummaryTests().fixture(Path(tmp))
            for fold in range(5):
                original = Path(tmp) / f"distilbert_fold{fold}_text_only"
                folder = Path(tmp) / f"distilbert_selected_fold{fold}_text_only"
                original.rename(folder)
                path = folder / "report.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                report.update(protocol="training_only_epoch_selection", selected_epochs=fold + 1,
                              epoch_selection={"protocol": dict(SELECTION_PROTOCOL),
                                               "training_arguments": {"num_train_epochs": 10}})
                report["training_arguments"]["num_train_epochs"] = fold + 1
                path.write_text(json.dumps(report), encoding="utf-8")
            with patch('bluesky_discourse.train_transformer.check_selection_report') as checker:
                _, report = summarize_runs(*args, selected_epochs=True)
                self.assertEqual(checker.call_count, 5)
            self.assertEqual([fold["selected_epochs"] for fold in report["fold_results"]], [1, 2, 3, 4, 5])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers", "accelerate")),
                         "Optional transformer training packages are not installed")
    def test_actual_trainer_callback_with_tiny_cpu_model_and_no_download(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification
        from bluesky_discourse.train_transformer import training_arguments as real_training_arguments
        backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "Example": 2, "text": 3}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
        def tiny_model():
            config = DistilBertConfig(vocab_size=4, max_position_embeddings=256,
                                     n_layers=1, n_heads=2, dim=16, hidden_dim=32, num_labels=7)
            config._attn_implementation = "eager"
            return DistilBertForSequenceClassification(config)
        def cpu_arguments(path, epochs, *, validation=False, seed=42):
            return real_training_arguments(path, epochs, validation=validation, use_cpu=True, seed=seed)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(SELECTION_PROTOCOL, {"max_epochs": 3}), \
                patch('bluesky_discourse.train_transformer.new_model', side_effect=tiny_model), \
                patch('bluesky_discourse.train_transformer.training_arguments', side_effect=cpu_arguments), \
                patch('torch.cuda.synchronize'), patch('torch.cuda.empty_cache'):
            result = select_epoch_count(self.fixture(), tokenizer, "text_only", Path(tmp), seed=43)
            self.assertIn(result["selected_epochs"], (1, 2, 3))
            self.assertEqual(result["training_arguments"]["seed"], 43)
            self.assertEqual(result["training_arguments"]["data_seed"], 43)
            self.assertEqual(result["split"], validation_split(self.fixture())[2])
            self.assertTrue(result["validation_history"])
            self.assertEqual(list(Path(tmp).rglob('*')), [])
            selection, trainer = select_epoch_count(self.fixture(), tokenizer, "text_only", Path(tmp),
                                                    seed=43, keep_best_checkpoint=True)
            self.assertFalse(selection["protocol"]["refit_full_outer_training"])
            self.assertTrue(selection["checkpoint_restored"])
            predicted = trainer.predict(trainer.eval_dataset)
            from bluesky_discourse.baseline import scores
            from bluesky_discourse.train_transformer import LABEL_ORDER
            actual = [LABEL_ORDER[int(i)] for i in predicted.label_ids]
            labels = [LABEL_ORDER[int(i)] for i in predicted.predictions.argmax(axis=-1)]
            self.assertAlmostEqual(scores(actual, labels)["macro_f1"], selection["best_validation_macro_f1"])
            self.assertEqual(list(Path(tmp).rglob('*')), [])


class BestCheckpointTests(unittest.TestCase):
    def report(self):
        rows = EpochSelectionTests().fixture()
        fit, _, split = validation_split(rows)
        report = EpochSelectionTests().selection_report()
        report.update(train_rows=len(fit), outer_train_rows=len(rows), validation_rows=split["validation_rows"],
                      class_weights=dict(zip(sorted(LABELS), class_weights(fit))),
                      training_label_counts=split["fit_label_counts"], refit_training_seconds=0)
        report["training_arguments"]["num_train_epochs"] = SELECTION_PROTOCOL["max_epochs"]
        report["training_metrics"]["epoch"] = 4
        report["epoch_selection"]["protocol"]["refit_full_outer_training"] = False
        report["epoch_selection"].update(checkpoint_epoch=2, checkpoint_restored=True,
                                         checkpoint_storage="in_memory_cpu_state_dict")
        return rows, report

    def test_best_checkpoint_report_is_not_a_refit_report(self):
        rows, report = self.report()
        check_selection_report(report, rows, best_checkpoint=True)
        with self.assertRaisesRegex(ValueError, "protocol"):
            check_selection_report(report, rows)

    def test_missing_restore_wrong_epoch_and_refitting_rejected(self):
        for field, value in (("checkpoint_restored", False), ("checkpoint_epoch", 4)):
            rows, report = self.report()
            report["epoch_selection"][field] = value
            with self.assertRaisesRegex(ValueError, "not restored"):
                check_selection_report(report, rows, best_checkpoint=True)
        rows, report = self.report()
        report["refit_training_seconds"] = 1
        with self.assertRaisesRegex(ValueError, "not restored"):
            check_selection_report(report, rows, best_checkpoint=True)

    def test_using_outer_training_counts_or_weights_rejected(self):
        rows, report = self.report()
        report["train_rows"] = len(rows)
        with self.assertRaisesRegex(ValueError, "only inner-fitting"):
            check_selection_report(report, rows, best_checkpoint=True)

    def test_modes_have_separate_names_and_cannot_be_combined(self):
        self.assertEqual(run_mode(best_checkpoint=True),
                         ("distilbert_best_checkpoint", "best_validation_checkpoint"))
        self.assertEqual(run_mode(selected_epochs=True)[0], "distilbert_selected")
        with self.assertRaises(ValueError):
            run_mode(selected_epochs=True, best_checkpoint=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch is not installed")
    def test_cpu_snapshot_restores_best_weights_not_last_epoch(self):
        import torch
        model = torch.nn.Linear(1, 1)
        fake = types.ModuleType("transformers")
        fake.TrainerCallback = object
        fake.set_seed = lambda seed: None
        fake.DataCollatorWithPadding = lambda tokenizer: None

        class FakeTrainer:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

            def train(self):
                for epoch, score in enumerate((0.2, 0.6, 0.4, 0.3), 1):
                    with torch.no_grad():
                        self.model.weight.fill_(epoch)
                    control = types.SimpleNamespace(should_training_stop=False)
                    self.callbacks[0].on_evaluate(None, types.SimpleNamespace(epoch=epoch), control,
                                                   metrics={"eval_macro_f1": score})
                    if control.should_training_stop:
                        break
                return types.SimpleNamespace(metrics={"epoch": epoch})

        fake.Trainer = FakeTrainer
        arguments = types.SimpleNamespace(to_dict=lambda: {"seed": 44, "data_seed": 44, "num_train_epochs": 10})
        tokenizer = lambda texts, **kwargs: {"input_ids": [[1] for text in texts]}
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"transformers": fake}), \
                patch('bluesky_discourse.train_transformer.new_model', return_value=model) as factory, \
                patch('bluesky_discourse.train_transformer.training_arguments', return_value=arguments), \
                patch('torch.cuda.synchronize'):
            selection, trainer = select_epoch_count(EpochSelectionTests().fixture(), tokenizer,
                                                    "text_only", Path(tmp), seed=44, keep_best_checkpoint=True)
            self.assertEqual(factory.call_count, 1)
            self.assertEqual(selection["selected_epochs"], 2)
            self.assertEqual(selection["training_metrics"]["epoch"], 4)
            self.assertEqual(trainer.model.weight.item(), 2.0)
            self.assertEqual(list(Path(tmp).rglob('*')), [])

    def test_summary_reads_best_checkpoint_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = TransformerSummaryTests().fixture(Path(tmp))
            for fold in range(5):
                original = Path(tmp) / f"distilbert_fold{fold}_text_only"
                folder = Path(tmp) / f"distilbert_best_checkpoint_fold{fold}_text_only"
                original.rename(folder)
                path = folder / "report.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                report.update(protocol="best_validation_checkpoint", train_rows=21,
                              epoch_selection={"protocol": {**SELECTION_PROTOCOL, "refit_full_outer_training": False},
                                               "split": {"fit_rows": 21}, "training_arguments": {"num_train_epochs": 10}})
                path.write_text(json.dumps(report), encoding="utf-8")
            with patch('bluesky_discourse.train_transformer.check_selection_report') as checker:
                _, report = summarize_runs(*args, best_checkpoint=True)
                self.assertEqual(checker.call_count, 5)
                self.assertTrue(all(call.kwargs == {"best_checkpoint": True} for call in checker.call_args_list))
            self.assertEqual(report["protocol"], "best_validation_checkpoint")


class TrainingSeedTests(unittest.TestCase):
    def fixture(self, folder, seeds=(42, 43)):
        for seed in seeds:
            base = folder / f"seed{seed}"
            base.mkdir()
            args = TransformerSummaryTests().fixture(base)
            for fold in range(5):
                path = base / f"distilbert_fold{fold}_text_only" / "report.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                report["training_seed"] = seed
                report["training_arguments"].update(seed=seed, data_seed=seed)
                path.write_text(json.dumps(report), encoding="utf-8")
        # All synthetic CSV/preparation hashes are identical across seed folders.
        return folder / f"seed{seeds[0]}" / "training.csv", folder / f"seed{seeds[0]}" / "preparation.json"

    def test_training_arguments_use_requested_seed(self):
        fake = types.ModuleType("transformers")
        fake.TrainingArguments = lambda **kwargs: kwargs
        with patch.dict("sys.modules", {"transformers": fake}):
            args = training_arguments(Path("unused"), 3, seed=46)
        self.assertEqual(args["seed"], 46)
        self.assertEqual(args["data_seed"], 46)
        self.assertEqual(SELECTION_PROTOCOL["inner_seed"], 42)

    def test_seed_validation_rejects_mixed_fit_and_refit(self):
        report = {"training_seed": 43, "training_arguments": {"seed": 43, "data_seed": 43},
                  "epoch_selection": {"training_arguments": {"seed": 42, "data_seed": 42}}}
        with self.assertRaisesRegex(ValueError, "same training seed"):
            check_training_seed(report, 43)

    def test_summary_rejects_another_training_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, preparation = self.fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError, "Training seed differs"):
                summarize_runs(csv_path, preparation, Path(tmp) / "seed43", "text_only", training_seed=42)

    def test_seed_summary_uses_pooled_scores_and_sample_sd(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            csv_path, preparation = self.fixture(base)
            # Make the second repetition always predict a single category.
            for fold in range(5):
                folder = base / "seed43" / f"distilbert_fold{fold}_text_only"
                path = folder / "predictions.csv"
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream, delimiter=";"))
                for row in rows:
                    row["predicted_label"] = sorted(LABELS)[0]
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
                    writer.writeheader()
                    writer.writerows(rows)
                report_path = folder / "report.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report["predictions_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                report_path.write_text(json.dumps(report), encoding="utf-8")
            report = summarize_seed_runs(csv_path, preparation, base, "text_only", [42, 43])
            first, second = [r["scores"]["macro_f1"] for r in report["seed_results"]]
            result = report["mean_and_std_across_seeds"]["macro_f1"]
            self.assertAlmostEqual(result["mean"], (first + second) / 2)
            self.assertAlmostEqual(result["std_sample"], abs(first - second) / 2**0.5)
            self.assertEqual(report["training_seeds"], [42, 43])
            self.assertGreater(result["std_sample"], 0)

    def test_seed_summary_rejects_mixed_protocol_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            csv_path, preparation = self.fixture(base)
            for fold in range(5):
                path = base / "seed43" / f"distilbert_fold{fold}_text_only" / "report.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                report["training_arguments"]["learning_rate"] = 1e-4
                path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differ across training seeds"):
                summarize_seed_runs(csv_path, preparation, base, "text_only", [42, 43])

    def test_seed_summary_requires_distinct_repetitions(self):
        for seeds in ([42], [42, 42], [-1, 42]):
            with self.assertRaises(ValueError):
                summarize_seed_runs(Path("unused"), Path("unused"), Path("unused"), "text_only", seeds)


if __name__ == "__main__":
    unittest.main()




