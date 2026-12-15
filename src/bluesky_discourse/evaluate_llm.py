"""Validate saved LLM predictions and reproduce metrics without API calls."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

LABELS = ["Acknowledgment", "Announcement", "Contextualization", "Critique",
          "Evaluation", "Explanation", "Other"]
ROOT = Path(__file__).resolve().parents[2]


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns: {path}")
        rows = list(reader)
    ids = [r["annotation_id"] for r in rows]
    if not rows or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"Empty data, blank IDs, or duplicate IDs: {path}")
    return rows


def metrics(actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual/predicted labels must have equal nonzero length")
    if any(label not in LABELS for label in actual + predicted):
        raise ValueError("Unknown category")
    pairs = Counter(zip(actual, predicted))
    matrix = [[pairs[a, p] for p in LABELS] for a in LABELS]
    categories = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        count = sum(row[i] for row in matrix)
        categories[label] = {
            "support": support, "predicted_count": count, "correct": tp,
            "precision": tp / count if count else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + count) if support + count else 0.0,
        }
    correct = sum(a == p for a, p in zip(actual, predicted))
    return {
        "items": len(actual), "correct": correct, "accuracy": correct / len(actual),
        "macro_f1": sum(v["f1"] for v in categories.values()) / len(LABELS),
        "weighted_f1": sum(v["f1"] * v["support"] for v in categories.values()) / len(actual),
        "per_category": categories, "confusion_matrix": matrix,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix_axes": "rows=gold, columns=predicted",
        "errors": [{"actual": a, "predicted": p, "count": count}
                   for (a, p), count in sorted(pairs.items(), key=lambda pair: (-pair[1], pair[0]))
                   if a != p],
    }


def validate_predictions(gold, rows):
    index = {row["annotation_id"]: row for row in rows}
    gold_ids = {row["annotation_id"] for row in gold}
    if len(index) != len(rows) or set(index) != gold_ids:
        raise ValueError("Prediction IDs must match the unique gold IDs exactly")
    predicted = []
    for item in gold:
        row = index[item["annotation_id"]]
        for field in ("final_label", "annotation_text", "context_text"):
            if row[field] != item[field]:
                raise ValueError(f"{field} mismatch for {item['annotation_id']}")
        answer = json.loads(row["llm_response"])
        if (not isinstance(answer, dict) or answer.get("Answer") != row["predicted_label"]
                or not isinstance(answer.get("Reasoning"), str)):
            raise ValueError(f"Invalid/inconsistent response for {item['annotation_id']}")
        predicted.append(row["predicted_label"])
    return predicted


def file_record(path):
    return {"path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def align_labels(gold, source_gold, rows):
    """Change only the reference labels; validate original and target inputs."""
    validate_predictions(source_gold, rows)
    target = {r["annotation_id"]: r for r in gold}
    if set(target) != {r["annotation_id"] for r in rows}:
        raise ValueError("Source and target gold IDs must match exactly")
    aligned, changes = [], []
    for row in rows:
        if "previous_final_label" in row:
            raise ValueError("Input is already label-aligned; use the original run")
        item = dict(row, previous_final_label=row["final_label"],
                    final_label=target[row["annotation_id"]]["final_label"])
        aligned.append(item)
        if item["final_label"] != row["final_label"]:
            changes.append({"annotation_id": row["annotation_id"],
                            "previous_label": row["final_label"], "target_label": item["final_label"]})
    validate_predictions(gold, aligned)
    return aligned, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=ROOT / "outputs/training_data.csv")
    parser.add_argument("--predictions", nargs="+", metavar="NAME=PATH",
                        help="Optional named semicolon-separated prediction files")
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "outputs/llm_classification_v2/evaluation")
    parser.add_argument("--align-labels", action="store_true",
                        help="Create new prediction copies with target gold labels; never rerun models")
    parser.add_argument("--source-gold", type=Path,
                        help="Original gold CSV used in the saved predictions; required for alignment")
    args = parser.parse_args()
    if args.align_labels and (not args.source_gold or not args.predictions):
        parser.error("--align-labels requires --source-gold and explicit --predictions")
    if args.source_gold and not args.align_labels:
        parser.error("--source-gold requires --align-labels")
    required = ["annotation_id", "final_label", "annotation_text", "context_text"]
    gold = read_csv(args.gold, required + ["uri"])
    if len({row["uri"] for row in gold}) != len(gold) or any(not r["uri"] for r in gold):
        raise ValueError("Gold data must contain unique nonempty post URIs")
    source_gold = read_csv(args.source_gold, required) if args.align_labels else None
    base = ROOT / "outputs/llm_classification_v2"
    sources = args.predictions or [
        f"gpt-5.4={base / 'openwebui_gpt54_full/predictions.csv'}",
        f"gpt-oss:120b={base / 'openwebui_gptoss120b_full/predictions.csv'}",
    ]
    report = {
        "evaluation_created_utc": datetime.now(timezone.utc).isoformat(),
        "gold": file_record(args.gold), "evaluator": file_record(Path(__file__)),
        "python_version": sys.version, "models": {},
        "limitations": [
            "Descriptive single-run comparison; no significance or seed-robustness claims.",
            "Gold adjudication used GPT assistance. A later model-informed label review is not an independent annotation round.",
            "Historical exact model revisions, generation parameters, and per-run prompt snapshots were not saved.",
            "Input hashes reproduce scoring, not past model generation. Names identify reported runs, not verified server revisions.",
        ],
    }
    predictions = {}
    pending_copies = []
    for source in sources:
        name, separator, filename = source.partition("=")
        if not separator or not name or name in report["models"]:
            parser.error("Use unique NAME=PATH values")
        path = Path(filename)
        rows = read_csv(path, required + ["predicted_label", "llm_response"])
        alignment = None
        if args.align_labels:
            rows, changes = align_labels(gold, source_gold, rows)
            copy_path = args.outdir.parent / path.parent.name / "predictions.csv"
            if copy_path.exists() or copy_path.resolve() == path.resolve() or any(
                    p[0].resolve() == copy_path.resolve() for p in pending_copies):
                raise ValueError(f"Aligned output exists or conflicts; choose a fresh --outdir: {copy_path}")
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
            content = buffer.getvalue().encode("utf-8-sig")
            alignment = {"operation": "Reference-label replacement only; predictions and raw responses unchanged",
                         "source_predictions": file_record(path), "source_gold": file_record(args.source_gold),
                         "target_gold": file_record(args.gold), "changed_labels": changes}
            pending_copies.append((copy_path, content, alignment))
            prediction_record = {"path": str(copy_path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}
        else:
            prediction_record = file_record(path)
        predicted = validate_predictions(gold, rows)
        predictions[name] = predicted
        result = metrics([r["final_label"] for r in gold], predicted)
        report["models"][name] = {"predictions": prediction_record, "validation": "passed", **result}
        if alignment:
            report["models"][name]["label_alignment"] = alignment
        elif (path.parent / "label_alignment.json").exists():
            report["models"][name]["label_alignment"] = json.loads(
                (path.parent / "label_alignment.json").read_text(encoding="utf-8"))
        print(f"{name}: {result['correct']}/{result['items']} correct; "
              f"accuracy={result['accuracy']:.6f}; macro F1={result['macro_f1']:.6f}")
    if len(predictions) == 2:
        names = list(predictions)
        counts = Counter((predictions[names[0]][i] == row["final_label"],
                          predictions[names[1]][i] == row["final_label"])
                         for i, row in enumerate(gold))
        report["paired_correctness"] = {"first_model": names[0], "second_model": names[1],
            "both_correct": counts[True, True], "only_first_correct": counts[True, False],
            "only_second_correct": counts[False, True], "both_incorrect": counts[False, False]}
    # Only write after every file has passed validation; prediction files stay unchanged.
    for path, content, alignment in pending_copies:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        (path.parent / "label_alignment.json").write_text(
            json.dumps(alignment, indent=2) + "\n", encoding="utf-8")
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.outdir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "items", "correct", "accuracy", "macro_f1", "weighted_f1"], delimiter=";")
        writer.writeheader()
        for name, result in report["models"].items():
            writer.writerow({"model": name, **{k: result[k] for k in writer.fieldnames[1:]}})
    print(f"Reports: {args.outdir}")


if __name__ == "__main__":
    main()


