# Bluesky discourse classification

Training workspace for classifying scholarly discourse in 500 English Bluesky
posts and replies. Implementation and training are carried out on the GESIS
server, step by step.

## Files

- `pyproject.toml`: Python package setup and pinned scikit-learn dependency.
- `src/bluesky_discourse/`: validation, preparation, baseline, TF-IDF, and transformer code.
- `data/`: final gold CSV, release manifest, and dataset instructions.
- `docs/ANNOTATION_METHODOLOGY.md`: annotation and final-label procedure.
- `docs/annotation_handbook_v2.docx`: definitions of the annotation categories.
- `.gitignore`: includes the final CSV and manifest; excludes other local data,
  credentials, environments, and results.
- `.gitattributes`: preserves the source CSV and manifest bytes across platforms.

The methodology references scripts in the original collection repository.
Those scripts are not required to train from the released gold dataset.

## GESIS setup

Publish this repository to a private Git remote, then run on the server:

```bash
git clone <repository-url>
cd bluesky-discourse-classification
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Python 3.11 or newer is required. The final dataset and manifest are included
in `data/` and will be retrieved when cloning the private repository.

## Training steps

1. Validate the CSV: expected rows, unique IDs, labels, text, and thread IDs.
2. Construct model input from post text and reply context.
3. Assign folds that keep related posts and replies together.
4. Evaluate a majority-class baseline.
5. Train TF-IDF plus logistic regression.
6. Inspect metrics and classification errors.
7. Compare a pretrained transformer if warranted.

The target is `final_label`: Acknowledgment, Announcement, Contextualization,
Critique, Evaluation, Explanation, or Other. Use text and conversational
context as features. Exclude annotator labels, LLM suggestions, adjudication
fields, and label provenance.

Fit each vectorizer only on its training fold. Report macro F1, accuracy,
weighted F1, per-class metrics, and a confusion matrix. Record dataset hashes,
dependency versions, fold assignments, seeds, and run settings for reproduction.

## Validate and prepare data

The CSV is parsed with a semicolon delimiter, UTF-8 BOM handling, and Python's
CSV parser, which handles quoted fields and embedded newlines. Validation
uses only the Python standard library. Preparation now additionally
uses scikit-learn 1.8.0 for fold assignment; install dependencies with
`python -m pip install -e .` before running it.

Validation checks required columns, consistent record widths, the release
SHA-256 hash, 500 rows, unique annotation IDs, nonempty item text and post/root
URIs, allowed final labels and their manifest counts, the 200/200/100 sample
design, item types, and final-label provenance counts (442 majority, 58 human
adjudications). It checks that `language_hint` is `en`; this does not independently
detect or verify the language. Empty context is allowed for originals and is
a warning for replies.

Run from the repository root in the activated environment:

```bash
python -m bluesky_discourse.validate_data
python -m bluesky_discourse.prepare_data
```

Validation flags one duplicate in the unchanged 500-row release: `gold_0411`
and `gold_0419` have the same post URI, text, and final label, but different
collection contexts and root identifiers. Its exit code is therefore 1.

Preparation validates the release hash and contents, then resolves this issue.
For repeated post URIs with identical text and labels, it prefers paired items
over independent replies, breaking ties by annotation ID. It retains
`gold_0411` and excludes `gold_0419`, producing 499 unique training items:
200 originals, 200 paired replies, and 99 independent replies. Conflicting
text or labels block preparation.

The two preparation outputs are `outputs/training_data.csv` and
`outputs/preparation_report.json`. The source release stays unchanged. The
report records hashes, counts, and exclusions.

Standalone validation also writes `outputs/data_validation.json`. Exit codes
are 0 for pass, 1 for failed checks, and 2 for invalid inputs or execution errors.
The expected duplicate error in this source release must not be interpreted as
a successful standalone validation. Preparation explicitly resolves differing
root identifiers through connected grouping, while retaining other checks.

The prepared CSV adds `group_id`, connecting recorded post, source, parent,
and root URIs across all source rows, including the excluded duplicate. This
conservatively keeps linked items in the same future fold even when recorded
root identifiers differ. These groups represent recorded connections, not
verified canonical Bluesky thread roots. `group_id` is for splitting, not a
model feature. Numerical features are learned separately within each training
fold during text-classifier evaluation, not during preparation.

Grouping treats every nonempty `uri`, `source_uri`, `parent_uri`, and `root_uri`
in a row as linked. It merges overlapping links transitively across rows.
Each `group_id` is `group_` followed by the SHA-256 hash of the lexicographically
smallest URI in that component. Group IDs are independent of input row order.
This rule uses recorded links only; missing links can leave related discussions
unconnected. The grouping does not guarantee independence by author or publication.

## Model text

The same preparation command adds two columns to `outputs/training_data.csv`:

| Column | Input |
| --- | --- |
| `text_only` | `[ORIGINAL]` or `[REPLY]`, followed by the item text |
| `text_with_context` | The same text, plus `[CONTEXT]` and available reply context |

Original posts have identical inputs in both columns. Replies without context
also have identical inputs; no empty context marker is added. Context is the
available collection-source text, not necessarily the immediate parent reply.

Whitespace is collapsed to single spaces. Words, case, punctuation, URLs,
mentions, hashtags, negation, and emojis are preserved. No tokens or vocabulary
are learned at this stage. We will compare these two inputs with TF-IDF later.
Do not concatenate the entire CSV into model input: use only the selected text
column, with `final_label` as target and `group_id` for splitting.

Re-running preparation refreshes the same CSV and report, recording the text
construction rule and output hash. Grouped folds are described below.

## Completed preparation record

Verified on 2026-10-11. The original annotation release contains 500 annotation
records but 499 distinct post URIs. Annotation agreement statistics remain
those of the original 500-record release; training uses the derived 499 items.
No replacement item was sampled or annotated.

| Property | Prepared dataset |
| --- | ---: |
| Original posts | 200 |
| Paired replies | 200 |
| Independent replies | 99 |
| Total unique post URIs | 499 |
| Connected groups | 292 |
| Largest connected group | 4 items |
| Replies with added context | 299 |

| Final label | Source release | Prepared dataset |
| --- | ---: | ---: |
| Acknowledgment | 45 | 45 |
| Announcement | 119 | 119 |
| Contextualization | 29 | 29 |
| Critique | 50 | 50 |
| Evaluation | 56 | 55 |
| Explanation | 154 | 154 |
| Other | 47 | 47 |

The prepared CSV retains source metadata and annotations for traceability and
adds `group_id`, `text_only`, `text_with_context`, and `fold`. Retaining metadata
does not make it a model feature. The source CSV and manifest are copied without
modification into `data/` and included in the private Git repository. Generated
outputs are excluded from Git and can be recreated with the commands above.

Git line-ending conversion is disabled for the source CSV and manifest using
`.gitattributes`. When committing this setting, re-stage these two files so a
previously normalized Git version is replaced by the byte-preserved release:

```bash
git add .gitattributes
git add --renormalize data/final_gold_dataset_v2.csv data/final_gold_dataset_v2_manifest.json
```

Verified SHA-256 values before fold assignment was added (the source CSV and
manifest remain unchanged; the current prepared hash is recorded in the report):

```text
Source CSV:    2f6e04a7c6c509d04c6a7784aa3e99d39dc00113f1a6301ff9568c29b8d4feff
Manifest:      aea6f5d05bf412eb649d28e1aa13e932a99e87f24ee13e8e5ca6faa0c32ac225
Prepared CSV:  faf4d342ddb3de5424a19695511cc1653a5d628e6cc3d6f65b2a09ba2085b921
```

Run the verification suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The verification suite covers valid release parsing, detection of changed
input hashes, conflicting duplicate roots, deduplication without input changes,
grouping through the excluded row, order-independent groups, text preservation,
exclusion of label metadata from text, and missing/unused context handling.
The actual prepared release was additionally checked for 499 nonempty text
inputs and identical text variants for original posts.

For each GESIS run, retain the preparation report alongside its generated CSV
and record the code revision and environment in the same ignored output folder:

```bash
git rev-parse HEAD > outputs/code_revision.txt
git status --short > outputs/working_tree.txt
python --version > outputs/python_version.txt
python -m pip freeze > outputs/environment.txt
```

Use a committed, clean code revision for reproducible experiments; a commit
hash alone does not capture uncommitted edits. Preparation is deterministic and
uses no random sampling during deduplication or text construction. Fold
assignment uses the fixed seed and recorded dependency versions described below.
The majority baseline and first text classifier are implemented below.

## Five evaluation folds

Re-run `python -m bluesky_discourse.prepare_data` to refresh the same two
preparation outputs, now including folds. No separate fold files are created.

`outputs/training_data.csv` stores each item's held-out fold in the `fold`
column, numbered 0 through 4. For evaluation round k, use `fold == k` for
testing and `fold != k` for training. Each item is tested once. Use these
same assignments for text-only and text-with-context comparisons.

The implementation is `assign_folds()` in `src/bluesky_discourse/prepare_data.py`.
It sorts input by annotation ID and uses
[StratifiedGroupKFold](https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
with `n_splits=5`, `shuffle=True`, and `random_state=42`. The groups are
`group_id` and the stratification labels are `final_label`. The algorithm aims
to balance label proportions subject to keeping groups intact; exact balance
is not guaranteed. The seed was fixed before any model evaluation.

`outputs/preparation_report.json`, under `folds`, records settings, installed
Python/scikit-learn/NumPy/SciPy versions, an assignment hash, and each fold's
train/test sizes, group counts, and test-label counts. The script checks
unique post URIs, assignment of every item exactly once, no connected group
crossing train/test boundaries, and all labels present in each test fold.
Tests also verify fixed-seed reproducibility under reordered input.

Verified on 2026-10-11: all nine tests passed, and the source release produced
the following held-out folds. All seven categories occur in each test fold.

| Fold | Test items | Training items |
| --- | ---: | ---: |
| 0 | 100 | 399 |
| 1 | 100 | 399 |
| 2 | 100 | 399 |
| 3 | 100 | 399 |
| 4 | 99 | 400 |

`--seed` permits an explicit alternative, but changing it creates a different
evaluation design and refreshes the outputs. Preserve the default assignments
for comparisons. Folds alone are not a separate validation set: future model
tuning must use only the training portion, with group-aware inner splits if
needed. Fit TF-IDF only on the training portion of each evaluation round.

## Majority baseline

The first evaluation deliberately ignores text. It measures what can be
achieved by always choosing the most frequent training label. This provides
a reference for the future TF-IDF plus logistic regression classifier; the
baseline itself is not logistic regression.

Run from the repository root after preparation:

```bash
python -m bluesky_discourse.baseline
```

Implementation: `evaluate()` in `src/bluesky_discourse/baseline.py`. For each
saved test fold k, it fits scikit-learn's
[DummyClassifier(strategy="most_frequent")](https://scikit-learn.org/1.8/modules/generated/sklearn.dummy.DummyClassifier.html)
using only `final_label` from the other four folds. A constant placeholder
feature is passed because no text or metadata features are needed. It then
predicts that training majority label for every item in fold k. In a tie,
scikit-learn selects the first tied label in its sorted class order.

The test labels are used only to score predictions. The majority is recomputed
separately for every training partition, not selected from the full dataset.
No TF-IDF, text classifier, tuning, or final deployment model is fitted here.
The baseline is deterministic and does not regenerate or modify folds.

The command checks that the prepared CSV matches the SHA-256 in its preparation
report, IDs and post URIs are unique, all five folds are present, and no group
crosses folds. It creates two files in the existing ignored `outputs/` folder:

- `baseline_predictions.csv`: one held-out prediction per item, containing ID,
  group, fold, actual label, predicted label, and whether it is correct.
- `baseline_report.json`: each fold's training label counts, majority choice,
  scores, combined held-out scores, per-label precision/recall/F1, and confusion
  matrix. It also records input/report/prediction/script hashes, the fold
  assignment hash, and installed Python/scikit-learn/NumPy/SciPy versions.

Scores include accuracy, macro F1, and weighted F1. Macro F1 averages the F1
scores of all seven labels equally; weighted F1 uses their test supports.
Undefined precision or F1 is set to zero. Overall scores combine the 499 held-out
predictions, each made without training on that item's fold. The JSON separately
reports the unweighted mean and population standard deviation across fold
scores; these are not confidence intervals and need not equal the combined score.
The confusion matrix uses actual labels as rows and predictions as columns,
with the recorded alphabetical label order.

Verified on 2026-10-15: Explanation was the training majority in every round.
The baseline correctly classified the 154 Explanation items and predicted
Explanation for the remaining 345 items as well.

| Metric | Combined held-out result |
| --- | ---: |
| Accuracy | 0.308617 (30.86%) |
| Macro F1 | 0.067381 |
| Weighted F1 | 0.145565 |

The high class imbalance allows 30.86% accuracy without inspecting any text;
the low macro F1 reflects failure to predict six categories. Compare the future
text model against these scores using the identical folds and metric settings.

All 12 tests passed. The baseline tests verify that a training majority can
differ from the full-dataset majority, every item has one held-out prediction,
groups crossing folds are rejected, and changing text or LLM metadata cannot
change baseline predictions. Existing validation and preparation tests also pass.

Source data and prepared fold assignments are unchanged by baseline evaluation.
To reproduce on GESIS, run setup, preparation, and baseline in that order,
and retain the environment and Git revision records described above. Re-running
the baseline refreshes its two outputs. The next section evaluates TF-IDF plus
logistic regression with all vocabulary learning restricted to training folds.

## TF-IDF plus logistic regression

Implementation: `src/bluesky_discourse/train_tfidf.py`. Run after setup and
preparation, from the repository root in the activated environment:

```bash
python -m bluesky_discourse.train_tfidf
```

This first experiment uses fixed settings, chosen before model scores were
examined. There is no hyperparameter search or selection of a new fold seed.
The command evaluates both `text_only` and `text_with_context` on the same
saved folds, using the same metric definitions as the majority baseline.

For each input variant and fold, `build_pipeline()` creates a fresh scikit-learn
[Pipeline](https://scikit-learn.org/1.8/modules/generated/sklearn.pipeline.Pipeline.html).
`fit()` receives only the four training folds' text and labels. It fits TF-IDF's
vocabulary and IDF weights, transforms the training text, and fits the classifier.
`predict()` transforms the held-out text using those fixed TF-IDF rules and
predicts labels. Test-only words are ignored; neither the vocabulary nor the
IDF weights are updated. Ten temporary pipelines are fitted in total: five
folds for each of the two input variants.

The [TfidfVectorizer](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
uses word unigrams and bigrams (`ngram_range=(1, 2)`) and sublinear term frequency
(`sublinear_tf=True`, using 1 + log(count) for nonzero counts). Other defaults
include lowercasing, smoothed IDF, L2 vector normalization, no stop-word removal,
and no vocabulary-size limit. The default token pattern keeps word tokens of
at least two characters. Consequently punctuation and emojis preserved in the
prepared text are not standalone features in this word-based representation;
URLs and mentions are split into word tokens. Markers such as `[REPLY]` become
ordinary lowercased word tokens. The prepared source text is not changed.

[LogisticRegression](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html)
uses `C=1.0`, the default L2 regularization, `solver="lbfgs"`,
`class_weight="balanced"`, `max_iter=2000`, `tol=1e-4`, and `random_state=42`.
For these seven labels, it fits a multinomial classifier rather than a binary
majority-versus-rest rule. Balanced class weights are computed from each
training partition only. They increase minority-category contributions to the
training loss, without guaranteeing good minority-category performance.
A convergence warning stops evaluation instead of silently accepting an
unfinished fit.

Only the selected text column is passed as a feature. Annotation IDs, group
and fold IDs, labels, user metadata, LLM suggestions, and adjudication fields
are excluded from the feature input. The shared checks in `baseline.py` verify
prepared-file integrity and fold separation for both baseline and text models.

The command creates only two additional generated files in `outputs/`:

- `tfidf_predictions.csv`: 998 rows, one held-out prediction per item per variant
  (499 each), identified by `variant`, annotation ID, and fold. It includes
  actual and predicted labels and correctness, without copying post text.
- `tfidf_report.json`: fixed settings including vectorizer/classifier defaults,
  input/code/prediction hashes, fold assignment hash, dependency versions, and
  per-variant scores. It contains fold scores and vocabulary sizes, predicted
  label counts, per-category precision/recall/F1/support, and confusion matrices.

Overall scores use the combined held-out predictions. Fold means and population
standard deviations are also recorded separately, using all seven labels and
`zero_division=0`, matching the baseline. All comparisons below use the same
499 items and the same saved fold assignment hash.

First verified run on 2026-10-15:

| Model/input | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.308617 | 0.067381 | 0.145565 |
| TF-IDF + logistic regression, text only | 0.525050 | 0.428154 | 0.498116 |
| TF-IDF + logistic regression, text with context | 0.468938 | 0.368140 | 0.445129 |

Both text variants predict all seven categories. However, neither correctly
classifies any of the 29 Contextualization items: its precision, recall, and
F1 are all zero. The text-only model predicts Contextualization five times,
and the context model six times, all incorrectly. Predicting a category is
therefore distinct from successfully recognizing its true examples.

Text-only performs better overall for these fixed settings; this does not
establish that context never helps. Context concatenation, available source
context, model representation, sample size, and annotation boundaries may
affect the results. These explanations have not yet been tested. Do not tune
on these held-out results and then treat them as an untouched test estimate.
Any later tuning should use group-aware splits within the training folds.

All 16 tests passed. The new tests verify that test-only words never enter the
vocabulary and prediction does not update IDF, each item receives one held-out
prediction, annotation metadata does not affect predictions, label columns
cannot be selected as input, and group overlap is rejected. Re-running the
baseline after sharing its input checks reproduced its previous scores.

The source release, prepared CSV, and fold assignments remain unchanged. This
command evaluates fold-specific models; it does not save a model fitted to all
499 items. Retain the report, predictions, environment, and committed code
revision for reproducibility. The next learning step is examining the confusion
matrix and the failed Contextualization examples before choosing improvements.

## Single-fold pretrained transformer run

Added on 2026-10-15: `src/bluesky_discourse/train_transformer.py`. This is a
one-fold DistilBERT experiment for checking GPU training and measuring runtime,
not yet a complete five-fold transformer evaluation. No pretrained transformer
training results are claimed until this script is run on GESIS.

The checkpoint is
[distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased),
pinned to revision `12040accade4e8a0f71eabdb258fecc2e7e948be` for both tokenizer
and model. The encoder starts with pretrained weights; the seven-category
classification head starts with new weights. All model parameters are fine-tuned.
A warning that the classification-head weights are newly initialized is expected.
The script uses safetensors and does not execute custom model repository code.

The first planned run uses `text_only`, held-out fold 0 (100 items), and training
folds 1-4 (399 items). Settings are fixed before this transformer run:

| Setting | Value |
| --- | --- |
| Epochs | 3 |
| Learning rate | 0.00002 |
| Train/evaluation batch size | 8 |
| Gradient accumulation | 1 |
| Optimizer | PyTorch AdamW |
| Weight decay | 0.01 |
| Learning-rate schedule | Linear, 10% warmup |
| Maximum input length | 256 tokenizer tokens, including special tokens |
| Padding | Dynamic within each batch |
| Loss | Balanced, weighted cross entropy |
| Class weights | N_train / (7 * training count for the class) |
| Random and data seeds | 42 |
| Precision | Float32; no FP16, BF16, or TF32 |
| Attention implementation | Eager |
| Evaluation during training | None |
| Early stopping / checkpoint selection | None |

Unlike TF-IDF, the tokenizer's vocabulary comes from the pinned pretrained
checkpoint and is not learned from this dataset. The model receives tokenized
text and numeric labels, not annotation metadata. Class weights are calculated
from training rows only. The script uses Hugging Face Trainer with a weighted
loss callback and trains for exactly three epochs. It introduces the held-out
dataset only after training ends and evaluates once. There is no held-out-score
based parameter adjustment or checkpoint selection. Each invocation starts from
the original checkpoint, including when a different fold is requested.

The run truncates inputs longer than 256 tokens. The report counts inputs that
reach this limit; that count includes both exactly-at-limit and truncated inputs.
Seeded deterministic algorithms are enabled, but different hardware, drivers,
or dependency versions can still affect results. Installed versions are recorded.

### Environment already verified on GESIS

- Conda environment: `bluesky-discourse`, Python 3.11.17.
- PyTorch 2.6.0+cu124; CUDA available.
- NumPy 2.4.6; scikit-learn 1.8.0.
- Transformers 4.57.6; Accelerate 1.12.0; `pip check` passed.
- All 16 pre-transformer tests and both CPU baselines reproduced successfully.
- Installed packages recorded in `outputs/environment.txt`.

`pyproject.toml` now declares the pinned optional `transformer` dependencies.
The GPU-enabled PyTorch wheel was installed separately using the official
CUDA 12.4 index before installing this optional dependency group.

### Transfer and execute

On Windows, commit and push these updated files to the private remote:

```powershell
git add README.md pyproject.toml src/bluesky_discourse/train_transformer.py tests/test_validate_data.py
git commit -m "Add reproducible single-fold DistilBERT experiment"
git push
```

On GESIS:

```bash
conda activate bluesky-discourse
cd ~/bluesky-discourse-classification
git pull --ff-only
python -m pip install -e '.[transformer]'
python -m pip check
python -m unittest discover -s tests -v
```

Use the server's GPU allocation procedure. If a scheduler has already restricted
the job to one GPU, keep its `CUDA_VISIBLE_DEVICES` setting and run the training
command below directly. For a manually allocated GPU, enter its physical number
when prompted; the prompt does not reserve a GPU:

```bash
read -r -p "Enter your allocated GPU number: " GPU_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
python -c "import torch; print('Visible GPUs:', torch.cuda.device_count()); print('Selected:', torch.cuda.get_device_name(0))"
python -m bluesky_discourse.train_transformer --fold 0 --text-column text_only
```

Exactly one GPU must be visible. The script refuses CPU-only or multi-GPU
execution, preventing automatic use of all five shared GPUs. Logical CUDA
device 0 inside the process refers to the selected GPU. Do not use `torchrun`
or a distributed launcher. The first run requires network access to download
the checkpoint, which Hugging Face caches for later runs. GPU availability and
training duration have not yet been measured for this experiment.

### Outputs and interpretation

Only two result files are generated, in `outputs/distilbert_fold0_text_only/`:

- `predictions.csv`: the 100 held-out items' IDs, groups, fold, variant, actual
  labels, predicted labels, and correctness. Post text is not copied.
- `report.json`: held-out accuracy/macro F1/weighted F1, per-category metrics,
  confusion matrix, training-only class counts and weights, exact checkpoint
  revision, full training arguments, tokenization settings, training and total
  elapsed time, GPU name/memory, CUDA/dependency versions, and input/code hashes.

No intermediate checkpoints, fitted model, or online tracking runs are saved.
The script refuses a nonempty output directory to preserve earlier results.
For an intentional repeated run, provide a new `--outdir` and record why. A
single-fold result should be compared only with the corresponding fold of the
earlier models, not their combined five-fold scores. The next step, after
checking that this run completes, is to agree on the full evaluation protocol.
Avoid tuning based on the fold 0 test score and presenting that fold as untouched.

Record the code revision and environment after syncing, following the earlier
commands. Locally, 23 tests passed, including split separation, training-only
class weighting, feature-field restrictions, and weighted loss backpropagation.
A tiny randomly initialized DistilBERT also completed a CPU forward/backward
and optimizer-step test without downloads. Local testing used PyTorch 2.9.1+cpu
and Transformers 4.57.3. The full Trainer/CUDA run was subsequently executed
by the researcher on GESIS, with reported results recorded below.

## Combine the five transformer folds

The researcher reported successful GESIS runs with the fixed text-only settings:

| Fold | Training seconds | Held-out accuracy | Held-out macro F1 | Held-out weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 118.3 | 0.550000 | 0.379972 | 0.491520 |
| 4 | 96.2 | 0.626263 | 0.501404 | 0.597386 |

These are individual fold results, not the overall five-fold estimate. The
remaining-fold loop ran on GESIS; aggregation verifies the presence and
consistency of all five saved runs rather than assuming completion from a log.

The existing `train_transformer.py` now supports CPU-only aggregation. On
Windows, commit and push its update together with the README and tests:

```powershell
git add README.md src/bluesky_discourse/train_transformer.py tests/test_validate_data.py
git commit -m "Add checked five-fold transformer summary"
git push
```

Then on GESIS, in the active project environment:

```bash
git pull --ff-only
python -m unittest discover -s tests -v
python -m bluesky_discourse.train_transformer --summarize --text-column text_only
```

No model is loaded and no GPU or retraining is required. Inputs are
`outputs/training_data.csv`, its preparation report, and `report.json` plus
`predictions.csv` in each `outputs/distilbert_fold{k}_text_only/` directory,
for k from 0 through 4. `--runs-dir` can point to a different parent directory.

Aggregation checks the prepared input and fold hashes, prediction-file hashes,
completed statuses, matching checkpoint revision, compatible training settings,
identical package versions and recorded training-source hashes, and one test
prediction per prepared item. Actual labels, groups, variants, and fold IDs
must match the prepared CSV. No group may cross folds. Per-fold output paths,
log directories, and run names are allowed to differ; training settings are not.
This summary code can differ from the original training code: it records its
own hash and preserves the original training-source hashes in the report.

Only two summary files are added in `outputs/distilbert_text_only_summary/`:

- `predictions.csv`: all 499 held-out predictions, sorted by annotation ID.
- `report.json`: combined accuracy/macro F1/weighted F1, fold means and population
  standard deviations, per-category metrics, predicted-label counts, confusion
  matrix, summed training time, and input/run/report hashes and common settings.

The original five run directories remain unchanged. A nonempty summary
directory is rejected; use a new `--outdir` for an intentional repeat. The
summary prints overall metrics and per-category precision, recall, and F1.
Compare its `overall_out_of_fold` scores against the same field in the majority
and TF-IDF reports. Combined F1 is recomputed from all held-out predictions;
it is not obtained by averaging the five fold F1 values.

Locally, all 28 tests passed. Synthetic summary tests cover full prediction
coverage, missing runs, altered predictions, mixed settings, and duplicated
test IDs. Actual GESIS result files are not available in the local checkout,
so no combined transformer scores have been computed locally or inferred from
the displayed fold 0 and fold 4 results. Run aggregation on GESIS and retain its
two outputs with the environment and committed code revision.

## Error analysis of downloaded GESIS results

The five-fold text-only summary and predictions were copied from GESIS for
local inspection. The downloaded prediction hash matches its report; all 499
annotation IDs are unique and their actual labels match the unchanged gold
CSV. Recomputed accuracy and macro F1 agree with the saved metrics. Every
confusion-matrix row was checked against the prediction CSV.

The complete experiment made 284 correct predictions and 215 errors:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.308617 | 0.067381 | 0.145565 |
| TF-IDF, text only | 0.525050 | 0.428154 | 0.498116 |
| DistilBERT, text only | 0.569138 | 0.449501 | 0.531886 |

Summed training time was 546.2 seconds. These are descriptive comparisons from
one seeded evaluation, not a significance test or a repeated-seed estimate.

### Actual confusion counts

Rows below are predicted categories; columns identify the true category. These
counts describe all items in the two focal gold categories, including correct
predictions, rather than only their mistakes.

| Predicted category | True Contextualization (29) | True Evaluation (55) |
| --- | ---: | ---: |
| Acknowledgment | 0 | 8 |
| Announcement | 11 | 20 |
| Contextualization | 0 | 0 |
| Critique | 9 | 7 |
| Evaluation | 0 | 9 |
| Explanation | 6 | 5 |
| Other | 3 | 6 |

DistilBERT never predicts Contextualization in any of the five folds. The largest
destinations for its true examples are Announcement and Critique, not
Explanation. The category contains 14 original posts and 15 replies, so its
failure is not restricted to replies. The model correctly identifies only
9/55 Evaluation items; the most frequent error is Evaluation to Announcement.

Other frequent mistakes include Explanation to Announcement (44), Explanation
to Critique (24), and Other to Acknowledgment (19). Overall, 121/200 original
posts and 163/299 replies were classified correctly.

### Handbook and example inspection

All 29 Contextualization texts were inspected alongside their available
context, original human labels, and the rules in `annotation_handbook_v2.docx`.
Evaluation examples were inspected from each predicted-label destination;
this was a representative review, not a fresh annotation of every Evaluation
item. The distinctions of interest are broader-context connection versus
research description, publication sharing versus substantive assessment, and
assessment of the work versus interpersonal acknowledgment.

Examples worth discussing, without changing their gold labels:

- `gold_0002`: gold Contextualization, predicted Explanation. Its research agenda
  is connected to a changing sociopolitical climate, and all three humans chose
  Contextualization. This is a model error even among unanimously labeled items.
- `gold_0324`: gold Contextualization, predicted Announcement. Its text consists
  largely of a paper title and link. The handbook's bare-title/link guidance
  suggests Announcement, making this a candidate for an independent label audit.
  The three original labels were Contextualization, Announcement, Contextualization.
- `gold_0064`: gold Contextualization, predicted Announcement. The post combines
  explicit praise with an application context, raising the handbook's
  Evaluation/Contextualization boundary. It needs human assessment of the
  dominant function; the model prediction is not a replacement label.
- `gold_0015`: gold Evaluation, predicted Acknowledgment. It combines
  congratulations with an explicit assessment that the work is important.
  All three humans selected Evaluation. This supports investigating whether
  the model overweights social wording and misses the target of the assessment.
- `gold_0045`: gold Evaluation, predicted Announcement. The post explicitly
  endorses a publication as a good read. All three humans selected Evaluation;
  the handbook treats substantive recommendation as Evaluation.

Contextualization also had low initial human consistency: only 4/29 items were
unanimous, 11/29 had a two-human majority, and 14/29 required adjudication after
all three humans differed. Thus 48.3% of this category required adjudication,
compared with 58/499 (11.6%) across the prepared dataset. Evaluation had 12/55
unanimous items and 6/55 adjudicated items. These are diagnostics of annotation
difficulty, not proof that adjudicated labels are wrong or that disagreement
caused the model failure.

Limited training examples, overlapping communicative functions, missing context
in this text-only run, and possible gold-label inconsistencies are hypotheses
for further investigation. None is established as the cause by these results.
The trained model used balanced class weights; rarity alone is not a sufficient
explanation. No data or labels were changed, no category was merged, and no
additional models were fitted during this analysis.

The next step is an independent handbook-based audit of category boundaries,
ideally sampled across categories without displaying model predictions first.
Include both correctly and incorrectly classified examples to reduce selection
bias. Model predictions are diagnostic evidence, not votes in gold adjudication.
If the audit justifies label corrections, version the revised labels and report
them transparently; do not overwrite this release or treat performance on the
model-inspected items as a new untouched test estimate. Any parameter tuning
must still use group-aware training-only splits.

Hashes of the downloaded artifacts analyzed here:

```text
Predictions: 18fb8f1894af757e877d73fc258e69805604a9df5cf531edf43715f16ed65d58
Report:      5c3842ec2a8ca520f5a9e644187ec8114d04dba505178a8482d20a2c4466257f
```

## Gold v3 after the Contextualization review

Created on 2026-10-16 from the researcher's decisions in
`new_label_Contextualization`, saved in the edited CSV. All 29 originally
Contextualization items were reviewed, with 17 label changes and 12 retained
labels. The saved decisions are authoritative for this revision; tentative
suggestions in the conversation do not override them.

The edited export still contained six accidental DOI conversions from
`10.1126` to `101.126`, despite an attempted correction. Its complete bytes are
preserved in `data/contextualization_review.csv`. The original
`data/final_gold_dataset_v2.csv` was restored from the collection repository's
preserved release after checking its original SHA-256. Thus v2 is again
consistent with its existing manifest. No review decisions were lost.

The v3 builder uses validated original metadata exclusively. It applies only
the saved label decisions and comments; the six confirmed accidental DOI edits
are recorded in the manifest and do not propagate to the dataset. Other
unexpected edits to original fields stop the build. Empty unnamed spreadsheet
columns are ignored only if every cell in those columns is empty.

Added release files:

- `data/final_gold_dataset_v3.csv`: all 500 original annotation IDs and their
  metadata, with updated final labels where reviewed decisions changed them.
- `data/final_gold_dataset_v3_manifest.json`: input/output hashes, counts, review
  method and scope, and the complete 29-item decision log. It also lists the
  ignored accidental metadata changes and additional-parent-context flags.

The existing three-human labels, majority/adjudication fields, texts, context,
DOIs, and post/thread identifiers remain unchanged. `final_label_v2` and
`final_label_source_v2` preserve the old decisions. `new_label_Contextualization`
and `Comment_on_` retain the saved review data. Only the 17 changed items receive
`final_label_source=posthoc_handbook_review`. Six items are marked
`additional_parent_context_inspected=True`: gold_0171, gold_0403, gold_0439,
gold_0444, gold_0470, and gold_0476. Their parent text is not inserted into
`context_text`, so the input text remains comparable with previous experiments.

| Final label | V2 release | V3 release |
| --- | ---: | ---: |
| Acknowledgment | 45 | 45 |
| Announcement | 119 | 126 |
| Contextualization | 29 | 12 |
| Critique | 50 | 51 |
| Evaluation | 56 | 59 |
| Explanation | 154 | 159 |
| Other | 47 | 48 |
| Total | 500 | 500 |

Contextualization is retained. The repeated post `gold_0419` remains in both
annotation releases and must still be excluded from derived training data;
the release has 500 records, while training should continue to use 499 unique
posts. Review decisions and annotator metadata are never model features.

Reproduction is implemented in the single new script
`src/bluesky_discourse/build_gold_v3.py`. With the restored v2 source and
preserved review CSV in `data/`, run:

```bash
python -m bluesky_discourse.build_gold_v3 --outdir outputs/rebuild_gold_v3
```

The builder refuses to overwrite an existing release. The generated CSV should
have SHA-256:

```text
b6125c5efa21bf2bfc7cc4313136fae7fb93d716ed9bb1549aeda022f3952f0b
```

All 34 tests passed. A full-file comparison additionally verified all 500 IDs,
exactly 17 changed labels, preservation of every original metadata and human
annotation field, and agreement between the v3 CSV hash and its manifest.

This review followed model-error inspection, used assistant support, and was
not blind or an independent fourth annotation. Some decisions used additional
parent context that was not in the original annotation CSV. Do not recompute
original inter-annotator agreement using the revised final labels. Any future
model results on v3 must be reported as exploratory post-hoc label-revision
experiments; this release does not create a fresh untouched test set.

No retraining or fold reassignment was performed. Explicit v3 preparation was
subsequently added to the existing script, as described below. The standalone
validator remains specific to v2. Use the explicit v3 option and separate paths
rather than overwriting the original experiment outputs.

## Prepare v3 with frozen v2 folds

Implemented in `prepare_v3()` in the existing `prepare_data.py`; no new script
was added. On GESIS, after syncing these code changes, run:

```bash
python -m unittest discover -s tests -v
python -m bluesky_discourse.prepare_data --gold-version v3
```

Inputs are `data/final_gold_dataset_v3.csv`, its release manifest, and the
existing `outputs/training_data.csv` plus `outputs/preparation_report.json`
from v2. Keep these v2 reference outputs. The command checks source hashes,
review decisions, reference provenance, and the original fold assignment hash.
It retains exactly the same sampled IDs, excludes the same duplicate, verifies
metadata against the reference, and recomputes both model-text variants to
confirm they are unchanged. It also checks that reconstructed connection groups
match the frozen v2 groups. The preserved v2 fold values are copied, not
recalculated by a stratification algorithm.

The only generated files are:

- `outputs/v3/training_data.csv`: the same 499 unique posts with revised targets,
  review provenance, identical model text, and the original groups and folds.
- `outputs/v3/preparation_report.json`: v3 hashes, label counts, 17 changed IDs,
  v2 reference hashes, fold-assignment hash, unchanged-input checks, and updated
  test-label counts for each frozen fold.

Defaults preserve v2 behavior when `--gold-version` is omitted. V3 uses
`outputs/v3/` by default and rejects output paths that overwrite its v2 reference
files. `--seed` is not accepted for v3 because it performs no new fold assignment.
`--v2-training-csv` and `--v2-preparation-report` can explicitly locate archived
reference outputs. Missing or inconsistent reference files stop preparation;
the script does not silently replace the original folds.

The revised labels no longer have the original exact stratification balance.
All seven labels remain present in every training and test partition in this
release, but test Contextualization counts are now:

| Fold | Total test items | Contextualization test items |
| --- | ---: | ---: |
| 0 | 100 | 3 |
| 1 | 100 | 3 |
| 2 | 100 | 2 |
| 3 | 100 | 1 |
| 4 | 99 | 3 |

Training counts after duplicate exclusion are Acknowledgment 45, Announcement
126, Contextualization 12, Critique 51, Evaluation 58, Explanation 159, and Other
48. There are still 292 connected groups. The 500-row release has one additional
Evaluation record, the excluded duplicate `gold_0419`.

Verified local v3 training CSV SHA-256:

```text
4dfe7e866280a88eb24a6569bfd424c9552c8069d8ff7d3c5dd9679ffdad13d7
```

The assignment hash is unchanged from v2:

```text
93561e27d0625a89cc42a51c9704899e1e688d01acbe9174c4f2a4b6aeb324ed
```

All 38 tests passed. The additional tests check preserved IDs/groups/folds/text,
revised labels, corrupt release hashes, unexpected metadata edits even with an
updated release hash, and changed reference fold assignments. A full comparison
of the actual generated files verified all 499 items and the unchanged v2
reference file hashes. No models were trained during preparation.

Only after verifying this step on GESIS should training be rerun with explicit
`--csv outputs/v3/training_data.csv`,
`--preparation-report outputs/v3/preparation_report.json`, and separate v3 output
directories. Compare models within v3 using the same revised targets and frozen
folds. Differences between v2 and v3 scores reflect changed evaluation labels
as well as retraining and must not be described solely as model improvements.
The v3 results remain exploratory following error-informed label revision.

### GESIS v3 preparation verified

The researcher prepared v3 on GESIS and copied its training CSV and preparation
report back to Windows. Inspection verified the downloaded CSV hash equals
`4dfe7e866280a88eb24a6569bfd424c9552c8069d8ff7d3c5dd9679ffdad13d7`,
identical to local v3 preparation. All 499 rows match the v3 release metadata;
IDs, URIs, groups, folds, and both text inputs match the v2 training data.
Exactly 17 final labels differ. The same duplicate is excluded, there are
292 groups, and no group crosses folds. Manifest hashes and revised label
counts match. All seven classes remain present in every training partition.

The GESIS report references its original v2 preparation report, whose byte hash
differs from the local v2 preparation report. This is expected with different
environment metadata (local Python 3.12.7/NumPy 1.26.4 versus GESIS Python
3.11.17/NumPy 2.4.6). The referenced GESIS report, training data, and fold hashes
all match the archived GESIS v2 transformer summary provenance. The data and
fold assignments themselves are identical across environments. No files were
repaired, labels revised, or models retrained during this verification.

## Verified v3 model results on GESIS

The researcher copied the complete v3 experiment outputs back to Windows.
Inspection checked all five transformer fold reports and prediction hashes,
recomputed the 499-item held-out scores and confusion matrix, and matched the
saved combined summary. CPU baseline and both TF-IDF variants were also
verified against their prediction-file hashes, actual v3 labels, and fold IDs.
All models used the same training-data hash and frozen assignment hash.

| V3 model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.318637 | 0.069040 | 0.153992 |
| TF-IDF, text only | 0.545090 | 0.430555 | 0.521608 |
| TF-IDF, text with context | 0.486974 | 0.375268 | 0.473321 |
| DistilBERT, text only | 0.567134 | 0.431627 | 0.528396 |

DistilBERT correctly classified 283 items, versus 272 for text-only TF-IDF.
Its macro F1 advantage is 0.001072; this small observed difference does not
establish superiority or statistical significance. Per-category F1 shows
different strengths rather than consistent improvement:

| Label | Text-only TF-IDF F1 | Text-only DistilBERT F1 |
| --- | ---: | ---: |
| Acknowledgment | 0.7955 | 0.7091 |
| Announcement | 0.7184 | 0.7024 |
| Contextualization | 0.0000 | 0.0000 |
| Critique | 0.4088 | 0.4662 |
| Evaluation | 0.2316 | 0.1408 |
| Explanation | 0.5263 | 0.5692 |
| Other | 0.3333 | 0.4337 |

DistilBERT never predicts Contextualization. Its 12 gold examples are assigned
to Critique (6), Explanation (3), Announcement (2), and Other (1). Only 5/58
Evaluation items are correct; the other 53 are assigned to Announcement (27),
Acknowledgment (8), Critique (8), Other (6), and Explanation (4). Of 159
Explanation items, 72 are correct, 52 become Announcement, and 32 become
Critique. Across all items, the model predicts Announcement 210 times.

### Runtime investigation

V3 reported 65.8 seconds of summed training time versus 546.2 seconds for v2.
The five original v2 reports were available and compared with their v3
counterparts. Both experiments recorded RTX 2080 Ti GPUs, and v3 selected
physical GPU 1. All five v3 runs recorded completed epoch 3.0, the expected
399 or 400 training items, and 100 or 99 held-out items. Normalized training
arguments, model revision, tokenization, attention implementation, weighted-loss
description, and library versions match between v2 and v3. Recorded training
FLOP counts are identical for each corresponding fold. Thus there is no recorded
evidence that v3 skipped epochs or processed less training input.

The reports do not capture sufficient CPU/threading, GPU contention, or clock
information to determine the runtime cause. A different GPU model or reduced
epoch count is not supported by the inspected files. Treat shared-server
runtime as descriptive, not a controlled hardware benchmark; do not infer an
algorithmic speed improvement from this difference.

The reviewed labels alone did not resolve the small-class problem. Keep v3 and
the current results frozen. Any next hyperparameter experiment should define
group-aware validation inside each outer training partition, leaving the outer
test fold out of checkpoint/epoch selection. Do not keep revising gold labels
to increase agreement with model predictions. These v3 results remain an
exploratory analysis following model-informed label review.

Verified downloaded transformer summary artifacts:

```text
Report:      e6605bcc904b048b3323799bdd4491f175db10e7317ba40ff605215168e0d294
Predictions: f066b5ea47bb86a52815a3545ed34247dcfebe6171e6a9455be68b141b34da09
```

No labels, folds, model settings, or result files were changed and no models
were retrained during this inspection. The README records the findings.

## Training-only validation for epoch selection

The next experiment is implemented as `--select-epochs` in the existing
`train_transformer.py`. No new training script or data release was added.
The fixed three-epoch mode and its original directories remain available.
The v3 data, labels, text-only input, and outer folds stay frozen.

The protocol is fixed before the new model run:

1. For each outer fold, take only its training rows and sort by annotation ID.
2. Use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` to
   construct inner candidates. Choose the first candidate whose training and
   validation portions both contain all seven labels. This choice uses label
   coverage only, never model scores. It is one inner holdout, not a full
   five-fold inner cross-validation search.
3. Start from the pinned pretrained checkpoint. Fit on the inner-training
   portion and score inner-validation macro F1 after each complete epoch.
   Allow at most 10 epochs and stop after two consecutive epochs without a
   strictly higher score. Equal scores retain the earliest best epoch.
4. Discard the selection-stage model. Reset seed 42 and load the original
   pretrained checkpoint again. Refit on the full outer training portion for
   the selected number of epochs, then evaluate the outer test set once.

The learning rate, optimizer, batch size, tokenizer limit, class-weight rule,
and other settings remain as in the earlier experiment. Class weights are
computed from inner-training labels for selection and full outer-training
labels for refitting. The linear schedule is calculated for each stage's own
training budget. No model state or optimizer state is carried from selection
to refitting. No test dataset is supplied to the selection Trainer, and the
outer test scores do not determine stopping, epoch selection, or checkpoints.

Verified inner partitions on the actual v3 dataset:

| Outer fold | Inner training | Inner validation | Outer test | Contextualization in validation |
| --- | ---: | ---: | ---: | ---: |
| 0 | 319 | 80 | 100 | 2 |
| 1 | 319 | 80 | 100 | 1 |
| 2 | 319 | 80 | 100 | 2 |
| 3 | 319 | 80 | 100 | 2 |
| 4 | 320 | 80 | 99 | 1 |

Inner fold 0 satisfies coverage in all five cases. Inner training, validation,
and outer testing share no connected groups. Validation contains very few
Contextualization examples, so its class-specific signal and the selected
epoch count can be unstable. This procedure is a controlled experiment, not a
guarantee of improvement. Previous error analysis and v3 review mean the overall
study remains exploratory; training-only validation does not create an untouched
test set retrospectively.

### Run the first selected-epoch fold

On Windows, commit and push the updated existing files:

```powershell
git add README.md src/bluesky_discourse/train_transformer.py tests/test_validate_data.py
git commit -m "Add training-only validation and epoch selection"
git push
```

On GESIS, activate the project environment, pull, and run tests. Use the same
server GPU allocation procedure as before. Exactly one allocated GPU must be
visible; the production script still requires CUDA. The test suite's toy Trainer
experiment is explicitly forced to CPU, even on a server with GPUs.

```bash
conda activate bluesky-discourse
cd ~/bluesky-discourse-classification
git pull --ff-only
python -m unittest discover -s tests -v
python -m bluesky_discourse.train_transformer \
  --select-epochs \
  --csv outputs/v3/training_data.csv \
  --preparation-report outputs/v3/preparation_report.json \
  --fold 0 --text-column text_only \
  --outdir outputs/v3/distilbert_selected_fold0_text_only
```

For manual GPU allocation, set `CUDA_VISIBLE_DEVICES` to the permitted GPU
before the training command; keep a scheduler's existing restriction if one
is provided. The first run checks execution of this protocol. Do not modify
settings in response to its outer test score before completing the other folds.

After verifying execution, run the same command for folds 1 through 4 with
their corresponding new output directories. To summarize all five selected
runs, use both flags:

```bash
python -m bluesky_discourse.train_transformer \
  --summarize --select-epochs \
  --csv outputs/v3/training_data.csv \
  --preparation-report outputs/v3/preparation_report.json \
  --runs-dir outputs/v3 --text-column text_only
```

Each new fold still generates only `predictions.csv` and `report.json`.
The report additionally records inner split IDs/counts, validation score
history, stopping protocol, selected epochs, selection-only class weights,
selection training arguments, and separate selection/refit times. Its
`training_seconds` now includes both stages, unlike the previous single-stage
experiment, so runtime comparisons must account for that difference.
Intermediate checkpoints and final model files are not saved.

Selected runs use `distilbert_selected_fold{k}_text_only/`, and their summary
uses `outputs/v3/distilbert_selected_text_only_summary/`. They cannot be mixed
with fixed-epoch runs. Summary checks replay the stopping rule and verify the
recorded inner split against the outer training rows, selected and completed
refit epochs, and inner class weights. Different selected epoch counts across
folds are allowed intentionally; all other recorded settings must agree.

Verification: all 45 tests passed locally, including a tiny offline CPU
DistilBERT trained through the actual Trainer callback. Additional tests cover
deterministic group separation, tie handling, patience, invalid scores, split
provenance, completed refit epochs, and selected-run summary handling. The
integration test used temporarily installed Accelerate 1.12.0 with local
PyTorch 2.9.1+cpu and Transformers 4.57.3. The subsequent pinned pretrained GPU
runs on GESIS are recorded below.

### Verified GESIS selected-epoch results

All five runs and their combined summary were copied from GESIS and verified
locally on 2026-10-16 without retraining or modifying result files. Replaying
the existing summary checks confirmed the training-data and fold provenance,
prediction hashes, deterministic inner splits, validation stopping histories,
selected/completed refit epochs, and one held-out prediction per item. The
recomputed metrics, per-class report, confusion matrix, and fold records match
the copied summary. Its predictions CSV also matches the recombined fold rows.

The following are pooled out-of-fold scores over the same 499 v3 items and
frozen outer folds, not averages of the five fold scores:

| Model / input | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + logistic regression, text only | 0.545090 | 0.430555 | 0.521608 |
| DistilBERT, fixed three epochs, text only | 0.567134 | 0.431627 | 0.528396 |
| DistilBERT, training-only epoch selection, text only | 0.627255 | 0.516022 | 0.613056 |

Selected epochs for outer folds 0 through 4 were **6, 4, 6, 7, 5**. Selected-run
fold macro F1 scores were 0.501361, 0.397871, 0.502387, 0.610918, and 0.552368.
The combined model classified 313/499 items correctly, compared with 283/499
for fixed-three-epoch training: an accuracy increase of 6.012 percentage points
and macro F1 increase of 0.084395. These are observed differences, not a claim
of statistical significance. Total selection-plus-refit training time was
256.228 seconds; this excludes model-loading and other surrounding overhead.

| Label | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Acknowledgment | 45 | 0.7308 | 0.8444 | 0.7835 |
| Announcement | 126 | 0.6500 | 0.8254 | 0.7273 |
| Contextualization | 12 | 0.0000 | 0.0000 | 0.0000 |
| Critique | 51 | 0.4487 | 0.6863 | 0.5426 |
| Evaluation | 58 | 0.5000 | 0.3103 | 0.3830 |
| Explanation | 159 | 0.7440 | 0.5849 | 0.6549 |
| Other | 48 | 0.5208 | 0.5208 | 0.5208 |

Evaluation recall improved from 5/58 to 18/58. Contextualization was never
predicted: its 12 items were classified as Critique (6), Explanation (5), and
Other (1). Do not remove a class or revise gold labels merely to improve model
scores. Rare-class support and the post-hoc v3 label review remain limitations;
this experiment does not establish generalization to an untouched new dataset.

Result directory: `outputs/v3/distilbert_selected_text_only_summary/`.
Verified SHA-256 values:

```text
predictions.csv  8a80da35ac44057a0051bf406aaf9330a09aadafa56e6ef228287e227d2a1b90
report.json      fe567012798f65ee6e6811bf79460e78e5f85188774e36620ebe8a665c365983
```

Only this README was updated during verification; labels, folds, training code,
and all earlier and current result files were preserved.

### Verified source-context experiment

The five `outputs/v3/distilbert_selected_fold{k}_text_with_context/` folders
were copied from GESIS and checked locally on 2026-10-16. The combined context
summary folder was initially absent from the local copy. Calling `summarize_runs`
in memory nevertheless verified all five folds, prediction hashes, data/fold
provenance, settings consistency, training-only inner partitions, stopping
histories, and completed refit epochs. Recomputed pooled scores match the
reported GESIS summary; no model was trained and no result files were changed.

The combined context summary was subsequently copied and verified against
the recomputed report and all 499 recombined prediction rows. The predictions
file hash matches the saved report. Verified summary directory:
`outputs/v3/distilbert_selected_text_with_context_summary/`.

```text
predictions.csv  36930f53b36c4c198adffd8edfcbcdb767b5bc2fda1530d3548d7d0cdc42c138
report.json      0db1f9a1d2a181bc532e73a0091e22990809e1c697d0baae307adc6710a1c906
```

| Selected-epoch DistilBERT input | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| Text only | 0.627255 | 0.516022 | 0.613056 |
| Text with source-post context | 0.597194 | 0.482820 | 0.585503 |

Context-run selected epochs were **6, 7, 5, 4, 7** for folds 0 through 4;
total selection-plus-refit training time was 378.526 seconds. The context
model classified 298/499 items correctly, versus 313/499 for text only.
Macro F1 decreased by 0.033203 and accuracy by 3.006 percentage points.
These are descriptive comparisons, not significance tests.

Paired comparison of predictions on the same held-out items:

| Items | Both correct | Only text correct | Only context correct | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| All 499 | 260 | 53 | 38 | 148 |
| 200 originals | 121 | 12 | 12 | 55 |
| 299 replies | 139 | 41 | 26 | 93 |

Reply accuracy decreased from 180/299 (60.20%) to 165/299 (55.18%); original
accuracy remained 133/200 (66.50%). Predictions changed for 82 replies and
29 originals, including wrong-to-wrong changes. Originals have identical
input text across variants, but their predictions can still differ because
the models train on different reply representations and select epochs
separately. This compares two full training procedures, not a test-time-only
context intervention or proof that particular context caused each change.

Examples inspected against the prepared text and predictions (labels frozen):

| Reply | Gold label | Text-only prediction | Context prediction |
| --- | --- | --- | --- |
| gold_0146 | Explanation | Announcement | Explanation |
| gold_0321 | Evaluation | Other | Evaluation |
| gold_0079 | Explanation | Explanation | Critique |
| gold_0133 | Evaluation | Evaluation | Critique |

Critique F1 fell from 0.5426 to 0.4296; Evaluation F1 from 0.3830 to 0.3368.
Contextualization was again never predicted: its 12 examples were assigned
to Announcement (1), Critique (5), Explanation (4), and Other (2).

Only two held-out context inputs reached the 256-token limit (both in fold
4), versus none for text-only. Reaching the limit does not itself prove
truncation, and these counts give little support for widespread held-out
truncation as the main explanation. Context is the collected source post,
not necessarily the immediate parent. This experiment does not establish
that context is generally unhelpful. Text-only selected-epoch DistilBERT
remains the best observed configuration; label revision and repeated
inspection of these folds mean results should still be reported as exploratory.

## Handbook-Guided LLM Comparison

**Primary paper benchmark: v2.** Retain the original majority/adjudication
labels, including all 29 Contextualization items. The later v3 review and
experiments above remain archived exploratory work, not the primary results.
Saved LLM predictions have new v2-reference-label copies in
`outputs/llm_classification_v2/`; predictions and raw answers are unchanged.
Alignment metadata records the original files/hashes and changed reference
labels. New scoring reports are in `outputs/llm_classification_v2/evaluation/`.
No API rerun or model retraining is needed for this rescoring. The classifier
now defaults to v2 inputs/outputs, and the evaluator defaults to these v2
copies. Use existing v2 supervised results for comparison; v3-trained
supervised models cannot simply be rescored as v2 training experiments.

Historically, the GPT-5.4 and GPT-OSS-120B runs classified all 499 v3 items using
the handbook and available source context, without fine-tuning. Observed
macro F1 is 0.648172 and 0.595503, respectively. The earlier statement about
the best configuration concerns the preceding supervised experiments.
These single-run comparisons are descriptive; GPT-assisted adjudication,
post-hoc gold review, and missing historical generation settings limit claims.
See [LLM_CLASSIFICATION.md](docs/LLM_CLASSIFICATION.md) for methods, provenance
limitations, category scores, and commands. To reproduce scoring without
calling an API:

```sh
python -m bluesky_discourse.evaluate_llm
```

Primary metrics, confusion matrices, and input hashes are saved under
`outputs/llm_classification_v2/evaluation/`. The original v3 scoring remains
in `outputs/v3/llm_classification/evaluation/`. No original prediction files
are modified. See the documentation above for rebuilding aligned copies
from the original runs and verifying their provenance.

## Archived Refit Protocol: Repeated DistilBERT Training On v2

**Superseded for the main repeated-run experiment by the best-checkpoint
protocol below.** Preserve the completed refit verification run; do not mix
its results with best-checkpoint runs or launch this old batch by mistake.

The primary benchmark retains v2 labels, including 29 Contextualization
items. To assess fine-tuning variability, predefine training seeds
`42 43 44 45 46` and evaluate text-only and source-context configurations.
Keep the saved outer folds in `outputs/training_data.csv` unchanged. The
inner split also remains fixed (seed 42). `--seed` changes model initialization
and training randomness, NOT the outer folds or inner validation membership.
Each seed/fold independently selects epochs by training-only validation,
then restarts the pinned pretrained checkpoint and refits the full outer
training partition with that same training seed. No v3 selected epoch counts
are reused. This is 50 outer-fold experiments for two input configurations;
each selected-epoch experiment includes selection plus full-training refit.

Run on GESIS, not the Windows laptop. First synchronize the updated code
through Git using the usual commit/push/pull workflow; never discard local
or server changes. Activate `bluesky-discourse` in
`~/bluesky-discourse-classification`. Use only a GPU allocated to you; check
availability and allocation with the server administrator. Select it through
`CUDA_VISIBLE_DEVICES` before running Python. Do not copy a GPU number from
an old experiment. The script requires exactly one visible GPU.

First verify tests and one fold:

```bash
conda activate bluesky-discourse
cd ~/bluesky-discourse-classification
python -m unittest discover -s tests -v

# Set CUDA_VISIBLE_DEVICES to your allocated GPU before this command.
python -m bluesky_discourse.train_transformer \
  --csv outputs/training_data.csv \
  --preparation-report outputs/preparation_report.json \
  --select-epochs --seed 42 --fold 0 --text-column text_only \
  --runs-dir outputs/v2_repeated_distilbert/seed42
```

The new fold will be in
`outputs/v2_repeated_distilbert/seed42/distilbert_selected_fold0_text_only/`.
The existing original v2/v3 experiments are untouched. Do not regenerate the
folds or use v3 training files. Confirm the printed seed, input counts, and
selection/refit output before the full batch.

After the verification run succeeds, run this sequential batch inside tmux,
with the same environment and allocated GPU. A completed fold from the
verification run is reused; existing unfinished directories are not deleted
or silently overwritten. Any such directory needs inspection before retrying.
Keep the code, inputs, and environment unchanged throughout all repetitions.

```bash
set -euo pipefail
for seed in 42 43 44 45 46; do
  for text in text_only text_with_context; do
    runs="outputs/v2_repeated_distilbert/seed${seed}"
    for fold in 0 1 2 3 4; do
      folder="$runs/distilbert_selected_fold${fold}_${text}"
      if [[ ! -f "$folder/report.json" ]]; then
        python -m bluesky_discourse.train_transformer \
          --csv outputs/training_data.csv \
          --preparation-report outputs/preparation_report.json \
          --select-epochs --seed "$seed" --fold "$fold" \
          --text-column "$text" --runs-dir "$runs"
      fi
    done
    summary="$runs/distilbert_selected_${text}_summary"
    if [[ ! -f "$summary/report.json" ]]; then
      python -m bluesky_discourse.train_transformer \
        --summarize --select-epochs --seed "$seed" \
        --csv outputs/training_data.csv \
        --preparation-report outputs/preparation_report.json \
        --runs-dir "$runs" --text-column "$text"
    fi
  done
done

for text in text_only text_with_context; do
  python -m bluesky_discourse.train_transformer \
    --summarize-seeds --select-epochs --seeds 42 43 44 45 46 \
    --csv outputs/training_data.csv \
    --preparation-report outputs/preparation_report.json \
    --runs-dir outputs/v2_repeated_distilbert --text-column "$text"
done
```

No GPU is needed for either summarization command. Existing summaries are
not overwritten: for a repeated aggregation choose a new `--outdir`.
Seed aggregation revalidates the five raw folds for every seed, not merely
the previously computed summary. It checks matching data/folds, model
revision, source hashes/software/settings, expected training seeds, and
training-only selection provenance. The seed-42 default supports the original
single-seed report format, but the exact saved preparation report is still
required to reaggregate historical runs. The current local v2 CSV and fold
assignment hashes match the old v2 experiment, but its original preparation
report hash differs from the current file. Do not edit old run hashes or
relax validation to combine them. The new repetitions use the current frozen
input/report pair, separately from all historical runs.

Historical verification of the refit extension: 61 tests ran, 60 passed and the optional real Trainer
callback test was skipped because local `accelerate` was absent. The offline
tiny DistilBERT forward/backward test passed. All five actual v2 inner splits
were validated (319/80, 319/80, 319/80, 318/81, 320/80 fit/validation items);
every selected inner fold was 0. No full GPU training was performed locally.
Run the full tests again in the GESIS environment, then the one-fold check.

Each seed has 499 out-of-fold predictions. Compute pooled accuracy, macro
F1, and weighted F1 separately for each seed; then take their arithmetic mean
and **sample SD (ddof=1)** over five seeds. Do not pool all 2,495 predictions
as independent items or substitute fold SD for seed SD. The final folders
`distilbert_selected_text_only_seed_summary` and
`distilbert_selected_text_with_context_seed_summary` under
`outputs/v2_repeated_distilbert/` contain `seed_scores.csv` and `report.json`.
The JSON also records selected epochs per seed/fold and category-level mean
scores and SDs. These repetitions measure training randomness on fixed data
and splits, not uncertainty across new datasets/populations. Do not select
the best seed for the headline result. The original fixed-three-epoch v2
results remain a separate single-seed baseline unless explicitly repeated.

## Primary Repeated Protocol: Best Validation Checkpoint

Use `--best-checkpoint`, not `--select-epochs`. The latter remains available
only for reproducing the earlier epoch-count-selection-plus-refit protocol.
The two modes have different output-family names and cannot be combined.
Old outputs are never overwritten or treated as equivalent new runs.

For every training seed and outer fold, keep the same inner group split
(seed 42). Train only on the inner fitting subset, with class weights derived
only from that subset. Evaluate inner validation macro F1 after each epoch,
up to 10 epochs, stopping after two consecutive non-improvements. Keep the
earliest best epoch on ties. The callback retains one CPU snapshot of model
parameters/buffers on strict improvement. After stopping, restore exactly
that snapshot and predict the outer test items once. There is NO restart or
full-outer-training refit. The selected epoch may precede the last epoch
actually trained. Optimizer state is not restored because no further training
is performed. No model checkpoints are persisted: saved outputs are predictions
and reports; the best state is kept in memory only for evaluation.

The actual v2 fitting/validation counts for outer folds 0--4 are 319/80,
319/80, 319/80, 318/81, and 320/80. Outer test counts remain 100, 100, 100,
100, and 99. Reports distinguish actual `train_rows` from `outer_train_rows`
and `validation_rows`. Every fold still predicts all its outer test items;
every seed therefore has exactly 499 held-out predictions. Training seeds
are predefined as 42, 43, 44, 45, 46, with the same seeds for both input
conditions. The held-out labels must not select checkpoint, patience, or seed.

### GESIS: Verify One Fold First

Synchronize the changed code through Git and activate `bluesky-discourse`.
Use only your currently allocated/permitted GPU, selected through
`CUDA_VISIBLE_DEVICES`. Keep the code and environment fixed during the batch.
Freeze a copy of the exact v2 input/report pair inside the new run folder:

```bash
conda activate bluesky-discourse
cd ~/bluesky-discourse-classification
python -m unittest discover -s tests -v
mkdir -p outputs/v2_checkpoint_distilbert
cp -n outputs/training_data.csv outputs/v2_checkpoint_distilbert/training_data.csv
cp -n outputs/preparation_report.json outputs/v2_checkpoint_distilbert/preparation_report.json

python -m bluesky_discourse.train_transformer \
  --csv outputs/v2_checkpoint_distilbert/training_data.csv \
  --preparation-report outputs/v2_checkpoint_distilbert/preparation_report.json \
  --best-checkpoint --seed 42 --fold 0 --text-column text_only \
  --runs-dir outputs/v2_checkpoint_distilbert/seed42
```

The new folder is
`outputs/v2_checkpoint_distilbert/seed42/distilbert_best_checkpoint_fold0_text_only/`.
Expect a message that the best checkpoint was restored and tested without
refitting. Do not reuse the completed refit fold as part of this experiment.

### Full Batch After Verification

Run inside tmux after the one-fold output is checked. Existing completed
folds are skipped and validated during aggregation. Nonempty incomplete
folders are not deleted or overwritten and require inspection before retrying.
The following batch runs selection-only training, NOT full-training refits:

```bash
set -euo pipefail
base="outputs/v2_checkpoint_distilbert"
for seed in 42 43 44 45 46; do
  for text in text_only text_with_context; do
    runs="$base/seed${seed}"
    for fold in 0 1 2 3 4; do
      folder="$runs/distilbert_best_checkpoint_fold${fold}_${text}"
      if [[ ! -f "$folder/report.json" ]]; then
        python -m bluesky_discourse.train_transformer \
          --csv "$base/training_data.csv" \
          --preparation-report "$base/preparation_report.json" \
          --best-checkpoint --seed "$seed" --fold "$fold" \
          --text-column "$text" --runs-dir "$runs"
      fi
    done
    if [[ ! -f "$runs/distilbert_best_checkpoint_${text}_summary/report.json" ]]; then
      python -m bluesky_discourse.train_transformer \
        --summarize --best-checkpoint --seed "$seed" \
        --csv "$base/training_data.csv" \
        --preparation-report "$base/preparation_report.json" \
        --runs-dir "$runs" --text-column "$text"
    fi
  done
done

for text in text_only text_with_context; do
  python -m bluesky_discourse.train_transformer \
    --summarize-seeds --best-checkpoint --seeds 42 43 44 45 46 \
    --csv "$base/training_data.csv" \
    --preparation-report "$base/preparation_report.json" \
    --runs-dir "$base" --text-column "$text"
done
```

The two `distilbert_best_checkpoint_*_seed_summary` directories contain
`seed_scores.csv` and `report.json`. Means and sample SDs are calculated over
one pooled 499-item score per seed, not over folds or repeated copies of items.
The evaluator verifies checkpoint restoration, fit-only weights/counts, no
refit, data/fold hashes, and the same settings/source versions across seeds.
It rejects mixing the checkpoint protocol with refit or fixed-three-epoch
results. Keep all existing v2/v3 and LLM results unchanged. Report the fit-set
size trade-off and the fact that seed SD is conditional on these fixed data
and splits. No population-level significance claim follows from seed SD alone.

Local verification of the checkpoint mode: all 67 tests passed, including
the actual Trainer on a tiny offline CPU model. Tests checked that restored
weights come from the best epoch rather than the last epoch, reproduced the
best validation score after restoration, kept earliest ties, and rejected
missing restoration, refitting, incorrect fitting counts, or protocol mixing.
Only a temporary test dependency directory was used for local Accelerate;
no pretrained checkpoint was downloaded and no full GPU experiment was run.








