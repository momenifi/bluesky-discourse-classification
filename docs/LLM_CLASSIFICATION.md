# Handbook-Guided LLM Classification

## Primary Benchmark: Original v2 Labels

The paper now uses the original v2 majority/adjudication labels, not the
later model-informed v3 revisions. The classifier defaults to
`outputs/training_data.csv` and `outputs/llm_classification_v2/` for future
runs. Do not rerun the model to change reference labels: post text and source
context match between v2 and v3, and gold labels never entered the prompt.

The existing full predictions are reused without changing their predicted
labels or raw responses. Copies in `outputs/llm_classification_v2/` replace
only `final_label` by its v2 value, matched on annotation ID, preserving the
prior value in `previous_final_label`. Each copy has `label_alignment.json`
with source/target hashes and the exact changed reference labels. Both
inputs are validated, including IDs, text, context, original gold labels,
and raw JSON response consistency. The original v3 runs/reports stay intact.

Reproduce the v2 scores from the aligned copies:

```sh
python -m bluesky_discourse.evaluate_llm
```

The new primary reports are
`outputs/llm_classification_v2/evaluation/report.json` and `metrics.csv`.
To recreate copies and scores from the original predictions in a fresh
destination (the example is one shell command):

```sh
python -m bluesky_discourse.evaluate_llm --gold outputs/training_data.csv --align-labels --source-gold outputs/v3/training_data.csv --predictions gpt-5.4=outputs/v3/llm_classification/openwebui_gpt54_full/predictions.csv gpt-oss:120b=outputs/v3/llm_classification/openwebui_gptoss120b_full/predictions.csv --outdir outputs/llm_classification_v2_rebuild/evaluation
```

This operation refuses to overwrite aligned prediction copies. Normal
evaluation can be repeated without modifying either prediction file.
The sections below preserve the historical generation and v3 scoring record;
their v3 scores are NOT the primary paper results. Reverting reference labels
does not undo earlier error inspection or make the study a new untouched
test. The GPT-assisted-adjudication limitation also remains.

## Approach

`src/bluesky_discourse/classify_posts_llm.py` adapts Sebastian's supplied
script, keeping its `prompt()`, `predict()`, OpenAI-compatible client,
`Reasoning`/`Answer` output, and parallel prediction structure. Task-specific
changes load our data, insert our handbook, select seven labels, and save CSV.
Two initial fixes initialize `error_counter` and stop on a connection error.

The original local server/model and generation settings remain as comments.
The completed comparison instead used GESIS OpenWebUI at
`https://ai-openwebui.gesis.org/api/chat/completions` with model IDs
`gpt-5.4` and `gpt-oss:120b`. No fine-tuning was performed. Each request
included the post, available source context, and extracted text from
`docs/annotation_handbook_v2.docx`. The handbook includes illustrative
examples, so this is handbook-guided prompting, not strictly example-free
classification. Human labels and previous adjudication suggestions were
not sent. The template removes line breaks before constructing each request.

Both runs used the frozen v3 `outputs/v3/training_data.csv`: 499 unique
posts in the same order. Source context is not necessarily the immediate
parent. This comparison is the source-context condition; no text-only LLM
condition has been run. One-post checks verified connection and JSON format
before the full runs; their folders are separate from evaluation inputs.

## OpenWebUI Configuration

The test/full OpenWebUI setup used one worker, a 600-second request timeout,
and at most three rounds of attempts. The original 256-worker setting,
localhost connection, and model-list check are preserved in comments for
later restoration. JSON keys and allowed labels are checked locally.
Sampling, token-limit, thinking, reasoning-effort, and JSON-schema request
options were commented out for OpenWebUI compatibility. Consequently,
constants such as `TEMPERATURE = 0.5` were NOT sent to these runs: server/model
defaults applied and are not known from saved predictions. No tools/search
were requested; server-side configuration was not independently verified.

An API key comes from `OPENWEBUI_API_KEY` or a hidden interactive prompt.
Do not store it in source control. GESIS network/VPN access was needed in
the successful local workflow. A 403 occurred before VPN connection; the
successful retry does not by itself establish its server-side cause.

Exact server model revisions, historical per-run prompt snapshots, sampling
defaults, and request timestamps were not saved. Current input hashes make
scoring reproducible but cannot reconstruct past generation. Preserve the
available files; do not retrospectively claim these missing details were
recorded. For future runs, capture them before changing configurations.

## Archived v3 Results

Files below are relative to `outputs/v3/llm_classification/`:

| Run | Prediction file | Correct | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| GPT-5.4 | `openwebui_gpt54_full/predictions.csv` | 359/499 | 0.719439 | 0.648172 | 0.722611 |
| GPT-OSS-120B | `openwebui_gptoss120b_full/predictions.csv` | 320/499 | 0.641283 | 0.595503 | 0.634714 |

Both prediction files were checked against the frozen v3 gold data: exact
item coverage, unique IDs, matching texts/context/gold labels, valid label
names, and consistent JSON responses. Prediction files were not modified.

| Category | Support | GPT-5.4 F1 | GPT-OSS-120B F1 |
| --- | ---: | ---: | ---: |
| Acknowledgment | 45 | 0.769231 | 0.800000 |
| Announcement | 126 | 0.807407 | 0.723404 |
| Contextualization | 12 | 0.307692 | 0.296296 |
| Critique | 51 | 0.595238 | 0.552632 |
| Evaluation | 58 | 0.574713 | 0.556701 |
| Explanation | 159 | 0.771812 | 0.595041 |
| Other | 48 | 0.711111 | 0.644444 |

Macro F1 is the unweighted mean of the seven category F1 scores, with zero
for undefined category scores. Both models identified 8/12 Contextualization
items but overpredicted the category (40 GPT-5.4, 42 GPT-OSS). Explanation
was predicted as Announcement in 28 GPT-5.4 and 70 GPT-OSS cases.

## Reproduce Evaluation Without API Calls

From the classification repository:

```sh
python -m bluesky_discourse.evaluate_llm
python -m unittest discover -s tests -p test_evaluate_llm.py
```

The evaluator uses only the Python standard library. Its defaults now validate
the v2-aligned full prediction files before writing `evaluation/report.json` and
`evaluation/metrics.csv`. The JSON contains per-category scores, confusion
matrices (rows gold, columns predicted), errors, paired correctness, hashes,
and the evaluation creation time. That time is NOT the generation time.
It never contacts an API or changes the gold/prediction files. Repeating it
updates only these derived evaluation outputs. For other runs, use
`--predictions NAME=PATH NAME=PATH`, `--gold PATH`, and `--outdir PATH`.

To classify new data, install `openai pandas tqdm`, review the editable
settings at the top of the classifier, and run
`python -m bluesky_discourse.classify_posts_llm`. Use a fresh output folder.
The script now points to the v2 GPT-OSS output folder and refuses to overwrite
existing predictions; do not rerun it just to calculate scores. Results are saved
only after classification finishes, with no resume feature.

## Interpretation

These are descriptive single-run results, not a significance test or evidence
of seed robustness. The LLM runs used source context and handbook prompting;
DistilBERT used supervised training and out-of-fold evaluation. Their scores
describe these specific procedures, not a controlled model-family comparison.
The selected-epoch DistilBERT macro F1 was 0.516022 for text only and 0.482820
with context. GPT-assisted adjudication contributed to gold v2, and v3 labels
followed model error analysis: this is not independent validation of the gold
labels or an untouched external test set. Do not revise prompts based on
these errors and present the same items as a fresh test. Keep outputs private
until data-release requirements are settled; explanations can quote posts.


