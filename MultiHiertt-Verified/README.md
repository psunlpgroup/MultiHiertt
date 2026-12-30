# MultiHiertt-Verified v1.0

MultiHiertt-Verified is an evaluation set for numerical reasoning over financial text and hierarchical tables. The 2,032 examples retain their [MultiHiertt](https://github.com/psunlpgroup/MultiHiertt) UIDs, questions, source documents and split assignments. The first author reviewed the annotations after independent model reviews and adjudication.

| Split | Documents | Arithmetic | Span selection | Questions |
|---|---:|---:|---:|---:|
| Dev | 274 | 620 | 186 | 806 |
| Test | 411 | 924 | 302 | 1,226 |
| Total | 685 | 1,544 | 488 | 2,032 |

## Changes from MultiHiertt

| Split | Original | Removed | Kept | Answer, program or type revised | Only evidence revised |
|---|---:|---:|---:|---:|---:|
| Dev | 1,044 | 238 | 806 | 104 | 67 |
| Test | 1,566 | 340 | 1,226 | 155 | 106 |

Removed questions have design flaws. In the questions we kept, we corrected annotation errors, including the 27 test questions reported in [issue #6](https://github.com/psunlpgroup/MultiHiertt/issues/6). Question wording, paragraphs and tables are unchanged. This release does not cover the training set.

[`changes.csv`](changes.csv) lists every removed or revised UID with the original and verified answers and programs.

Scores on MultiHiertt-Verified are not comparable with scores on the original MultiHiertt, because both the questions and the scorer differ.

## Data

- `dataset/dev.json` contains development examples with annotations.
- `dataset/test.json` contains test inputs. Give this file to the model for inference.
- `dataset/test_gold.json` contains test annotations for scoring. Join records by `uid`. Keep these labels out of training, prompts and model selection.

All files are UTF-8 JSON arrays. The evaluation splits share no exact documents with each other. Three source documents also occur in the original MultiHiertt training set.

## Evaluate predictions

Use Python 3.9 or later. No additional packages are required. From this directory, run the command matching your prediction format.

```bash
python evaluate_verified.py test_predictions.json --mode answer-only
python evaluate_verified.py test_predictions.json --mode program
python evaluate_verified.py dev_predictions.json --gold dataset/dev.json --mode auto
```

Supply one JSON object per UID in a single array, in any order. These examples use illustrative UIDs.

```json
[
  {"uid": "example-1", "predicted_ans": "-12.5%"},
  {"uid": "example-2", "predicted_program": "subtract(70,80), divide(#0,80)"},
  {"uid": "example-3", "predicted_ans": "North America"}
]
```

- `answer-only` scores the submitted answer and ignores programs.
- `program` requires a program for arithmetic questions and accepts direct answers for span questions.
- `auto` is the default. It executes a supplied program and otherwise uses the submitted answer. In both program and auto modes, a failed program scores zero even if an answer is supplied.

Arithmetic questions are scored as follows.

- **Programs** must match the gold answer after both are rounded to five decimal places, with ties to even.
- **Submitted answers** may also differ from the gold answer by up to 0.1% of its value, capped at 0.1. For a gold answer of `-0.14751`, both `-0.1475` and `-14.75%` are correct.
- **Signs and percentages** count. For the same gold answer, `14.75%` and `-14.75` are wrong. Percentages are converted to fractions only when the `%` sign is present, so ask models to include it or to answer with a fraction.

Programs support `add`, `subtract`, `multiply`, `divide` and `exp`. Use `#0` for the first result. The scorer also accepts the original four-token step format.

For span questions, numeric answers are compared exactly. Text EM uses ordered normalized tokens and F1 uses token overlap.

The scorer reports mean EM and F1 as percentages. Use `--json` for machine-readable output and `--details scores.jsonl` for per-question results in a new file. Missing, extra or duplicate UIDs cause a file error.

If you already have predictions for all 1,566 original test questions, keep only the verified ones before scoring:

```python
import json

keep = {x["uid"] for x in json.load(open("dataset/test_gold.json"))}
predictions = json.load(open("../output/final_predictions/test_predictions.json"))
json.dump([p for p in predictions if p["uid"] in keep], open("test_predictions.json", "w"))
```

Do not score this dataset with `evaluate.py` or `evaluate_test.py` from the parent directory. They drop minus signs and percent signs, and miscalculate 48 of the verified gold programs.

Please cite the [original ACL 2022 paper](https://aclanthology.org/2022.acl-long.454/) and report the dataset version, evaluator version and scoring mode.
