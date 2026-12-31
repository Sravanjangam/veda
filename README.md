# VEDA

**VEDA is a parallel System One decision model for AI agents, specializing in tool selection and workflow routing.**

Which tool should the agent call? How urgent is the request? Should a human review the action? VEDA reads the context once and scores the options for all three questions in a single forward pass.

When a customer reports a duplicate charge, VEDA can rank `lookup_transactions`, `issue_refund`, and `open_ticket` while estimating urgency and the need for review. VEDA returns a probability distribution for each decision. The agent handles argument generation, permission checks, and execution.

Built on [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), VEDA has **149.75 million parameters** and scores candidate answers directly, with **zero generated tokens**.

[Quick start](#quick-start) · [Checkpoints](#checkpoints) · [Evaluation](#evaluation) · [Training](#training) · [License](#license)

## A support ticket in one pass

> I was billed twice for my subscription. Please review the second charge.

A support system could ask all three questions together. The answers below are illustrative. No model predictions were used in this example.

| Question | Allowed answers | Example decision | How the application could use it |
|---|---|---|---|
| Which team owns this ticket? | Billing, technical support, account access | Billing | Put the ticket in the billing queue |
| Does the customer report a duplicate charge? | No, yes | Yes | Show the reviewer the two most recent charges |
| How urgent is the request? | Low, medium, high | Medium | Suggest a queue priority |

The same pattern works for document review and agent routing. An invoice service could ask whether a purchase order is present and which department should review it. An agent could rank a short list of tools before a separate component prepares and validates the arguments.

This is useful when several decisions share a long input. Packing the questions together avoids encoding that input separately for each question. The application receives structured scores it can inspect, log, or use to route uncertain cases to a reviewer. VEDA does not execute tools, authorize transactions, or write a reply.

## Quick start

From the repository root, install the package in a Python 3.10+ environment and run the CPU smoke tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -s tests/test_smoke.py
```

The [parallel prediction test](tests/test_smoke.py) creates a tiny, randomly initialized encoder and scores two questions in one pass. It checks the output shapes and probabilities without downloading a model. Its scores have no predictive meaning.

## Checkpoints

**[Download ep1.pt](https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep1.pt)** (571 MiB) for the model used in the evaluation below. Each file is a complete PyTorch state dictionary. Choose one to run inference.

| Checkpoint | What it contains |
|---|---|
| [ep1.pt](https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep1.pt) | Recommended model, 90.6% internal accuracy |
| [ep0.pt](https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep0.pt) | Earlier snapshot from the evaluated run, 84.5% internal accuracy |
| [ep2.pt](https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep2.pt) and [ep3.pt](https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep3.pt) | Additional snapshots from earlier training. No evaluation scores are available for these files. |

After installation, run the [CPU inference example](examples/predict.py) from the repository root.

```bash
mkdir -p checkpoints
curl -fL --retry 3 -o checkpoints/ep1.pt https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep1.pt
python examples/predict.py checkpoints/ep1.pt
```

The example verifies the [SHA-256 checksum](release/SHA256SUMS) before loading the weights. It downloads the ModernBERT configuration and tokenizer on first use, then scores two questions about a billing request locally. The [release](https://github.com/Sravanjangam/veda/releases/tag/checkpoints) includes all four checkpoints. See [model attribution](release/NOTICE.md) for the upstream license.

## How it works

1. **Pack the input.** [The packer](veda/pack.py) places the shared context, questions, and a marker for each answer option in one sequence.
2. **Score the options.** [The model](veda/model.py) encodes that sequence once. A small neural network reads each marker and assigns a score and a temperature, which adjusts how concentrated the probabilities are.
3. **Return one distribution per question.** [The prediction function](veda/serve.py) groups the options by question and returns the scores as probabilities, the selected option index, and its confidence.

| Question type | Code | Example |
|---|---|---|
| Choice | `choice` | Pick one of five tools |
| Binary | `noul` | Does the invoice include a purchase order? |
| Ordered rating | `score` | Rate urgency from low to high |

The [evaluated configuration](release/config.json) uses a 512-token sequence and up to 64 option markers. All questions share that budget. Long inputs can lose options during packing. Check the marker count and `meta["dropped"]` against the requested options before consuming the result.

## Evaluation

The following results come from a single training seed. **VEDA reached 90.6% accuracy on familiar decision tasks.** Results varied substantially on external datasets, particularly when choosing among many labels or judging which of two responses was better.

### Internal decisions

The internal evaluation draws from the calibration split of the [Open-Jev data](https://huggingface.co/datasets/ZefanCai/Open-Jev). The evaluation report lists 4,407 examples after filtering. The original split contains 4,672 rows. The saved metrics do not identify which rows were retained. Tasks include classifying support requests, applying workflow rules, and choosing actions in simulated environments.

| Checkpoint | Accuracy | Brier score ↓ |
|---|---:|---:|
| [Earlier checkpoint](release/metrics/internal_ep0.json) | 84.50% | 0.1696 |
| [Evaluated checkpoint](release/metrics/internal_ep1.json) | **90.60%** | **0.0870** |

Accuracy measures how often the top choice matched the reference answer. The Brier score measures the error in the predicted probabilities. Lower is better on the same task.

These examples share task formats with training. The result measures performance on familiar tasks and cannot establish a rank on the separate [public Typed Decisions benchmark](https://huggingface.co/datasets/LocalLLaMA/typed-decisions).

### Tool selection and response quality

| Evaluation | Examples | Result |
|---|---:|---:|
| [BFCL-derived tool selection](release/metrics/tool/bfcl_selection.json) | 986 | 73.43% accuracy |
| [NanoJev reference tool selection](release/metrics/tool/tool_calling.json) | 2,169 | 20.15% accuracy |
| [NanoJev agreement with teacher](release/metrics/tool/tool_calling.json) | 327 | 36.70% agreement |
| [JudgeBench](release/metrics/judge/judgebench.json) | 620 | 47.42% accuracy |
| [RewardBench](release/metrics/judge/rewardbench.json) | 2,985 | 52.09% accuracy |

**How to read the tool result.** VEDA selected the recorded answer on 724 of 986 examples in a [custom BFCL-based exercise](veda/bfcl_data.py). The reconstruction contains 746 five-option questions and 240 questions with an additional “none of these” option. That extra option appears only when it is correct, giving away the answer on those rows. The test excludes argument generation and multi-turn execution. Treat the score as a diagnostic. It cannot be compared with the [official Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard).

### Public classification datasets

| Dataset | Task | Examples | Accuracy |
|---|---|---:|---:|
| Banking77 | Choose among 77 banking intents | 3,076 | 13.46% |
| BoolQ | Answer a yes/no question about a passage | 3,270 | 42.02% |
| SST-2 | Classify sentiment as positive or negative | 872 | 49.31% |
| SST-5 | Rate sentiment on five levels | 2,210 | 34.89% |
| Enron | Detect spam | 2,000 | 50.00% |
| deepset | Detect prompt injection | 662 | 60.42% |

AG News was not run. The table follows the [saved public evaluation](release/metrics/p1_public.json). A [separate run](release/metrics/p1/summary.csv) recorded 13.75% on Banking77. The [classification evaluator](veda/eval_p1.py) combines the deepset train and test splits for its diagnostic and gives Banking77 a larger input budget.

### Speed and robustness

[Recorded inference time](release/metrics/speed.json) on an NVIDIA Tesla T4. Latency is measured for the entire batch.

| Batch size | Median latency | 95th percentile | Queries per second |
|---:|---:|---:|---:|
| 1 | 43.61 ms | 45.74 ms | 22.93 |
| 8 | 315.49 ms | 319.82 ms | 25.36 |
| 16 | 623.77 ms | 629.79 ms | 25.65 |

On a [58-example option-order test](release/metrics/robustness.json), accuracy fell from **79.31% to 55.17%** when the answer order was reversed. VEDA selected the same underlying answer in 60.34% of cases.

Before using VEDA for automatic routing, test it on your own examples, vary the option order, and measure how often confident predictions are wrong. Route uncertain cases to a reviewer and keep permissions and action validation in application code.

## Training

The [recorded training run](release/metrics/training_summary.json) used 136,398 rows. The current training code includes later changes to option shuffling and calibration. A new run can produce different results.

Prepare `train.jsonl` and `cal.jsonl` in the same directory. Each line contains a shared state, a list of questions, and one target distribution per question. Target probabilities follow the order of the options.

```json
{
  "state": "I was billed twice for my subscription.",
  "questions": [
    {
      "key": "queue",
      "type": "choice",
      "instructions": "Which team should review this?",
      "criteria": {"billing": "Payments and refunds", "support": "Technical problems"}
    }
  ],
  "targets": [[1.0, 0.0]],
  "kinds": ["choice"],
  "provenance": "example-001"
}
```

The example is expanded for readability. Store it on one line in JSONL. Keep calibration examples separate from training, and reserve an independent test set for final reporting.

```bash
python -m veda.train_kaggle --data ./data --out ./checkpoints/veda --epochs 4 --max-len 512
```

The trainer downloads the base encoder on first use and writes checkpoints, training metrics, and fitted temperatures to the output directory. The [mixture builder](veda/mix.py) shows how to convert source datasets into training rows. The [seed examples](README-seed.md) use a separate source format.

## Contributing

See the [contribution guide](CONTRIBUTING.md). For evaluation changes, include the dataset split, number of examples, candidate selection procedure, and raw results. Reporting both accuracy and the fraction of requests handled makes confidence-based routing easier to assess.

## License

The VEDA source code is available under the [MIT License](LICENSE). Third-party models and datasets retain their own licenses, including Salesforce's [xLAM function-calling data](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) from [APIGen](https://arxiv.org/abs/2406.18518).

<!-- streak: 2026-12-31T09:04:50 -->
