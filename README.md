# Position-Balanced Solution Experiment

## Project

**Reducing Silent Positional Drift in Long-Document Question Answering through Position-Balanced Context Ensembling**

This code is the implementation for the solution-focused research paper that continues from Task 2.2D.

The earlier file, `answer_quintile_experiment.py`, was mainly used to diagnose the problem: it tested whether QA model performance changes when the answer appears in different document quintiles.

The new file, `position_balanced_solution_experiment.py`, goes one step further. It proposes and evaluates a method for reducing that limitation.

## Main Idea

The identified problem is **Silent Positional Drift**. This means a model may answer differently depending on where the correct answer appears in a long context, even when the question and answer content stay the same.

The proposed solution is **Position-Balanced Context Ensembling (PBCE)**.

PBCE does not retrain the model. Instead, it changes the inference process:

1. It takes the same long context.
2. It creates multiple sentence-level rotated versions of that context.
3. It runs the same QA model on each rotated view.
4. It groups similar answer predictions.
5. It selects the answer that has the best mix of model confidence and agreement across views.

The motivation is simple: if a model is sensitive to document position, then relying on only one positional view is risky. PBCE asks the model the same question from several balanced views and trusts answers that remain stable.

## Files

- `position_balanced_solution_experiment.py`  
  Main solution experiment script.

- `answer_quintile_experiment.py`  
  Shared helper code for loading SQuAD, building controlled quintile contexts, scoring EM/F1/ECE/PBS, and loading QA models.

- `requirements.txt`  
  Python dependencies.

## Methods Compared

The script compares three inference methods:

| Method | Description |
|---|---|
| `baseline` | Standard single-pass QA. The model reads the generated context once. |
| `sliding_window` | Strong baseline. The context is split into overlapping sentence windows and the highest-confidence answer is selected. |
| `pbce` | Proposed method. The context is rotated into multiple position-balanced views, and answers are selected using confidence plus agreement. |

## Models

The default models are:

- `distilbert-base-cased-distilled-squad`
- `deepset/roberta-base-squad2`

These are extractive QA models loaded through Hugging Face Transformers.

## Metrics

The script reports:

- **Exact Match (EM)**: whether the predicted answer exactly matches the gold answer after normalization.
- **Token F1**: token overlap between the predicted answer and the gold answer.
- **Expected Calibration Error (ECE)**: whether confidence matches actual correctness.
- **Position Bias Score (PBS)**: how uneven the model's F1 is across the five answer-position quintiles.
- **Latency**: average runtime per prediction.
- **Calls**: number of model calls used by each method.

Lower ECE and PBS are better.

## How to Run Locally

Open a terminal in the experiment folder:


Install dependencies:

```powershell
pip install -r requirements.txt
```

Run a small test:

```powershell
python position_balanced_solution_experiment.py --source squad --squad-loader official-json --max-examples 10 --target-tokens 950 --output-dir solution_results_test
```

Run the full paper experiment:

```powershell
python position_balanced_solution_experiment.py --source squad --squad-loader official-json --max-examples 100 --target-tokens 950 --output-dir solution_results_squad_100
```

## Output Files

After execution, the output folder contains:

- `solution_detailed_results.csv`  
  Every individual prediction.

- `solution_summary.json`  
  Machine-readable summary.

- `solution_summary.md`  
  Human-readable result tables for the paper.

Example:

```text
solution_results_squad_100/
  solution_detailed_results.csv
  solution_summary.json
  solution_summary.md
```



