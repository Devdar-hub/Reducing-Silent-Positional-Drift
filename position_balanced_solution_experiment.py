

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from answer_quintile_experiment import (
    DEFAULT_MODELS,
    DEFAULT_SEED,
    DEFAULT_TARGET_TOKENS,
    QAExample,
    build_context_for_quintile,
    collect_global_distractors,
    distractors_for_example,
    exact_match,
    expected_calibration_error,
    find_answer_sentence,
    load_demo_examples,
    load_local_jsonl,
    load_squad_examples,
    make_qa_pipeline,
    normalize_answer,
    position_bias_score,
    predicted_answer_quintile,
    split_sentences,
    token_f1,
    word_count,
)


@dataclass(frozen=True)
class MethodPrediction:
    answer: str
    score: float
    answer_start: int
    latency_ms: float
    auxiliary_predictions: int
    method_details: str


def clamp_confidence(score: float) -> float:
   

    return max(0.0, min(1.0, float(score)))


def sentence_rotation_views(context: str, views: int = 5) -> List[str]:
    

    sentences = split_sentences(context)
    if len(sentences) < 2:
        return [context]

    rotations: List[str] = []
    for view_id in range(views):
        pivot = int(round(view_id * len(sentences) / views))
        rotated = sentences[pivot:] + sentences[:pivot]
        rotations.append(" ".join(rotated))
    return rotations


def baseline_predict(qa_pipeline, question: str, context: str) -> MethodPrediction:
    

    started = time.perf_counter()
    prediction = qa_pipeline(question=question, context=context)
    latency_ms = (time.perf_counter() - started) * 1000
    return MethodPrediction(
        answer=str(prediction.get("answer", "")),
        score=clamp_confidence(float(prediction.get("score", 0.0))),
        answer_start=int(prediction.get("start", -1)),
        latency_ms=latency_ms,
        auxiliary_predictions=1,
        method_details="single_context_pass",
    )


def sliding_window_predict(
    qa_pipeline,
    question: str,
    context: str,
    window_sentences: int = 16,
    stride_sentences: int = 8,
) -> MethodPrediction:
   

    sentences = split_sentences(context)
    if len(sentences) <= window_sentences:
        return baseline_predict(qa_pipeline, question, context)

    windows = []
    for start in range(0, len(sentences), stride_sentences):
        window = sentences[start : start + window_sentences]
        if not window:
            continue
        windows.append(" ".join(window))
        if start + window_sentences >= len(sentences):
            break

    started = time.perf_counter()
    best = {"answer": "", "score": -1.0, "start": -1}
    for window in windows:
        prediction = qa_pipeline(question=question, context=window)
        if clamp_confidence(float(prediction.get("score", 0.0))) > float(best["score"]):
            best = prediction
    latency_ms = (time.perf_counter() - started) * 1000

    return MethodPrediction(
        answer=str(best.get("answer", "")),
        score=clamp_confidence(float(best.get("score", 0.0))),
        answer_start=int(best.get("start", -1)),
        latency_ms=latency_ms,
        auxiliary_predictions=len(windows),
        method_details=f"sliding_windows={len(windows)}",
    )


def position_balanced_ensemble_predict(
    qa_pipeline,
    question: str,
    context: str,
    views: int = 5,
) -> MethodPrediction:
   

    contexts = sentence_rotation_views(context, views=views)
    started = time.perf_counter()
    raw_predictions = []

    for view_id, view_context in enumerate(contexts):
        prediction = qa_pipeline(question=question, context=view_context)
        raw_predictions.append(
            {
                "view_id": view_id,
                "answer": str(prediction.get("answer", "")),
                "score": clamp_confidence(float(prediction.get("score", 0.0))),
                "start": int(prediction.get("start", -1)),
            }
        )

    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for prediction in raw_predictions:
        key = normalize_answer(str(prediction["answer"]))
        grouped[key].append(prediction)

    best_key = ""
    best_group_score = -1.0
    for key, group in grouped.items():
        if not key:
            continue
        mean_confidence = statistics.mean(float(item["score"]) for item in group)
        agreement = len(group) / len(raw_predictions)
        # Agreement matters because robust answers should survive position shifts.
        group_score = 0.65 * mean_confidence + 0.35 * agreement
        if group_score > best_group_score:
            best_group_score = group_score
            best_key = key

    if not best_key:
        best_prediction = max(raw_predictions, key=lambda item: float(item["score"]))
        selected_group = [best_prediction]
    else:
        selected_group = grouped[best_key]
        best_prediction = max(selected_group, key=lambda item: float(item["score"]))

    latency_ms = (time.perf_counter() - started) * 1000
    confidence = statistics.mean(float(item["score"]) for item in selected_group)
    agreement = len(selected_group) / len(raw_predictions)
    calibrated_score = min(1.0, 0.65 * confidence + 0.35 * agreement)

    return MethodPrediction(
        answer=str(best_prediction["answer"]),
        score=calibrated_score,
        answer_start=int(best_prediction["start"]),
        latency_ms=latency_ms,
        auxiliary_predictions=len(raw_predictions),
        method_details=(
            f"views={len(raw_predictions)};agreement={agreement:.3f};"
            f"mean_confidence={confidence:.3f}"
        ),
    )


def run_method_prediction(
    method: str,
    qa_pipeline,
    question: str,
    context: str,
    ensemble_views: int,
) -> MethodPrediction:
    if method == "baseline":
        return baseline_predict(qa_pipeline, question, context)
    if method == "sliding_window":
        return sliding_window_predict(qa_pipeline, question, context)
    if method == "pbce":
        return position_balanced_ensemble_predict(
            qa_pipeline, question, context, views=ensemble_views
        )
    raise ValueError(f"Unknown method: {method}")


def prepare_examples(
    examples: Sequence[QAExample],
    max_examples: int,
    target_tokens: int,
    seed: int,
) -> List[Tuple[QAExample, str, List[str]]]:
    rng = random.Random(seed)
    global_distractors = collect_global_distractors(examples)
    prepared: List[Tuple[QAExample, str, List[str]]] = []

    for example in examples:
        answer_sentence = find_answer_sentence(example.context, example.answer)
        if answer_sentence is None:
            continue
        distractors = distractors_for_example(
            example=example,
            answer_sentence=answer_sentence,
            global_distractors=global_distractors,
            rng=rng,
            target_tokens=target_tokens,
        )
        prepared.append((example, answer_sentence, distractors))
        if len(prepared) >= max_examples:
            break
    return prepared


def run_solution_experiment(
    examples: Sequence[QAExample],
    model_names: Sequence[str],
    methods: Sequence[str],
    max_examples: int,
    target_tokens: int,
    seed: int,
    ensemble_views: int,
    output_dir: Path,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare_examples(
        examples=examples,
        max_examples=max_examples,
        target_tokens=target_tokens,
        seed=seed,
    )
    if not prepared:
        raise RuntimeError("No usable examples found.")

    rows: List[Dict[str, object]] = []
    for model_name in model_names:
        qa_pipeline = make_qa_pipeline(model_name)
        for method in methods:
            for example, answer_sentence, distractors in prepared:
                for quintile in range(1, 6):
                    built = build_context_for_quintile(
                        answer_sentence=answer_sentence,
                        distractor_sentences=distractors,
                        quintile=quintile,
                        total_sentences=len(distractors) + 1,
                    )
                    prediction = run_method_prediction(
                        method=method,
                        qa_pipeline=qa_pipeline,
                        question=example.question,
                        context=built.context,
                        ensemble_views=ensemble_views,
                    )
                    rows.append(
                        {
                            "model": model_name,
                            "method": method,
                            "id": example.qid,
                            "target_quintile": quintile,
                            "answer_sentence_index": built.answer_sentence_index,
                            "total_sentences": built.total_sentences,
                            "context_tokens": word_count(built.context),
                            "question": example.question,
                            "gold_answer": example.answer,
                            "prediction": prediction.answer,
                            "model_score": prediction.score,
                            "exact_match": exact_match(prediction.answer, example.answer),
                            "f1": token_f1(prediction.answer, example.answer),
                            "predicted_answer_start": prediction.answer_start,
                            "predicted_answer_quintile": predicted_answer_quintile(
                                prediction.answer_start, built.context
                            ),
                            "latency_ms": round(prediction.latency_ms, 3),
                            "auxiliary_predictions": prediction.auxiliary_predictions,
                            "method_details": prediction.method_details,
                        }
                    )

    detail_path = output_dir / "solution_detailed_results.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_solution_results(
        rows=rows,
        model_names=model_names,
        methods=methods,
        seed=seed,
        target_tokens=target_tokens,
        ensemble_views=ensemble_views,
    )
    summary_path = output_dir / "solution_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    write_solution_markdown(output_dir / "solution_summary.md", summary)
    write_solution_figures(output_dir, summary)
    return detail_path, summary_path


def summarize_solution_results(
    rows: Sequence[Dict[str, object]],
    model_names: Sequence[str],
    methods: Sequence[str],
    seed: int,
    target_tokens: int,
    ensemble_views: int,
) -> Dict[str, object]:
    summaries = []
    for model_name in model_names:
        for method in methods:
            method_rows = [
                row
                for row in rows
                if row["model"] == model_name and row["method"] == method
            ]
            if not method_rows:
                continue
            by_quintile: Dict[int, List[Dict[str, object]]] = {q: [] for q in range(1, 6)}
            for row in method_rows:
                by_quintile[int(row["target_quintile"])].append(row)

            quintile_rows = []
            mean_f1_values = []
            for quintile, group in by_quintile.items():
                mean_f1 = statistics.mean(float(row["f1"]) for row in group)
                mean_f1_values.append(mean_f1)
                quintile_rows.append(
                    {
                        "quintile": quintile,
                        "n": len(group),
                        "mean_exact_match": round(
                            statistics.mean(float(row["exact_match"]) for row in group),
                            4,
                        ),
                        "mean_f1": round(mean_f1, 4),
                        "ece": round(expected_calibration_error(group), 4),
                        "mean_score": round(
                            statistics.mean(float(row["model_score"]) for row in group),
                            4,
                        ),
                        "mean_latency_ms": round(
                            statistics.mean(float(row["latency_ms"]) for row in group),
                            3,
                        ),
                        "mean_auxiliary_predictions": round(
                            statistics.mean(
                                float(row["auxiliary_predictions"]) for row in group
                            ),
                            2,
                        ),
                    }
                )

            summaries.append(
                {
                    "model": model_name,
                    "method": method,
                    "overall_exact_match": round(
                        statistics.mean(float(row["exact_match"]) for row in method_rows),
                        4,
                    ),
                    "overall_f1": round(
                        statistics.mean(float(row["f1"]) for row in method_rows), 4
                    ),
                    "overall_ece": round(expected_calibration_error(method_rows), 4),
                    "position_bias_score": round(position_bias_score(mean_f1_values), 4),
                    "results_by_quintile": quintile_rows,
                }
            )

    return {
        "seed": seed,
        "target_context_tokens": target_tokens,
        "ensemble_views": ensemble_views,
        "total_predictions": len(rows),
        "unique_questions": len({str(row["id"]) for row in rows}),
        "methods": list(methods),
        "models": list(model_names),
        "summaries": summaries,
    }


def write_solution_markdown(path: Path, summary: Dict[str, object]) -> None:
    lines = [
        "# Solution Experiment Summary",
        "",
        f"Seed: `{summary['seed']}`",
        f"Target context tokens: `{summary['target_context_tokens']}`",
        f"Unique questions: `{summary['unique_questions']}`",
        f"Total rows: `{summary['total_predictions']}`",
        "",
        "| Model | Method | Overall EM | Overall F1 | Overall ECE | PBS |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in summary["summaries"]:
        lines.append(
            "| {model} | {method} | {overall_exact_match:.4f} | {overall_f1:.4f} | "
            "{overall_ece:.4f} | {position_bias_score:.4f} |".format(**item)
        )

    lines.extend(["", "## Per-Quintile Results", ""])
    for item in summary["summaries"]:
        lines.extend(
            [
                f"### {item['model']} / {item['method']}",
                "",
                "| Quintile | N | EM | F1 | ECE | Score | Latency ms | Calls |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in item["results_by_quintile"]:
            lines.append(
                "| {quintile} | {n} | {mean_exact_match:.4f} | {mean_f1:.4f} | "
                "{ece:.4f} | {mean_score:.4f} | {mean_latency_ms:.1f} | "
                "{mean_auxiliary_predictions:.2f} |".format(**row)
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def short_model_name(model_name: str) -> str:

    if "distilbert" in model_name.lower():
        return "DistilBERT"
    if "roberta" in model_name.lower():
        return "RoBERTa-base"
    return model_name.split("/")[-1]


def summary_lookup(summary: Dict[str, object]) -> Dict[Tuple[str, str], Dict[str, object]]:

    return {
        (str(item["model"]), str(item["method"])): item
        for item in summary["summaries"]
    }


def write_solution_figures(output_dir: Path, summary: Dict[str, object]) -> None:

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping figure generation.")
        return

    lookup = summary_lookup(summary)
    models = [str(model) for model in summary["models"]]
    preferred_methods = [method for method in ["baseline", "pbce"] if method in summary["methods"]]
    if not preferred_methods:
        print("No baseline/PBCE methods found; skipping figure generation.")
        return

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    colors = {"baseline": "#1f77b4", "pbce": "#d62728", "sliding_window": "#2ca02c"}
    markers = {"baseline": "o", "pbce": "s", "sliding_window": "^"}
    labels = {"baseline": "Single-pass", "pbce": "PBCE", "sliding_window": "Sliding window"}

    fig, axes = plt.subplots(1, len(models), figsize=(6.8, 2.9), sharey=True)
    if len(models) == 1:
        axes = [axes]

    for axis, model_name in zip(axes, models):
        for method in preferred_methods:
            item = lookup.get((model_name, method))
            if item is None:
                continue
            rows = item["results_by_quintile"]
            quintiles = [int(row["quintile"]) for row in rows]
            f1_values = [float(row["mean_f1"]) for row in rows]
            axis.plot(
                quintiles,
                f1_values,
                marker=markers.get(method, "o"),
                linewidth=2,
                color=colors.get(method),
                label=labels.get(method, method),
            )
        axis.set_title(short_model_name(model_name), fontsize=10, fontweight="bold")
        axis.set_xlabel("Answer position quintile")
        axis.set_xticks([1, 2, 3, 4, 5])
        axis.grid(True, alpha=0.3)

    axes[0].set_ylabel("Token F1")
    axes[0].set_ylim(0.55, 0.84)
    axes[-1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2, fontsize=8)
    fig.suptitle("Token F1 Across Answer-Position Quintiles", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figure_dir / "f1_by_position.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    x_labels = [short_model_name(model) for model in models]
    baseline_ece = [
        float(lookup[(model, "baseline")]["overall_ece"])
        if (model, "baseline") in lookup
        else 0.0
        for model in models
    ]
    pbce_ece = [
        float(lookup[(model, "pbce")]["overall_ece"])
        if (model, "pbce") in lookup
        else 0.0
        for model in models
    ]

    fig, axis = plt.subplots(figsize=(4.6, 3.0))
    positions = list(range(len(models)))
    width = 0.34
    axis.bar(
        [pos - width / 2 for pos in positions],
        baseline_ece,
        width,
        label="Single-pass",
        color=colors["baseline"],
    )
    axis.bar(
        [pos + width / 2 for pos in positions],
        pbce_ece,
        width,
        label="PBCE",
        color=colors["pbce"],
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(x_labels)
    axis.set_ylabel("Expected Calibration Error")
    axis.set_ylim(0, max(baseline_ece + pbce_ece + [0.3]) * 1.12)
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=2, fontsize=8)
    axis.set_title("Calibration Error by Method", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figure_dir / "ece_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figures to: {figure_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a position-balanced solution for long-document QA."
    )
    parser.add_argument("--source", choices=["demo", "local", "squad"], default="demo")
    parser.add_argument("--input-file", type=Path, default=None)
    parser.add_argument("--squad-loader", choices=["auto", "official-json"], default="auto")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument(
        "--methods",
        default="baseline,sliding_window,pbce",
        help="Comma-separated methods: baseline, sliding_window, pbce",
    )
    parser.add_argument("--max-examples", type=int, default=25)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    parser.add_argument("--ensemble-views", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("solution_results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source == "demo":
        examples = load_demo_examples()
    elif args.source == "local":
        if args.input_file is None:
            raise SystemExit("--input-file is required with --source local")
        examples = load_local_jsonl(args.input_file)
    else:
        examples = load_squad_examples(
            max_examples=args.max_examples,
            seed=args.seed,
            prefer_official_json=(args.squad_loader == "official-json"),
        )

    model_names = [model.strip() for model in args.models.split(",") if model.strip()]
    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    detail_path, summary_path = run_solution_experiment(
        examples=examples,
        model_names=model_names,
        methods=methods,
        max_examples=args.max_examples,
        target_tokens=args.target_tokens,
        seed=args.seed,
        ensemble_views=args.ensemble_views,
        output_dir=args.output_dir,
    )
    print("Solution experiment complete.")
    print(f"Detailed results: {detail_path}")
    print(f"Summary results:  {summary_path}")


if __name__ == "__main__":
    main()
