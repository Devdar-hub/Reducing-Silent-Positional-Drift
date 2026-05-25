

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_MODELS = [
    "distilbert-base-cased-distilled-squad",
    "deepset/roberta-base-squad2",
]
DEFAULT_TARGET_TOKENS = 950
DEFAULT_SEED = 770
SQUAD_VALIDATION_URL = (
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
)


@dataclass(frozen=True)
class QAExample:
    

    qid: str
    question: str
    context: str
    answer: str


@dataclass(frozen=True)
class BuiltContext:
    

    context: str
    answer_sentence: str
    answer_sentence_index: int
    total_sentences: int
    target_quintile: int


def split_sentences(text: str) -> List[str]:


    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def normalize_answer(text: str) -> str:


    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
   

    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
   

    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    gold_counts: Dict[str, int] = {}
    for token in gold_tokens:
        gold_counts[token] = gold_counts.get(token, 0) + 1

    overlap = 0
    for token in pred_tokens:
        if gold_counts.get(token, 0) > 0:
            overlap += 1
            gold_counts[token] -= 1

    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def find_answer_sentence(context: str, answer: str) -> Optional[str]:
    

    answer_norm = normalize_answer(answer)
    for sentence in split_sentences(context):
        if answer.lower() in sentence.lower():
            return sentence
        if answer_norm and answer_norm in normalize_answer(sentence):
            return sentence
    return None


def quintile_index(quintile: int, total_sentences: int) -> int:
    

    if quintile < 1 or quintile > 5:
        raise ValueError("quintile must be between 1 and 5")
    if total_sentences < 5:
        raise ValueError("total_sentences must be at least 5")

    start = math.floor((quintile - 1) * total_sentences / 5)
    end = math.floor(quintile * total_sentences / 5) - 1
    return max(0, min(total_sentences - 1, (start + end) // 2))


def word_count(text: str) -> int:
    

    return len(text.split())


def expected_calibration_error(
    rows: Sequence[Dict[str, object]],
    bins: int = 10,
) -> float:
    

    if not rows:
        return 0.0

    ece = 0.0
    n = len(rows)
    for bin_id in range(bins):
        lower = bin_id / bins
        upper = (bin_id + 1) / bins
        if bin_id == bins - 1:
            group = [
                row
                for row in rows
                if lower <= float(row["model_score"]) <= upper
            ]
        else:
            group = [
                row
                for row in rows
                if lower <= float(row["model_score"]) < upper
            ]
        if not group:
            continue
        avg_confidence = statistics.mean(float(row["model_score"]) for row in group)
        avg_accuracy = statistics.mean(float(row["exact_match"]) for row in group)
        ece += (len(group) / n) * abs(avg_confidence - avg_accuracy)
    return ece


def position_bias_score(mean_f1_values: Sequence[float]) -> float:
    

    values = [float(value) for value in mean_f1_values if value is not None]
    if not values or statistics.mean(values) == 0:
        return 0.0
    return statistics.pvariance(values) / statistics.mean(values)


def predicted_answer_quintile(answer_start: int, context: str) -> Optional[int]:
    

    if answer_start < 0:
        return None
    context_length = max(1, len(context))
    relative_position = min(0.999999, max(0.0, answer_start / context_length))
    return int(relative_position * 5) + 1


def build_context_for_quintile(
    answer_sentence: str,
    distractor_sentences: Sequence[str],
    quintile: int,
    total_sentences: Optional[int] = None,
) -> BuiltContext:
    

    if total_sentences is None:
        total_sentences = len(distractor_sentences) + 1
    required_distractors = max(0, total_sentences - 1)

    insert_at = quintile_index(quintile, total_sentences)
    selected_distractors = list(distractor_sentences[:required_distractors])
    sentences = selected_distractors[:insert_at]
    sentences.append(answer_sentence)
    sentences.extend(selected_distractors[insert_at:])

    return BuiltContext(
        context=" ".join(sentences),
        answer_sentence=answer_sentence,
        answer_sentence_index=insert_at,
        total_sentences=total_sentences,
        target_quintile=quintile,
    )


def load_demo_examples() -> List[QAExample]:
    

    return [
        QAExample(
            qid="demo_1",
            question="Which planet is known as the Red Planet?",
            answer="Mars",
            context=(
                "Mercury is the closest planet to the Sun. Venus has a thick "
                "atmosphere and high surface temperatures. Mars is known as "
                "the Red Planet because of iron oxide on its surface. Jupiter "
                "is the largest planet in the Solar System."
            ),
        ),
        QAExample(
            qid="demo_2",
            question="Who developed the theory of general relativity?",
            answer="Albert Einstein",
            context=(
                "Isaac Newton described classical gravity in the seventeenth "
                "century. Albert Einstein developed the theory of general "
                "relativity in the early twentieth century. Marie Curie worked "
                "on radioactivity. Ada Lovelace wrote notes on computation."
            ),
        ),
        QAExample(
            qid="demo_3",
            question="What gas do plants absorb during photosynthesis?",
            answer="carbon dioxide",
            context=(
                "Photosynthesis allows plants to produce glucose using light. "
                "Plants absorb carbon dioxide during photosynthesis and release "
                "oxygen. Chlorophyll helps capture light energy. Roots absorb "
                "water and minerals from the soil."
            ),
        ),
    ]


def load_local_jsonl(path: Path) -> List[QAExample]:
    

    examples: List[QAExample] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = {"question", "context", "answer"} - set(record)
            if missing:
                raise ValueError(f"Line {line_number} is missing fields: {sorted(missing)}")
            examples.append(
                QAExample(
                    qid=str(record.get("id", f"local_{line_number}")),
                    question=str(record["question"]),
                    context=str(record["context"]),
                    answer=str(record["answer"]),
                )
            )
    return examples


def parse_squad_json_records(data: Dict[str, object]) -> List[QAExample]:
    

    examples: List[QAExample] = []
    for article in data.get("data", []):
        for paragraph in article.get("paragraphs", []):
            context = str(paragraph.get("context", ""))
            for qa in paragraph.get("qas", []):
                answers = qa.get("answers", [])
                if not answers:
                    continue
                examples.append(
                    QAExample(
                        qid=str(qa.get("id", f"squad_{len(examples)}")),
                        question=str(qa.get("question", "")),
                        context=context,
                        answer=str(answers[0].get("text", "")),
                    )
                )
    return examples


def load_squad_from_official_json(max_examples: int, seed: int) -> List[QAExample]:
    

    cache_dir = Path(__file__).resolve().parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "squad_dev_v1.1.json"

    if not cache_path.exists():
        print("Downloading official SQuAD v1.1 validation JSON...")
        urllib.request.urlretrieve(SQUAD_VALIDATION_URL, cache_path)

    with cache_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    examples = parse_squad_json_records(data)
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    return [examples[index] for index in indices[:max_examples]]


def load_squad_examples(
    max_examples: int,
    seed: int,
    prefer_official_json: bool = False,
) -> List[QAExample]:
    

    if prefer_official_json:
        return load_squad_from_official_json(max_examples=max_examples, seed=seed)

    try:
        from datasets import DownloadMode, load_dataset
    except ImportError:
        print("Hugging Face datasets is not installed. Falling back to official SQuAD JSON.")
        return load_squad_from_official_json(max_examples=max_examples, seed=seed)

    try:
        dataset = load_dataset("squad", split="validation")
    except Exception as first_error:
        print("Could not load SQuAD from the existing Hugging Face cache.")
        print(f"Original error: {type(first_error).__name__}: {first_error}")
        print("Retrying with a fresh Hugging Face download...")
        try:
            dataset = load_dataset(
                "squad",
                split="validation",
                download_mode=DownloadMode.FORCE_REDOWNLOAD,
            )
        except Exception as second_error:
            print("Fresh Hugging Face download also failed.")
            print(f"Second error: {type(second_error).__name__}: {second_error}")
            print("Falling back to the official SQuAD JSON file.")
            return load_squad_from_official_json(max_examples=max_examples, seed=seed)

    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)

    examples: List[QAExample] = []
    for index in indices:
        row = dataset[index]
        answers = row.get("answers", {})
        answer_list = answers.get("text", [])
        if not answer_list:
            continue
        examples.append(
            QAExample(
                qid=str(row["id"]),
                question=str(row["question"]),
                context=str(row["context"]),
                answer=str(answer_list[0]),
            )
        )
        if len(examples) >= max_examples:
            break
    return examples


def collect_global_distractors(examples: Sequence[QAExample]) -> List[str]:
    

    distractors: List[str] = []
    for example in examples:
        answer_sentence = find_answer_sentence(example.context, example.answer)
        for sentence in split_sentences(example.context):
            if answer_sentence and sentence == answer_sentence:
                continue
            if normalize_answer(example.answer) in normalize_answer(sentence):
                continue
            if len(sentence.split()) >= 4:
                distractors.append(sentence)
    return distractors


def distractors_for_example(
    example: QAExample,
    answer_sentence: str,
    global_distractors: Sequence[str],
    rng: random.Random,
    target_tokens: int,
) -> List[str]:
    
    local = [
        sentence
        for sentence in split_sentences(example.context)
        if sentence != answer_sentence
        and normalize_answer(example.answer) not in normalize_answer(sentence)
        and len(sentence.split()) >= 4
    ]

    global_pool = [
        sentence
        for sentence in global_distractors
        if normalize_answer(example.answer) not in normalize_answer(sentence)
        and sentence not in local
    ]
    rng.shuffle(global_pool)

    distractors: List[str] = []
    current_tokens = word_count(answer_sentence)
    for sentence in local + global_pool:
        distractors.append(sentence)
        current_tokens += word_count(sentence)
        if current_tokens >= target_tokens:
            break

    if current_tokens < target_tokens:
        filler = [
            "This supporting sentence provides neutral background information.",
            "The passage includes additional details that are not the answer.",
            "Another sentence is included to keep the context length stable.",
            "This line acts as a distractor for the question answering model.",
        ]
        filler_index = 0
        while current_tokens < target_tokens:
            sentence = filler[filler_index % len(filler)]
            distractors.append(sentence)
            current_tokens += word_count(sentence)
            filler_index += 1

    return distractors


def make_qa_pipeline(model_name: str):
    

    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError("Install dependencies first: pip install -r requirements.txt") from exc

    device = 0 if torch.cuda.is_available() else -1
    if device == 0:
        print(f"Loading {model_name} on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"Loading {model_name} on CPU")

    return pipeline(
        "question-answering",
        model=model_name,
        tokenizer=model_name,
        device=device,
    )


def run_experiment(
    examples: Sequence[QAExample],
    output_dir: Path,
    model_names: Sequence[str],
    max_examples: int,
    target_tokens: int,
    seed: int,
) -> Tuple[Path, Path]:
    

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    global_distractors = collect_global_distractors(examples)

    rows: List[Dict[str, object]] = []
    prepared_examples: List[Tuple[QAExample, str, List[str]]] = []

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
        prepared_examples.append((example, answer_sentence, distractors))
        if len(prepared_examples) >= max_examples:
            break

    for model_name in model_names:
        qa_pipeline = make_qa_pipeline(model_name)
        for example, answer_sentence, distractors in prepared_examples:
            for quintile in range(1, 6):
                built = build_context_for_quintile(
                    answer_sentence=answer_sentence,
                    distractor_sentences=distractors,
                    quintile=quintile,
                    total_sentences=len(distractors) + 1,
                )

                started = time.perf_counter()
                prediction = qa_pipeline(question=example.question, context=built.context)
                latency_ms = (time.perf_counter() - started) * 1000

                predicted_text = str(prediction.get("answer", ""))
                answer_start = int(prediction.get("start", -1))
                rows.append(
                    {
                        "model": model_name,
                        "id": example.qid,
                        "target_quintile": quintile,
                        "answer_sentence_index": built.answer_sentence_index,
                        "total_sentences": built.total_sentences,
                        "context_tokens": word_count(built.context),
                        "question": example.question,
                        "gold_answer": example.answer,
                        "prediction": predicted_text,
                        "model_score": float(prediction.get("score", 0.0)),
                        "exact_match": exact_match(predicted_text, example.answer),
                        "f1": token_f1(predicted_text, example.answer),
                        "predicted_answer_start": answer_start,
                        "predicted_answer_quintile": predicted_answer_quintile(
                            answer_start, built.context
                        ),
                        "latency_ms": round(latency_ms, 3),
                        "context": built.context,
                    }
                )

    if not rows:
        raise RuntimeError("No usable examples found. Check that answers appear in the contexts.")

    detail_path = output_dir / "quintile_detailed_results.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_results(rows, model_names, target_tokens, seed)
    summary_path = output_dir / "quintile_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    write_markdown_summary(output_dir / "quintile_summary.md", summary)
    try_write_plot(output_dir / "quintile_f1_plot.png", summary)
    return detail_path, summary_path


def summarize_results(
    rows: Sequence[Dict[str, object]],
    model_names: Sequence[str],
    target_tokens: int,
    seed: int,
) -> Dict[str, object]:
    

    model_summaries = []
    for model_name in model_names:
        model_rows = [row for row in rows if row["model"] == model_name]
        by_quintile: Dict[int, List[Dict[str, object]]] = {q: [] for q in range(1, 6)}
        for row in model_rows:
            by_quintile[int(row["target_quintile"])].append(row)

        quintile_summary = []
        mean_f1_values = []
        for quintile, group in by_quintile.items():
            mean_f1 = statistics.mean(float(row["f1"]) for row in group) if group else 0.0
            mean_f1_values.append(mean_f1)
            quintile_summary.append(
                {
                    "quintile": quintile,
                    "n": len(group),
                    "mean_exact_match": round(
                        statistics.mean(float(row["exact_match"]) for row in group), 4
                    )
                    if group
                    else 0.0,
                    "mean_f1": round(mean_f1, 4),
                    "ece": round(expected_calibration_error(group), 4),
                    "mean_model_confidence": round(
                        statistics.mean(float(row["model_score"]) for row in group), 4
                    )
                    if group
                    else 0.0,
                    "mean_latency_ms": round(
                        statistics.mean(float(row["latency_ms"]) for row in group), 3
                    )
                    if group
                    else 0.0,
                    "mean_context_tokens": round(
                        statistics.mean(float(row["context_tokens"]) for row in group), 1
                    )
                    if group
                    else 0.0,
                }
            )
        model_summaries.append(
            {
                "model": model_name,
                "position_bias_score": round(position_bias_score(mean_f1_values), 4),
                "results_by_quintile": quintile_summary,
            }
        )

    return {
        "models": list(model_names),
        "seed": seed,
        "target_context_tokens": target_tokens,
        "total_predictions": len(rows),
        "unique_questions": len({str(row["id"]) for row in rows}),
        "quintile_method": (
            "The answer sentence is inserted near the middle of each 20% section "
            "of an approximately fixed-length context; distractor order is kept constant."
        ),
        "model_summaries": model_summaries,
    }


def write_markdown_summary(path: Path, summary: Dict[str, object]) -> None:
    

    lines = [
        "# Answer Position Quintile Experiment Summary",
        "",
        f"Models: `{', '.join(summary['models'])}`",
        f"Random seed: `{summary['seed']}`",
        f"Target context length: approximately `{summary['target_context_tokens']}` tokens",
        f"Total model predictions: `{summary['total_predictions']}`",
        f"Unique questions: `{summary['unique_questions']}`",
        "",
    ]

    for model_summary in summary["model_summaries"]:
        lines.extend(
            [
                "",
                f"## {model_summary['model']}",
                "",
                f"Position Bias Score: `{model_summary['position_bias_score']}`",
                "",
                "| Target quintile | N | Mean EM | Mean F1 | ECE | Mean confidence | Mean latency ms |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in model_summary["results_by_quintile"]:
            lines.append(
                "| {quintile} | {n} | {mean_exact_match:.4f} | {mean_f1:.4f} | "
                "{ece:.4f} | {mean_model_confidence:.4f} | {mean_latency_ms:.3f} |".format(
                    **row
                )
            )

    lines.extend(
        [
            "",
            "## How to Read This",
            "",
            "Each question was evaluated five times. In each version, the same answer "
            "sentence was moved to a different quintile of the context while the "
            "question and distractor sentences stayed the same. If performance drops "
            "in later quintiles, that suggests the model is more reliable when the "
            "answer appears earlier in the passage.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def try_write_plot(path: Path, summary: Dict[str, object]) -> None:
    

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plt.figure(figsize=(7, 4))
    for model_summary in summary["model_summaries"]:
        rows = model_summary["results_by_quintile"]
        quintiles = [row["quintile"] for row in rows]
        f1_scores = [row["mean_f1"] for row in rows]
        plt.plot(quintiles, f1_scores, marker="o", linewidth=2, label=model_summary["model"])
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 1.05)
    plt.xlabel("Answer sentence quintile")
    plt.ylabel("Mean F1")
    plt.title("QA Performance by Answer Position")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an answer-position quintile experiment for extractive QA."
    )
    parser.add_argument(
        "--source",
        choices=["demo", "local", "squad"],
        default="demo",
        help="Dataset source. Use demo for a quick smoke test.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Shortcut for --source demo.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="Path to local JSONL data when --source local is used.",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated Hugging Face QA model names.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=25,
        help="Maximum number of usable questions to evaluate.",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=DEFAULT_TARGET_TOKENS,
        help="Approximate number of tokens in each generated context.",
    )
    parser.add_argument(
        "--squad-loader",
        choices=["auto", "hf", "official-json"],
        default="auto",
        help=(
            "How to load SQuAD. auto tries Hugging Face then official JSON; "
            "official-json bypasses the Hugging Face cache."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible distractor sampling.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory where CSV/JSON/Markdown results are saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        args.source = "demo"

    if args.source == "demo":
        examples = load_demo_examples()
    elif args.source == "local":
        if args.input_file is None:
            raise SystemExit("--input-file is required when --source local is used.")
        examples = load_local_jsonl(args.input_file)
    else:
        if args.squad_loader == "official-json":
            examples = load_squad_examples(
                max_examples=args.max_examples,
                seed=args.seed,
                prefer_official_json=True,
            )
        else:
            examples = load_squad_examples(
                max_examples=args.max_examples,
                seed=args.seed,
                prefer_official_json=False,
            )

    model_names = [model.strip() for model in args.models.split(",") if model.strip()]
    detail_path, summary_path = run_experiment(
        examples=examples,
        output_dir=args.output_dir,
        model_names=model_names,
        max_examples=args.max_examples,
        target_tokens=args.target_tokens,
        seed=args.seed,
    )

    print("Experiment complete.")
    print(f"Detailed results: {detail_path}")
    print(f"Summary results:  {summary_path}")


if __name__ == "__main__":
    main()
