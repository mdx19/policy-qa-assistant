"""Answer every question in a JSONL file from the policy corpus, with page citations.

Usage:
    python run.py --corpus ./corpus --questions ./questions.jsonl --out ./answers.jsonl --trace ./trace.jsonl

The model is read from the environment variables LLM_BASE_URL and LLM_MODEL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.answer_generator import answer_question
from src.llm import get_settings
from src.retriever import build_index

# Keys that are part of the question format itself. Anything else in a question
# object is treated as a description of the customer and added to the question text.
STANDARD_KEYS = {"id", "question", "answer", "sources"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Policy Q&A assistant")
    parser.add_argument("--corpus", required=True, help="folder containing pdf/ and text/")
    parser.add_argument("--questions", required=True, help="JSONL file of questions")
    parser.add_argument("--out", required=True, help="where to write the answers (JSONL)")
    parser.add_argument("--trace", required=True, help="where to write the retrieved passages (JSONL)")
    return parser.parse_args()


def read_questions(path: Path) -> list[dict]:
    """Read one question per line. A line that cannot be used becomes an entry with an "error"."""
    questions: list[dict] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fallback_id = f"line-{line_no}"
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            questions.append({"id": fallback_id, "error": f"line {line_no} is not valid JSON ({exc.msg})"})
            continue
        if not isinstance(item, dict):
            questions.append({"id": fallback_id, "error": f"line {line_no} is not a JSON object"})
            continue
        item.setdefault("id", fallback_id)
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            item["error"] = "the question text is missing"
        questions.append(item)
    return questions


def question_text(item: dict) -> str:
    """Return the question, followed by any extra customer details given as separate fields."""
    text = item["question"].strip()
    details = []
    for key, value in item.items():
        if key in STANDARD_KEYS or key == "error" or value in (None, "", [], {}):
            continue
        shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        details.append(f"{key}: {shown}")
    if details:
        text += " Customer details: " + "; ".join(details) + "."
    return text


def error_records(qid, message: str) -> tuple[dict, dict]:
    """The answer and trace written when a question could not be processed."""
    answer = {"id": qid, "answer": f"Error: {message}", "citations": []}
    trace = {"id": qid, "passages": [], "verified": False, "reason": message}
    return answer, trace


def write_line(handle, record: dict) -> None:
    """Write one JSON object on one line and save it to disk immediately."""
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def main() -> int:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # so the rupee sign and Hindi print on Windows

    base_url, model = get_settings()
    print(f"Model: {model} at {base_url}")

    try:
        questions = read_questions(Path(args.questions))
    except OSError as exc:
        print(f"Cannot read the questions file: {exc}")
        return 1
    print(f"Questions: {len(questions)}")

    # Build the search index once. If that fails, every question gets an answer saying why.
    index, index_error = None, None
    try:
        index = build_index(Path(args.corpus))
        print(f"Indexed {len(index.chunks)} passages. "
              f"Search mode: {'keyword' if index.vectors is None else 'hybrid'}\n")
    except Exception as exc:
        index_error = f"could not load the corpus from {args.corpus}: {exc}"
        print(f"ERROR: {index_error}\n")

    for path in (Path(args.out), Path(args.trace)):
        path.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    failed = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as out_file, \
         open(args.trace, "w", encoding="utf-8", newline="\n") as trace_file:
        for number, item in enumerate(questions, start=1):
            qid = item["id"]
            question_started = time.time()
            try:
                if index_error:
                    answer, trace = error_records(qid, index_error)
                elif "error" in item:
                    answer, trace = error_records(qid, item["error"])
                else:
                    answer, trace = answer_question({"id": qid, "question": question_text(item)}, index)
            except Exception as exc:  # one bad question must not stop the rest
                answer, trace = error_records(qid, f"{type(exc).__name__}: {exc}")

            if answer["answer"].startswith("Error"):
                failed += 1
            write_line(out_file, answer)
            write_line(trace_file, trace)
            seconds = time.time() - question_started
            print(f"[{number}/{len(questions)}] {qid}: {seconds:.1f}s  "
                  f"citations={len(answer['citations'])}  {answer['answer'][:80]}")

    total = time.time() - started
    average = total / len(questions) if questions else 0.0
    print(f"\nDone: {len(questions)} questions in {total:.0f}s ({average:.1f}s each), {failed} with errors.")
    print(f"Answers: {args.out}")
    print(f"Trace:   {args.trace}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
