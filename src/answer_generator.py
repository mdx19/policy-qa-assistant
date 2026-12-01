"""Answer questions from retrieved passages. An answer is kept only if its quote is verified."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

from src.llm import LLMError, generate
from src.policy_rules import RuleResult, apply_rules
from src.retriever import BM25Index, build_index, detect_product, load_questions

TOP_K = 5
POLICY_K = 3            # when a regulation applies: this many policy passages, the rest from IRDAI
MIN_QUOTE_CHARS = 20   # shorter quotes are too easy to match by accident
MIN_SHARED_WORDS = 6   # a nearly-exact quote must share at least this many words in a row with a passage
NO_ANSWER = "The provided documents do not contain enough information to answer this question."
PLACEHOLDER_ANSWERS = {"", "answer", "...", "your answer", "the answer", "yes or no"}
WORD = re.compile(r"[a-z0-9%+]+")

# The exact shape of the reply. Ollama forces the model to fill in all four keys.
# "found" comes first so the model decides whether the passages answer the question
# before it starts copying a quote.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "quote": {"type": "string"},
        "passage": {"type": "integer"},
        "answer": {"type": "string"},
    },
    "required": ["found", "quote", "passage", "answer"],
}

PROMPT_TEMPLATE = """You answer questions for a health insurance advisory desk, using only the passages below.

Work in this order:
1. Decide whether any passage states the answer to the question. Passages on a related topic do not count.
2. If one does, copy the sentence or table row that states the answer, word for word. This is your quote.
3. Write a short answer that says only what the quote says.

Read carefully: words such as "either", "only", "up to", "not" and "except" change the answer.
Some passages are tables written out as plain text: the values in a row are in the same order as the column headings.

Return a JSON object with exactly these four keys, in this order:
- "found": true if a passage states the answer, otherwise false.
- "quote": the text you copied word for word from one passage.
- "passage": the number of the passage the quote comes from.
- "answer": a short answer based on the quote.
If no passage states the answer, return {{"found": false, "quote": "", "passage": 0, "answer": "NOT_FOUND"}}.

Example, for format only (the content is unrelated to the real question):
Passages:
[1] (document: Example.pdf, page 3) Room rent is covered up to 2% of the sum insured per day.
Question: What is the room rent limit?
JSON: {{"found": true, "quote": "Room rent is covered up to 2% of the sum insured per day.", "passage": 1, "answer": "Room rent is covered up to 2% of the sum insured per day."}}

Now answer the real question.
Passages:
{passages}

{context}Question: {question}
JSON:"""


def normalize(text: str) -> str:
    """Make two strings comparable: fix ligatures, unify punctuation, lowercase, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    for old, new in {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                     "\u2013": "-", "\u2014": "-", "\u00a0": " "}.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def format_passages(results) -> str:
    blocks = []
    for i, (_, chunk) in enumerate(results, start=1):
        # Join the broken lines of the PDF text so sentences read normally.
        text = " ".join(chunk.text.split())
        kind = "IRDAI regulation" if chunk.doc.startswith("IRDAI_") else "policy wording"
        blocks.append(f"[{i}] ({kind}; document: {chunk.doc}, page {chunk.page})\n{text}")
    return "\n\n".join(blocks)


def format_context(rules: RuleResult) -> str:
    """The desk-rule facts, as a short block placed just before the question."""
    if not rules.notes:
        return ""
    lines = "\n".join(f"- {note}" for note in rules.notes)
    return f"Facts about this customer, worked out from the dates in the question:\n{lines}\n\n"


def retrieve(index, question: str, rules: RuleResult):
    """Search the documents the desk rules allow. Returns (score, chunk) pairs, best first."""
    if rules.product_docs and rules.regulation_docs:
        # A regulation applies to this customer: show the policy wording and the regulation side by side.
        policy = index.search(question, top_k=POLICY_K, allowed_docs=set(rules.product_docs))
        regulation = index.search(question, top_k=TOP_K - len(policy), allowed_docs=set(rules.regulation_docs))
        return policy + regulation
    # Otherwise: the product's documents, plus the IRDAI documents unless the rules excluded them.
    # With no product named, this is the IRDAI documents alone.
    allowed = set(rules.product_docs) | set(rules.other_irdai_docs)
    return index.search(question, top_k=TOP_K, allowed_docs=allowed)


def extract_json(raw: str) -> dict | None:
    """Pull the first JSON object out of the model's reply, or return None."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def longest_shared_run(quote_words: list[str], passage_words: list[str]) -> int:
    """Length of the longest run of consecutive words that appears in both lists."""
    best = 0
    previous = [0] * (len(passage_words) + 1)
    for qw in quote_words:
        current = [0] * (len(passage_words) + 1)
        for j, pw in enumerate(passage_words, start=1):
            if qw == pw:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def find_quote(quote: str, results, preferred: int | None) -> tuple[int, str] | None:
    """Return (passage number, how it matched) for a quote, or None if no passage supports it.

    "exact": the whole quote appears in a passage.
    "partial": the model changed the quote slightly, but a run of at least MIN_SHARED_WORDS
    consecutive words, covering at least half of the quote, appears in a passage.
    """
    q = normalize(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return None
    order = list(range(1, len(results) + 1))
    if preferred in order:  # check the passage the model named first
        order.remove(preferred)
        order.insert(0, preferred)

    passages = {n: normalize(results[n - 1][1].text) for n in order}
    for n in order:
        if q in passages[n]:
            return n, "exact"

    q_words = WORD.findall(q)
    best_n, best_run = None, 0
    for n in order:
        run = longest_shared_run(q_words, WORD.findall(passages[n]))
        if run > best_run:
            best_n, best_run = n, run
    if best_n is not None and best_run >= MIN_SHARED_WORDS and best_run * 2 >= len(q_words):
        return best_n, "partial"
    return None


def supporting_passages(quote: str, results, preferred: int | None) -> list[tuple[int, str]]:
    """Return every passage that supports the quote, as (passage number, match type).

    The first entry is the best match. If the quote was found exactly, any other retrieved
    passage containing the same words is added too. That is how one sentence that appears
    in both editions of a product ends up cited from both documents.
    """
    first = find_quote(quote, results, preferred)
    if first is None:
        return []
    found = [first]
    if first[1] == "exact":
        q = normalize(quote)
        for n in range(1, len(results) + 1):
            if n != first[0] and q in normalize(results[n - 1][1].text):
                found.append((n, "exact"))
    return found


def answer_question(question: dict, index: BM25Index) -> tuple[dict, dict]:
    """Return (answer_record, trace_record) for one question. Never raises."""
    qid = question["id"]
    text = question["question"]

    product = detect_product(text)
    product_docs = [d for d in index.doc_names if product and d.startswith(product)]
    irdai_docs = [d for d in index.doc_names if d.startswith("IRDAI_")]
    rules = apply_rules(text, product_docs, irdai_docs)
    results = retrieve(index, text, rules)

    trace = {
        "id": qid,
        "passages": [
            {"doc": c.doc, "page": c.page, "text": c.text, "score": round(score, 2)}
            for score, c in results
        ],
        "rules": {
            "searched": sorted(set(rules.product_docs) | set(rules.regulation_docs) | set(rules.other_irdai_docs)),
            "regulation_applies": bool(rules.regulation_docs),
            "notes": rules.notes,
        },
    }

    def refuse(reason: str):
        trace["verified"] = False
        trace["reason"] = reason
        return {"id": qid, "answer": NO_ANSWER, "citations": []}, trace

    if not results:
        return refuse("no passages retrieved")

    prompt = PROMPT_TEMPLATE.format(
        passages=format_passages(results), context=format_context(rules), question=text)
    try:
        raw = generate(prompt, schema=ANSWER_SCHEMA)
    except LLMError as exc:
        trace["verified"] = False
        trace["reason"] = f"model error: {exc}"
        return {"id": qid, "answer": f"Error: {exc}", "citations": []}, trace
    except Exception as exc:  # keep the batch running whatever goes wrong
        trace["verified"] = False
        trace["reason"] = f"unexpected error: {exc}"
        return {"id": qid, "answer": f"Error while answering: {exc}", "citations": []}, trace

    trace["raw_model_output"] = raw
    data = extract_json(raw)
    if data is None:
        return refuse("model reply was not valid JSON")

    answer = str(data.get("answer", "")).strip()
    # A very small model sometimes keeps writing after the answer should have ended.
    # Anything after a stray closing of the JSON is not part of the answer.
    answer = answer.split('"}')[0].strip()
    quote = str(data.get("quote", "")).strip()
    try:
        named = int(data.get("passage", 0))
    except (TypeError, ValueError):
        named = None

    if data.get("found") is False or "not_found" in normalize(answer).replace(" ", "_"):
        return refuse("model said the passages do not answer the question")

    supported = supporting_passages(quote, results, named)
    if not supported:
        return refuse("the quote could not be verified in the retrieved passages")

    if normalize(answer) in PLACEHOLDER_ANSWERS:
        if supported[0][1] != "exact":
            return refuse("model gave no answer")
        answer = quote  # a verified quote with no answer text: the quote is the answer

    citations, seen = [], set()
    for n, _ in supported:
        chunk = results[n - 1][1]
        key = (chunk.doc, chunk.page)
        if key not in seen:
            seen.add(key)
            citations.append({"doc": chunk.doc, "page": chunk.page})

    trace["verified"] = True
    trace["quotes"] = [{"passage": n, "quote": quote, "match": kind} for n, kind in supported]
    return {"id": qid, "answer": answer, "citations": citations}, trace


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # so ₹ and Hindi print correctly on Windows

    index = build_index(Path("corpus"))
    questions = load_questions(Path("questions_practice.jsonl"))
    print(f"Search mode: {'keyword' if index.vectors is None else 'hybrid'}\n")

    for q in questions:
        answer_rec, trace = answer_question(q, index)
        print(f"{q['id']}: {q['question']}")
        print(f"  answer:    {answer_rec['answer']}")
        print(f"  verified:  {trace.get('verified')}  ({trace.get('reason', 'quote matched')})")
        for c in answer_rec["citations"]:
            print(f"  citation:  {c['doc'][:55]}  p{c['page']}")
        pages = ", ".join(f"{p['doc'][:12]} p{p['page']}" for p in trace["passages"])
        print(f"  passages:  {pages}")
        print(f"  raw reply: {' '.join(str(trace.get('raw_model_output', '(none)')).split())}")
        print()