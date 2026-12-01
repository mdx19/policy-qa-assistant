"""Retrieval: BM25 keyword search, optionally fused with local embedding search (via Ollama).

Keyword search is the default. Set the environment variable RETRIEVAL_MODE=hybrid to add embeddings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from src.text_chunker import Chunk, chunk_corpus
from src.document_loader import load_corpus
from src.llm import LLMError, get_settings
from src.policy_rules import without_history

# Common English words that carry no meaning for search.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "i", "if", "in", "is", "it", "my", "of", "on",
    "or", "the", "to", "what", "which", "who", "will", "with", "would", "should",
    "there", "this", "that", "these", "any", "me", "about", "when", "than",
}

TOKEN = re.compile(r"[a-z0-9]+")
PHRASE_BONUS = 5.0

# Names in a question that identify one product. The value is the start of that product's file names.
PRODUCT_PATTERNS = [
    (r"star super star|superstar|super star", "StarHealth_SuperStar"),
    # (?-i:Assure) matches only with a capital A, so the verb "assure" is not taken for the product.
    (r"star health assure|star assure|\b(?-i:Assure)\b", "StarHealth_Assure"),
    (r"niva ?bupa|\bre ?assure(?: ?2\.0)?", "NivaBupa_ReAssure2.0"),
    (r"care supreme|carehealth|care health", "CareHealth_CareSupreme"),
    (r"godigit|go digit|\bdigit\b|\bsupreme care\b", "GoDigit_SupremeCare"),
    (r"hdfc(?: ergo)?|(?:my[: ]?)?optima(?: secure)?", "HDFCERGO_myOptimaSecure"),
]
# Used only when no product is named: an insurer with more than one product in the corpus.
INSURER_PATTERNS = [
    (r"\bstar(?: health)?\b", "StarHealth_"),
]

# Embedding settings. nomic-embed-text expects these prefixes for best results.
EMBED_MODEL = "nomic-embed-text"
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
EMBED_BATCH = 32
RRF_K = 60  # standard constant for reciprocal rank fusion
CACHE_PATH = Path(".cache/embeddings.json")
PULL_TIMEOUT = 1800  # seconds allowed for a one-time model download


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def raw_tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def query_phrases(text: str) -> set[tuple[str, str]]:
    toks = raw_tokens(text)
    return {(a, b) for a, b in zip(toks, toks[1:]) if a not in STOPWORDS and b not in STOPWORDS}


def _longest_match(question: str, patterns: list[tuple[str, str]]) -> str | None:
    best_len, best_key = 0, None
    for pattern, key in patterns:
        for m in re.finditer(pattern, question, flags=re.IGNORECASE):
            if len(m.group(0)) > best_len:
                best_len, best_key = len(m.group(0)), key
    return best_key


def detect_product(question: str) -> str | None:
    """Return the file-name prefix of the product (or insurer) named in the question, if any."""
    return _longest_match(question, PRODUCT_PATTERNS) or _longest_match(question, INSURER_PATTERNS)


def allowed_docs_for(question: str, all_docs: list[str]) -> set[str]:
    """Choose which documents to search.

    Product named: that product's documents plus the IRDAI regulations.
    No product named: the IRDAI regulations only, because a general question
    ("how long is the free look period?") is a question about the rules.
    """
    key = detect_product(question)
    return {d for d in all_docs if d.startswith("IRDAI_") or (key and d.startswith(key))}


def keyword_query(question: str) -> str:
    """Remove product names, dates and purchase/renewal words before keyword search.

    The product name has already done its job (choosing the documents). Left in, it
    matches the header printed on every page of that product and pushes the real answer
    down. Dates and words like "renewed" are used by the desk rules, not by the search.
    """
    stripped = without_history(question)
    for pattern, _ in PRODUCT_PATTERNS + INSURER_PATTERNS:
        stripped = re.sub(pattern, " ", stripped, flags=re.IGNORECASE)
    return stripped if tokenize(stripped) else question


class BM25Index:
    """Keyword ranking over chunks (unchanged from before)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        self.pairs = [set(zip(toks, toks[1:])) for toks in (raw_tokens(c.text) for c in chunks)]
        df: Counter = Counter()
        for tc in self.term_counts:
            df.update(tc.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - count + 0.5) / (count + 0.5)) for t, count in df.items()}

    def search(self, query: str, top_k: int = 5, allowed_docs: set[str] | None = None):
        query_terms = set(tokenize(query))
        phrases = query_phrases(query)
        scored: list[tuple[float, int]] = []
        for i, counts in enumerate(self.term_counts):
            if allowed_docs is not None and self.chunks[i].doc not in allowed_docs:
                continue
            length = self.lengths[i]
            score = 0.0
            for term in query_terms:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                norm = freq + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                score += self.idf[term] * freq * (self.k1 + 1) / norm
            if score > 0:
                score += PHRASE_BONUS * len(phrases & self.pairs[i])
                scored.append((score, i))
        scored.sort(reverse=True)
        return [(score, self.chunks[i]) for score, i in scored[:top_k]]


def _unit(vector: list[float]) -> list[float]:
    """Scale a vector to length 1, so a dot product equals cosine similarity."""
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def embed_texts(texts: list[str], base_url: str, model: str) -> list[list[float]]:
    """Ask Ollama for embedding vectors, in small batches."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        body = json.dumps({"model": model, "input": batch}).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # must come before URLError, its parent class
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(
                f"Embedding request failed (HTTP {exc.code}): {detail}. "
                f"Did you run: ollama pull {model}?"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Cannot reach Ollama at {base_url} for embeddings: {exc.reason}") from exc
        except (OSError, json.JSONDecodeError) as exc:  # e.g. a timeout while reading the reply
            raise LLMError(f"Embedding request failed: {exc}") from exc

        batch_vectors = payload.get("embeddings") or []
        if len(batch_vectors) != len(batch):
            raise LLMError("Embedding server returned an unexpected number of vectors")
        vectors.extend(batch_vectors)
    return vectors


def load_or_embed_chunks(chunks: list[Chunk], base_url: str, model: str) -> list[list[float]]:
    """Return one unit vector per chunk, using the cache where the text has not changed."""
    cache: dict = {}
    if CACHE_PATH.exists():
        try:
            cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache = {}

    hashes = {}
    to_embed = []
    for c in chunks:
        h = hashlib.sha1((model + DOC_PREFIX + c.text).encode("utf-8")).hexdigest()
        hashes[c.chunk_id] = h
        entry = cache.get(c.chunk_id)
        if not entry or entry.get("h") != h:
            to_embed.append(c)

    if to_embed:
        print(f"Embedding {len(to_embed)} chunks with {model} "
              f"(first run only; this can take a few minutes)...", flush=True)
        vectors = embed_texts([DOC_PREFIX + c.text for c in to_embed], base_url, model)
        for c, v in zip(to_embed, vectors):
            cache[c.chunk_id] = {"h": hashes[c.chunk_id], "v": _unit(v)}
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    return [cache[c.chunk_id]["v"] for c in chunks]


def pull_model(base_url: str, model: str) -> None:
    """Ask Ollama to download a model. Used once, if the embedding model is not installed."""
    body = json.dumps({"model": model, "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/pull",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=PULL_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:  # URLError and HTTPError are kinds of OSError
        raise LLMError(f"Could not download {model}: {exc}") from exc
    if payload.get("status") != "success":
        raise LLMError(f"Could not download {model}: {payload}")


def embed_chunks_or_none(chunks: list[Chunk], base_url: str, model: str) -> list[list[float]] | None:
    """Return chunk vectors, downloading the embedding model if needed. None means keyword-only."""
    try:
        return load_or_embed_chunks(chunks, base_url, model)
    except LLMError as exc:
        print(f"Embeddings not available yet ({exc})", flush=True)
        print(f"Trying to download {model} through Ollama...", flush=True)
    try:
        pull_model(base_url, model)
        return load_or_embed_chunks(chunks, base_url, model)
    except LLMError as exc:
        print(f"WARNING: {exc}", flush=True)
        print("WARNING: continuing with keyword search only.", flush=True)
        return None


class HybridIndex:
    """Keyword ranking, fused with embedding ranking (reciprocal rank fusion) when vectors are given."""

    def __init__(self, chunks: list[Chunk], vectors: list[list[float]] | None, base_url: str, model: str):
        self.chunks = chunks
        self.vectors = vectors
        self.base_url = base_url
        self.model = model
        self.doc_names = sorted({c.doc for c in chunks})
        self.bm25 = BM25Index(chunks)
        self._row = {c.chunk_id: i for i, c in enumerate(chunks)}

    def search(self, query: str, top_k: int = 5, allowed_docs: set[str] | None = None):
        """Return up to top_k (score, chunk) pairs, best first.

        Scores are fused rank values scaled by 1000 for readability; higher is better.
        (In keyword-only mode they are BM25 scores instead.)
        """
        n = len(self.chunks)
        allowed_idx = [i for i, c in enumerate(self.chunks)
                       if allowed_docs is None or c.doc in allowed_docs]

        # 1. Keyword ranking: chunks with at least one matching word, best first.
        keyword_hits = self.bm25.search(keyword_query(query), top_k=n, allowed_docs=allowed_docs)
        keyword_rank = [self._row[c.chunk_id] for _, c in keyword_hits]

        # 2. Meaning ranking: every allowed chunk, closest in meaning first.
        #    If embeddings are unavailable, answer from the keyword ranking alone.
        if self.vectors is None:
            return keyword_hits[:top_k]
        try:
            query_vector = _unit(embed_texts([QUERY_PREFIX + query], self.base_url, self.model)[0])
        except LLMError:
            return keyword_hits[:top_k]
        similarities = sorted(
            ((sum(a * b for a, b in zip(query_vector, self.vectors[i])), i) for i in allowed_idx),
            reverse=True,
        )
        meaning_rank = [i for _, i in similarities]

        # 3. Fuse: a chunk scores well if it ranks high in either list.
        fused: dict[int, float] = {}
        for ranking in (keyword_rank, meaning_rank):
            for rank, i in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1000.0 / (RRF_K + rank)

        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(score, self.chunks[i]) for i, score in best]


def retrieval_mode() -> str:
    """Return "keyword" (the default) or "hybrid", from the RETRIEVAL_MODE environment variable."""
    wanted = os.environ.get("RETRIEVAL_MODE", "keyword").strip().lower()
    return "hybrid" if wanted == "hybrid" else "keyword"


def build_index(corpus_dir: Path) -> HybridIndex:
    """Load and chunk the corpus and build the index. Embeddings are computed only in hybrid mode."""
    base_url, _ = get_settings()
    chunks = chunk_corpus(load_corpus(corpus_dir))
    vectors = None
    if retrieval_mode() == "hybrid":
        vectors = embed_chunks_or_none(chunks, base_url, EMBED_MODEL)
    return HybridIndex(chunks, vectors, base_url, EMBED_MODEL)


def load_questions(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


if __name__ == "__main__":
    index = build_index(Path("corpus"))
    mode = "keyword-only" if index.vectors is None else "hybrid (keyword + embeddings)"
    print(f"Indexed {len(index.chunks)} chunks. Search mode: {mode}\n")

    questions = load_questions(Path("questions_practice.jsonl"))
    found_total = 0
    reference_total = 0

    for q in questions:
        allowed = allowed_docs_for(q["question"], index.doc_names)
        routed = f"{len(allowed)} documents"
        results = index.search(q["question"], top_k=5, allowed_docs=allowed)

        print(f"{q['id']}: {q['question']}")
        print(f"    searched: {routed}")
        for score, c in results[:3]:
            print(f"    {score:6.2f}  {c.doc[:50]}  p{c.page}")

        for src in q.get("sources", []):
            reference_total += 1
            found = any(c.doc == src["doc"] and c.page == src["page"] for _, c in results)
            found_total += found
            status = "FOUND in top 5" if found else "MISSED"
            print(f"  reference p{src['page']} in {src['doc'][:40]}: {status}")
        print()

    print(f"Reference pages found in top 5: {found_total}/{reference_total}")