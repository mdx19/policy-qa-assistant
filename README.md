<h1 align="center">Policy Q&A Assistant</h1>

<p align="center">
Answers health insurance questions from policy documents, with the document and page behind every answer.
</p>

<p align="center">
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
<img alt="No dependencies" src="https://img.shields.io/badge/dependencies-none-2ea44f">
<img alt="Gemma via Ollama" src="https://img.shields.io/badge/LLM-Gemma%20via%20Ollama-000000">
<img alt="Runs offline on CPU" src="https://img.shields.io/badge/runs-local%20%7C%20CPU-555555">
</p>

```mermaid
flowchart LR
    Q["Question"] --> R["Routing + desk rules<br/>(product, edition, regulation)"]
    R --> S["BM25 search<br/>top 5 passages"]
    S --> M["Gemma<br/>1 call"]
    M --> V{"Quote found<br/>in a passage?"}
    V -- yes --> A["Answer + page citation"]
    V -- no --> N["Not enough information"]
```

## Quick start

```powershell
pip install -r requirements.txt          # nothing to install: standard library only
$env:LLM_BASE_URL = "http://localhost:11434"
$env:LLM_MODEL = "gemma3:4b"
python run.py --corpus ./corpus --questions ./questions.jsonl --out ./answers.jsonl --trace ./trace.jsonl
```

## Results

Built and tested with `gemma3:4b`, checked with `gemma3:1b` (Ollama, Windows, Python 3.12.10, laptop with 8 GB RAM and a GTX 1650).

| Question set | gemma3:4b | gemma3:1b |
|---|:---:|:---:|
| 6 practice questions | **5 / 6** | 1 / 6 |
| 5 rule questions I wrote (`questions_rules.jsonl`) | **5 / 5** | 3 / 5 |
| Time per question (one model call each) | 20 to 25 s | 6 to 8 s |

## Main choices

| Choice | Why |
|---|---|
| **Chunks never cross a page** (800 characters, 150 overlap) | Every passage has exactly one page number to cite. Words broken by PDF extraction ("Modifi cation") are repaired on load. |
| **Routing by product name** | A named product limits the search to that product plus the IRDAI documents. With no product, only the IRDAI documents are searched. |
| **Desk rules in code** (`src/policy_rules.py`) | Small models are weak at date logic. Python reads the dates, picks the edition from the UIN's financial year, decides whether the regulation applies, and tells the model the result. |
| **BM25 keyword search, no dependencies** | I also built hybrid search with `nomic-embed-text` (`RETRIEVAL_MODE=hybrid`). Both found all 6 reference pages, but keyword search ranked the answering sentence higher and needs no extra model. |
| **Checked quote** | The reply is forced into a fixed JSON shape. An answer is kept only if its quote is found in a retrieved passage; otherwise the system says the documents do not contain enough information. |

## Assumptions

- A renewal counts only if the question mentions one.
- A date inside the financial year in which a newer edition was filed cannot be decided from the UIN, so both editions are searched.
- Regulation effective dates are set in code: 1 April 2024 (Gazette p. 21) and 29 May 2024 (Master Circular p. 4).

## Limitations and what I would improve

- **Tables:** flattened table text is misread (practice question p01 picks the wrong column). I would extract tables as rows.
- **Quote check:** it proves the cited page contains the quoted words, not that the model read them correctly. I would add a second checking pass.
- **Very small models:** `gemma3:1b` often quotes a nearby wrong sentence. It does better on rule questions because the dates are worked out in code.
- **Fixed patterns:** unusual product or date wording is missed, and a question naming two products searches only one.
- **Evaluation:** tuned on 11 questions only. I would build a larger test set first.

**Time spent:** about 3.5 hours.