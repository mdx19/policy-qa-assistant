Policy Q&A Assistant

Answers health insurance questions from the supplied policy documents and cites the document and page behind each answer. Runs locally with the Python 3.12 standard library only (no packages to install) and a model served by Ollama. Run it with the three steps in the assignment; run.py reads LLM_BASE_URL and LLM_MODEL.

Model

Built and tested with gemma3:4b, and checked with gemma3:1b, on Ollama (Windows, Python 3.12.10, laptop with 8 GB RAM and a GTX 1650).

Main choices
Pages stay intact. Text is split at the page markers, then into 800-character chunks (150 overlap) that never cross a page, so every passage has one page number. Words broken by PDF extraction ("Modifi cation") are repaired on load.
Routing. A product named in the question limits the search to that product plus the IRDAI documents. With no product named, only the IRDAI documents are searched.
Desk rules in code, not in the model (src/policy_rules.py). Dates in the question decide the edition (financial year in the UIN) and whether the regulation applies (a renewal after it took effect). The model is told the result.
BM25 keyword search, written without dependencies. I also built hybrid search with nomic-embed-text (RETRIEVAL_MODE=hybrid). Both found all 6 reference pages, but keyword search ranked the answering sentence higher and needs no extra model, so it is the default.
One model call per question, with a checked quote. The reply is forced into a fixed JSON shape. An answer is kept only if its quote is found in a retrieved passage; the citation is that passage's page. Otherwise the system says the documents do not contain enough information.
Results
Question set	gemma3:4b	gemma3:1b
6 practice questions	5 / 6	1 / 6
5 rule questions I wrote (questions_rules.jsonl)	5 / 5	3 / 5

One model call per question: about 20 to 25 seconds with gemma3:4b, about 6 to 8 seconds with gemma3:1b, on my laptop. Building the index takes under a second.

Assumptions
A renewal counts only if the question mentions one.
A date inside the financial year in which a newer edition was filed cannot be decided from the UIN, so both editions are searched.
Regulation effective dates are set in code: 1 April 2024 (Regulations, Gazette p. 21) and 29 May 2024 (Master Circular, p. 4).
Limitations and what I would improve
Tables. Flattened table text is misread: practice question p01 picks the wrong sum-insured column. I would extract tables as rows.
Quote check. It proves the cited page contains the quoted words, not that the model read them correctly. I would add a second checking pass.
Very small models. gemma3:1b often quotes a nearby but wrong sentence and answers where it should decline. It does better on the rule questions because the dates are worked out in code.
Fixed patterns. Product and date detection miss unusual wording, and a question naming two products searches only one.
Evaluation. Tuned on 11 questions only. I would build a larger test set first.
Time spent

About 3.5 hours.