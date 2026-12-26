# NLP & Applied Machine Learning — Internship Project Portfolio

[![tests](https://github.com/ibraheem-ali23/nlp-internship-project/actions/workflows/tests.yml/badge.svg)](https://github.com/ibraheem-ali23/nlp-internship-project/actions/workflows/tests.yml)

A collection of four self-contained NLP/ML projects, ranging from a classic
text-classification baseline to industry-level agentic systems (RAG search,
Text-to-SQL). Every task has its own `main.py`, sample data, and (where
applicable) a Streamlit UI.

**Last updated December 2026**, following the technical feedback report from the
Elevvo Pathways internship. See [Updates After the Internship Review](#updates-after-the-internship-review).

```
nlp-internship-project/
├── task1_sentiment_analysis/       # Level 1 — Sentiment classification
├── task6_qa_transformers/          # Level 3 — Extractive QA with transformers
├── task8_rag_talent_search/        # Industry — RAG talent search engine
├── task10_text_to_sql_agent/       # Industry — Autonomous Text-to-SQL agent
├── shared/llm.py                   # LLM provider settings used by tasks 8 and 10
├── tests/                          # Offline test suite (no API key or model download)
├── requirements.txt                # requirements-dev.txt adds pytest
└── .env.example                    # Template for the optional API keys
```

## Quick Start

```bash
git clone https://github.com/ibraheem-ali23/nlp-internship-project.git
cd nlp-internship-project
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Each task runs from inside its own folder — see the per-task sections below.

Tasks 8 and 10 use an LLM. Copy `.env.example` to `.env` and fill in one key:

| Provider | Variable | Default model |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `gpt-6-luna` |
| Google Gemini | `GOOGLE_API_KEY` | `gemini-3.8-flash` |
| Groq | `GROQ_API_KEY` | `openai/gpt-oss-120b` |

`LLM_MODEL` overrides the default model. Without a key both tasks run in a
**demo mode** that says so in every output; add `--require-llm` to fail instead.

---

## Task 1 — Sentiment Analysis on Product Reviews *(Level 1)*

**Folder:** `task1_sentiment_analysis/`

Binary sentiment classifier trained and evaluated on the real IMDb review corpus.

- **Data:** IMDb with its official 25,000/25,000 train/test split. Repeated
  reviews are removed, and a check fails the run if any review appears on both
  sides of the split.
- **Preprocessing:** lowercasing, URL/HTML stripping, negation handling,
  punctuation and stopword removal, lemmatization (`preprocessing.py`). Negations
  are attached to the word they modify ("didn't work" → `NOT_work`), because
  plain stopword removal would turn "not good" into "good".
- **Vectorization:** TF-IDF (uni+bi-grams), fitted on the training reviews only.
- **Model:** Logistic Regression.
- **Bonus 1:** Naive Bayes trained side-by-side for an accuracy comparison.
- **Bonus 2:** Bar charts of the most frequent words in positive vs.
  negative reviews (`visualize.py`, saved to `outputs/`).

```bash
cd task1_sentiment_analysis
python main.py                    # full IMDb corpus (downloaded once)
python main.py --sample-size 5000 # quicker run on 5,000 + 5,000 IMDb reviews
python main.py --dataset sample   # offline smoke test on the bundled fixture
```

**Results on the IMDb test set** (24,801 reviews after removing
duplicates, 24,781 for training) — saved in
[`results/metrics_imdb.json`](task1_sentiment_analysis/results/metrics_imdb.json):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 89.1% | 89.1% |
| Naive Bayes | 85.9% | 85.9% |

Every run writes a record with the data source, row counts, removed duplicates
and metrics. If IMDb cannot be downloaded the run stops; `--allow-fallback` opts
into the bundled sample, and the record then says so.

> `data/sample_reviews.csv` is a small, template-generated fixture for checking
> that the pipeline runs. Its scores say nothing about real reviews.

---

## Task 6 — Question Answering with Transformers *(Level 3)*

**Folder:** `task6_qa_transformers/`

Extractive QA system built on HuggingFace `transformers`.

- **Core:** `qa_system.py` wraps any SQuAD-fine-tuned checkpoint behind one
  simple `.answer()` call and decodes the answer span from the model's logits.
- **Evaluation:** `evaluate.py` implements the official SQuAD **Exact Match**
  and **F1** metrics from scratch and runs them on the **SQuAD v1.1 validation
  set**. `--limit` draws a fixed random subset, and every report states how many
  examples it covers.
- **Bonus 1:** `--compare` benchmarks four architectures on the same questions.
  All four checkpoints are fine-tuned on **SQuAD 2.0**, so the comparison is not
  distorted by different training data. Because SQuAD 2.0 models can also
  decline to answer, that ability is scored separately on unanswerable questions.
- **Bonus 2:** `streamlit_app.py` — paste a passage + question in a browser
  UI and see the extracted answer and confidence score.

```bash
cd task6_qa_transformers
python main.py                                          # quick check on 5 bundled questions
python main.py --dataset squad                          # SQuAD v1.1 validation (10,570 questions)
python main.py --compare --dataset squad --limit 500    # BONUS: compare 4 architectures
python main.py --compare --dataset squad2 --limit 500   # ... including unanswerable questions
python main.py --context "..." --question "..."         # ad-hoc single question
streamlit run streamlit_app.py                          # BONUS UI
```

<img src="docs/images/task6_qa_app.png" alt="The question answering app extracts Lake Nasser from a passage about the Aswan High Dam" width="560">

**Results on SQuAD v1.1** — default model
(`distilbert/distilbert-base-cased-distilled-squad`), all 10,570 validation
questions: **Exact Match 79.6, F1 87.0**.

**Architecture comparison** — the same 500 random questions from each dataset
(259 of the 500 SQuAD 2.0 questions have no answer):

| Model (fine-tuned on SQuAD 2.0) | v1.1 EM | v1.1 F1 | v2.0 F1 | v2.0 no-answer accuracy |
|---|---|---|---|---|
| BERT | 76.8 | 85.8 | 74.9 | 78.0 |
| DistilBERT | 78.0 | 86.5 | 70.4 | 66.0 |
| RoBERTa | 84.4 | 90.2 | 83.2 | 81.5 |
| ALBERT | 80.4 | 89.5 | 81.1 | 80.7 |

With 500 questions, differences of a few points between models are within
sampling error. The result files are in
[`results/`](task6_qa_transformers/results/).

---

## Task 8 — RAG-Powered Talent Search Engine *(Industry Level)*

**Folder:** `task8_rag_talent_search/`

Semantic resume search engine: embed → retrieve → LLM-evaluate.

- **Vector DB:** FAISS, embedded locally with
  `sentence-transformers/all-MiniLM-L6-v2` (no API key needed for indexing). The
  index rebuilds itself when a resume changes.
- **Retrieval:** the search fetches a wide pool of chunks, groups them by resume
  and ranks each resume by its best chunk, so the top 3 are always three
  different candidates, however long a single resume is.
- **LLM-Based Evaluation (required constraint):** an LLM rates each candidate
  and must support its explanation with quotes from the resume. Every quote is
  checked against the retrieved text; quotes that do not appear there are
  reported as unverified.
- **Bonus 1 — Representation check:** `bias_check.py` flags a result set that is
  dominated by one university, current employer or seniority level. It uses only
  facts stated in the resumes, never infers personal traits from names, and is
  **not** a demographic or fairness audit.
- **Bonus 2 — Chat UI:** `streamlit_app.py` lets a recruiter chat with the
  resume database. The active evaluation mode is always visible.

```bash
cd task8_rag_talent_search
python main.py --query "Who has RAG and LangChain experience?"
python main.py --query "..." --provider groq --require-llm
streamlit run streamlit_app.py                                 # BONUS chat UI
```

<img src="docs/images/task8_talent_search.png" alt="The talent search chat rates three candidates and quotes their resumes" width="640">

**Example LLM run** (`gemini-3.5-flash-lite`, query "Who has RAG and LangChain experience?"), saved in
[`results/example_gemini.json`](task8_rag_talent_search/results/example_gemini.json).
All 8 quotes were found in the resumes:

| Candidate | Title | Fit |
|---|---|---|
| Aisha Al-Farsi | Machine Learning Researcher | strong |
| Priya Sharma | Data Scientist / NLP Specialist | strong |
| Marcus Webb | Frontend Developer | weak |

Six sample resumes are bundled in `data/sample_resumes/` — drop in your own
`.txt` resumes to search your own dataset.

> Without an API key the output is labelled `demo_fallback`: retrieval and the
> representation check run, but candidates are listed as `not_evaluated`.

---

## Task 10 — Autonomous "Text-to-SQL" Agent *(Industry Level)*

**Folder:** `task10_text_to_sql_agent/`

NL → SQL → execute → answer, built as a **LangChain** agent with one tool,
`run_sql`.

- **Mock e-commerce DB:** `database.py` creates a SQLite database with
  `customers`, `products`, `orders` and `order_items` (15 customers, 12 products,
  120 orders over 2024–2025). It is generated from a fixed seed, so answers are
  reproducible.
- **Self-Correction Logic (required constraint):** a database error is returned
  to the model together with the current schema, and the model rewrites the query,
  up to `--max-retries` failed attempts.
- **Bonus 1 — Chart Tool:** `chart_tool.py` renders bar/line charts from
  query results alongside the text answer.
- **Bonus 2 — Read-Only Permissions:** enforced at **two layers**: a statement
  check that accepts a single `SELECT`, *and* a SQLite connection opened in
  native `mode=ro`, which rejects writes even if one slipped past the check.
- **Benchmark:** `benchmark.py` runs 12 questions (joins, grouping, date filters,
  aggregations) and compares the returned rows with hand-written reference queries.
  `--stale-schema` puts outdated column names in the prompt, so most
  questions can only be answered by correcting the first query.

```bash
cd task10_text_to_sql_agent
python main.py --question "What is the total revenue per category?" --chart
python main.py --question "What was the monthly revenue in 2025?" --chart --chart-type line
python main.py --interactive                     # interactive query loop
python benchmark.py                              # needs an API key
python benchmark.py --stale-schema --delay 16    # self-correction; --delay suits low rate limits
```

Chart drawn by the agent for "What was the monthly revenue in 2025?":

<img src="docs/images/task10_monthly_revenue.png" alt="Line chart of monthly revenue in 2025" width="640">

**Benchmark results** (`gemini-3.5-flash-lite`), saved in
[`results/`](task10_text_to_sql_agent/results/):

| Prompt | Correct answers | Of these, after self-correction |
|---|---|---|
| Current schema | 12/12 | 0 |
| Outdated column names | 12/12 | 9 |

Twelve questions on a four-table database are a check that the agent works, not a
measure of Text-to-SQL accuracy in general.

> Without an API key the same agent runs on a small offline model that knows six
> example questions, one of them misspelled on purpose to show the
> self-correction loop. Any other question gets a clear "unsupported" answer.

---

## Updates After the Internship Review

The Elevvo Pathways technical feedback report listed ten findings on the first
version of this repository. All ten were addressed in December 2026:

| Task | Priority | Finding | What changed |
|---|---|---|---|
| 1 | High | Trained on a small template-generated sample by default | Trains and tests on the IMDb corpus, removes repeated reviews and checks that none is on both sides of the split |
| 1 | Medium | Stopword removal deleted negations | Negations are kept and attached to the next word (`NOT_good`) |
| 6 | Medium | Evaluated on five examples only | Evaluated on all 10,570 SQuAD v1.1 validation questions |
| 6 | Low | Comparison mixed SQuAD 1.1 and 2.0 checkpoints | All four checkpoints are trained on SQuAD 2.0; unanswerable questions are scored separately |
| 8 | Medium | The top 3 could repeat one candidate | Chunks are grouped by resume, so the top 3 are different candidates |
| 8 | Medium | LLM evaluation depended on an API key | The active mode is always shown, `--require-llm` enforces it, and quotes are checked against the resume |
| 8 | Low | Bias check claimed more than it did, and guessed groups from names | Covers university, employer and seniority, using only facts stated in the resume |
| 10 | Medium | No LangChain or CrewAI | The agent is built on LangChain |
| 10 | Medium | The database was not an e-commerce one | New schema with customers, products, orders and order items |
| 10 | Low | Unknown questions got unrelated rows without a key | They get a clear "unsupported" answer; 12 benchmark questions were run with a real LLM |

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite needs no API key, model or dataset (only two NLTK word lists). It covers the
negation handling, the train/test overlap check, the SQuAD metrics, distinct
candidate retrieval, the evidence check, the read-only guard and the full agent
loop (driven by a scripted model). It also runs on every push through GitHub
Actions.

## License

This project is provided for educational/internship-portfolio purposes.
