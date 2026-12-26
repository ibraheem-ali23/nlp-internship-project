# NLP & Applied Machine Learning — Internship Project Portfolio

A collection of four self-contained NLP/ML projects, ranging from a classic
text-classification baseline to industry-level agentic systems (RAG search,
Text-to-SQL). Every task is a standalone, runnable module with its own
`main.py`, sample data, and (where applicable) a Streamlit UI.

```
nlp-internship-project/
├── task1_sentiment_analysis/       # Level 1 — Sentiment classification
├── task6_qa_transformers/          # Level 3 — Extractive QA with transformers
├── task8_rag_talent_search/        # Industry — RAG talent search engine
├── task10_text_to_sql_agent/       # Industry — Autonomous Text-to-SQL agent
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
git clone https://github.com/ibraheem-ali23/nlp-internship-project.git
cd nlp-internship-project
python -m venv venv && source venv/bin/activate      # optional but recommended
pip install -r requirements.txt
```

Each task can be run independently from inside its own folder — see the
per-task sections below. Tasks 8 and 10 use an LLM (OpenAI by default) for
their "industry level" reasoning steps; **both also work out of the box
without an API key**, falling back to transparent, clearly-labeled
mock/extractive logic so you can verify the full pipeline immediately.

To enable full LLM functionality:

```bash
export OPENAI_API_KEY="sk-..."
# or, for Gemini support in Task 8:
export GOOGLE_API_KEY="..."
```

---

## Task 1 — Sentiment Analysis on Product Reviews *(Level 1)*

**Folder:** `task1_sentiment_analysis/`

Binary sentiment classifier trained on product reviews.

- **Preprocessing:** lowercasing, URL/HTML stripping, punctuation removal,
  stopword removal, lemmatization (`preprocessing.py`).
- **Vectorization:** TF-IDF (uni+bi-grams).
- **Model:** Logistic Regression.
- **Bonus 1:** Naive Bayes trained side-by-side for an accuracy comparison.
- **Bonus 2:** Bar charts of the most frequent words in positive vs.
  negative reviews (`visualize.py`, saved to `outputs/`).

```bash
cd task1_sentiment_analysis
python main.py                    # quick run on the bundled 220-row sample dataset
python main.py --full             # use the real IMDb dataset (needs `datasets` + internet)
python main.py --top-n 20         # change how many top words to visualize
```

Outputs: trained models in `models/`, word-frequency charts in `outputs/`.

> The bundled sample dataset is intentionally small and template-generated
> so the project runs immediately with zero downloads. Use `--full` to train
> on the real IMDb corpus for a realistic accuracy benchmark.

---

## Task 6 — Question Answering with Transformers *(Level 3)*

**Folder:** `task6_qa_transformers/`

Extractive QA system built on HuggingFace `transformers` pipelines.

- **Core:** `qa_system.py` wraps any SQuAD-fine-tuned checkpoint
  (BERT, DistilBERT, RoBERTa, ALBERT) behind one simple `.answer()` call.
- **Evaluation:** `evaluate.py` implements the official SQuAD **Exact Match**
  and **F1** metrics from scratch, run against `data/sample_qa.json`.
- **Bonus 1:** `--compare` mode benchmarks BERT vs. RoBERTa vs. ALBERT vs.
  DistilBERT on the same questions.
- **Bonus 2:** `streamlit_app.py` — paste a passage + question in a browser
  UI and see the extracted answer and confidence score.

```bash
cd task6_qa_transformers
python main.py                                   # evaluate default model (DistilBERT)
python main.py --model deepset/roberta-base-squad2
python main.py --compare                         # BONUS: compare 4 base architectures
python main.py --context "..." --question "..."  # ad-hoc single question
streamlit run streamlit_app.py                    # BONUS UI
```

---

## Task 8 — RAG-Powered Talent Search Engine *(Industry Level)*

**Folder:** `task8_rag_talent_search/`

Semantic resume search engine: embed → retrieve → LLM-evaluate.

- **Vector DB:** FAISS, embedded locally with
  `sentence-transformers/all-MiniLM-L6-v2` (no API key needed for indexing).
- **LLM-Based Evaluation (required constraint):** the top-3 retrieved
  resumes are passed to an LLM (OpenAI `gpt-4o-mini` by default, Gemini
  optional) which writes a grounded, evidence-based explanation of each
  candidate's fit for the query.
- **Bonus 1 — Bias Check:** `bias_check.py` flags when a result set is
  dominated by a single heuristic name-based group or a single university,
  clearly labeled as an unverified, illustrative signal (**not** a real
  demographic classifier — see the module docstring for the full
  disclaimer).
- **Bonus 2 — Chat UI:** `streamlit_app.py` lets a recruiter chat with the
  resume database and see retrieved candidates, the LLM explanation, and
  the bias-check report inline.

```bash
cd task8_rag_talent_search
python main.py --build-index                                 # build the FAISS index
python main.py --query "Who has RAG and LangChain experience?"
streamlit run streamlit_app.py                                 # BONUS chat UI
```

Six sample resumes are bundled in `data/sample_resumes/` — drop in your own
`.txt` resumes and re-run `--build-index` to search your own dataset.

> Without `OPENAI_API_KEY` / `GOOGLE_API_KEY` set, `explain_fit()` falls back
> to a transparent, similarity-score-based summary instead of an LLM-written
> one, so retrieval + bias-check still run end-to-end for a quick demo.

---

## Task 10 — Autonomous "Text-to-SQL" Agent *(Industry Level)*

**Folder:** `task10_text_to_sql_agent/`

NL → SQL → execute → summarize, with real self-correction and hard
read-only enforcement.

- **Mock DB:** `database.py` creates and seeds a small SQLite "company" DB
  (`employees`, `departments`, `sales`) on first run.
- **Self-Correction Logic (required constraint):** if the generated SQL
  fails, the actual database error message is fed back to the LLM, which
  rewrites the query — verified to actually converge (e.g. a mistyped
  `salray` column gets corrected to `salary` and the query succeeds on
  retry), up to `--max-retries` attempts, without ever crashing.
- **Bonus 1 — Chart Tool:** `chart_tool.py` renders bar/line charts from
  query results instead of (or alongside) a text summary.
- **Bonus 2 — Read-Only Permissions:** enforced at **two layers**: a
  keyword/statement-type check, *and* the SQLite connection itself is opened
  in native `mode=ro` URI mode, so even a write statement that slipped past
  the check is rejected by SQLite at the OS/driver level — verified with a
  direct `DELETE` attempt in testing.

```bash
cd task10_text_to_sql_agent
python main.py --question "What is the total salary per department?" --chart
python main.py --interactive                     # interactive query loop
```

> Without `OPENAI_API_KEY` set, the agent uses a small deterministic
> pattern-matcher instead of a real LLM (including a deliberately "buggy"
> query pattern used purely to demonstrate the self-correction loop), so the
> full execution/retry/read-only pipeline is testable with zero setup.

---

## Notes for Reviewers / Recruiters

- Every task was executed and verified locally during development (dataset
  loading, training, retrieval, self-correction, and read-only enforcement
  were all exercised with real runs, not just written and assumed to work).
- LLM-dependent steps (Tasks 8 & 10) are designed to **degrade gracefully**
  rather than crash when no API key is present, so the architecture and
  control flow can be inspected and demoed without any paid API usage.
- The bias-check feature in Task 8 is explicitly scoped as an illustrative,
  heuristic pattern-detector, not a validated fairness/demographic
  classifier — see its module docstring for the full disclaimer. Treat it as
  a conversation-starter for auditing retrieval systems, not a compliance
  tool.

## License

This project is provided for educational/internship-portfolio purposes.
