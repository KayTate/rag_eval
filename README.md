# RAG Evaluation Pipeline with MLflow

Track, compare, and iterate on LLM system quality as MLflow experiments

---

## Overview

This project builds a RAG (Retrieval-Augmented Generation) evaluation framework that tracks pipeline quality as MLflow experiments — the same way you'd track hyperparameters in classic ML, applied to LLM system components.

---

## What It Does

- Embeds a document corpus and retrieves top-k chunks per question using cosine similarity
- Generates answers via an LLM conditioned on retrieved context
- Evaluates each run with MLflow's LLM-as-judge metrics:
  - `answer_correctness` — does the answer match ground truth?
  - `relevance` — is the answer on-topic?
  - `groundedness` — is the answer supported by the retrieved context?
- Compares prompt variants and model configs as named MLflow experiment runs
- Saves per-question results as artifacts for per-row debugging

---

## Project Structure

```text
rag-eval-project/
├── rag_eval.py        # main pipeline + eval runner
├── README.md
└── mlruns/            # created automatically by MLflow
```

---

## Setup & Running

### 1. Install dependencies

```bash
pip install mlflow openai pandas numpy
```

### 2. Set your OpenAI key

```bash
# Bash
export OPENAI_API_KEY=sk-...
# Powershell
$env:OPENAI_API_KEY="sk-..."
```

### 3. Run the MLflow UI

Open a second terminal — this command blocks:

```bash
 python -m mlflow ui
```

### 4. Run the eval

```bash
python rag_eval.py
```

### 5. Open the MLflow UI

```bash
mlflow ui
# → http://127.0.0.1:5000
```

---

## Exploring Results in the MLflow UI

| Where to look | What you'll find |
| --- | --- |
| Experiment view | Compare `concise` vs `detailed` prompt runs side by side on all three metrics |
| Metrics tab | Mean scores for `correctness`, `relevance`, `retrieval_groundedness` per run |
| Artifacts | `eval_results.csv` — per-question scores and the actual generated answers |
| Params tab | All logged params: model, prompt_variant, retriever, top_k, n_questions |

---

## API Cost Estimate

The eval makes LLM calls for both answer generation and LLM-as-judge scoring:

| Step | Calls per run | Cost (gpt-4o-mini) |
| --- | --- | --- |
| Answer generation | 7 (one per question) | ~$0.01 |
| LLM-as-judge (×3 metrics) | 21 (7 questions × 3) | ~$0.03 |
| Two prompt variants total | 56 calls | ~$0.05 total |

Running both prompt variants costs roughly **$0.05**. Well within free-tier limits.

---

## Extending the Project

### Phase 1 — MVP (this repo)

- Two prompt variants (`concise` vs `detailed`) tracked as MLflow runs
- 3 LLM-as-judge metrics logged per run
- Per-question CSV artifact for debugging

### Phase 2 — Retriever comparison

- Add a BM25 retriever alongside cosine similarity
- Log `retriever_type` as a param — now you're doing multi-variable eval
- Identify whether answer quality is bottlenecked by retrieval or generation

### Phase 3 — CI-style regression check

```python
# Fail if correctness drops below 5% of registered baseline
baseline = mlflow.get_run(baseline_run_id).data.metrics["correctness/mean"]
if current_score < baseline * 0.95:
    raise ValueError(f"Quality regression detected: {current_score:.3f} < {baseline:.3f}")
```

This turns the eval script into a quality gate — the foundation of an LLM CI pipeline.

---

## Swapping In Your Own Corpus

Replace the `CORPUS` list in `rag_eval.py` with any plain-text chunks from a domain you'd discuss in interviews. The `EVAL_DATA` list needs matching entries in the format `{"inputs": {"question": ...}, "expectations": {"expected_response": ...}}`.

## Swapping Models

Check models avaible from terminal with Python:

```bash
python -c "from openai import OpenAI; client = OpenAI(); [print(m.id) for m in client.models.list().data]"
```

---

## Key MLflow APIs Used

| API | Purpose |
| --- | --- |
| `mlflow.set_experiment()` | Group all runs under one named experiment |
| `mlflow.start_run()` | Open a run context for logging |
| `mlflow.log_param()` | Log a config value (model name, prompt variant, top_k) |
| `mlflow.log_metric()` | Log a scalar score (called automatically by `mlflow.genai.evaluate()`) |
| `mlflow.log_text()` | Save the prompt template as an artifact |
| `mlflow.log_artifact()` | Attach any file (e.g. eval_results.csv) to a run |
| `mlflow.evaluate()` | Run LLM-as-judge eval and log all metrics automatically |
| `mlflow.genai.scorers` | Built-in judges: Correctness, RelevanceToQuery, RetrievalGroundedness |

---

Phase 1 of 3 · RAG Eval Pipeline · Built with MLflow + OpenAI
