"""
RAG Evaluation Pipeline with MLflow
Phase 1: Compare two prompt variants across a small eval dataset.
 
Usage:
    python rag_eval.py
"""

import os
import mlflow
import pandas as pd
import numpy as np
from mlflow.genai.scorers import Correctness, RelevanceToQuery, RetrievalGroundedness
from mlflow.entities import SpanType
from openai import OpenAI


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
LLM_MODEL = "gpt-4o-mini"           # cheap, fast, good enough for eval runs
EMBED_MODEL = "text-embedding-3-small"
OPENAI_KEY_ENV = "OPENAI_API_KEY"
EXPERIMENT_NAME = "rag-prompt-comparison-5"
 
client = OpenAI(api_key=os.environ[OPENAI_KEY_ENV])


# ---------------------------------------------------------------------------
# 1. Corpus — currently uses Mlfow documentation snippets, but could be any text data
# ---------------------------------------------------------------------------
CORPUS = [
    "MLflow is an open-source platform for managing the end-to-end machine learning lifecycle. "
    "It includes tracking experiments, packaging code, and deploying models.",
 
    "MLflow Tracking lets you log parameters, metrics, and artifacts for each training run. "
    "You can compare runs in the MLflow UI to find the best model.",
 
    "The MLflow Model Registry is a centralized store for managing model versions. "
    "Models can be in Staging, Production, or Archived states.",
 
    "mlflow.evaluate() is the primary API for evaluating LLM outputs. "
    "It supports built-in metrics like answer_correctness, relevance, and groundedness.",
 
    "MLflow autologging automatically logs parameters and metrics for many ML libraries "
    "including scikit-learn, PyTorch, TensorFlow, and XGBoost.",
 
    "A run in MLflow represents a single execution of your ML code. "
    "Runs are grouped into experiments.",
 
    "MLflow Projects package ML code in a reusable, reproducible format using an MLproject file. "
    "You can run projects locally, on Kubernetes, or on Databricks.",
 
    "Groundedness measures whether an LLM answer is supported by the retrieved context. "
    "An answer that introduces facts not in the context has low groundedness.",
 
    "Retrieval-Augmented Generation (RAG) combines a retrieval step with an LLM generation step. "
    "The retriever fetches relevant documents; the LLM generates an answer conditioned on them.",
 
    "Answer correctness in MLflow eval is scored by an LLM judge comparing the generated answer "
    "to a ground truth reference answer.",
]


# ---------------------------------------------------------------------------
# 2. Eval dataset — questions, ground truth answers, relevant chunk indices
# ---------------------------------------------------------------------------
EVAL_DATA = [
    {
        "inputs": {"question": "What is MLflow used for?"},
        "expectations": {"expected_response": "MLflow is used for managing the end-to-end machine learning lifecycle, "
                                              "including experiment tracking, model packaging, and deployment."},
    },
    {
        "inputs": {"question": "How do you compare runs in MLflow?"},
        "expectations": {"expected_response": "You can compare runs using the MLflow UI, which lets you view and "
                                              "filter logged parameters and metrics across runs."},
    },
    {
        "inputs": {"question": "What states can a model be in inside the MLflow Model Registry?"},
        "expectations": {"expected_response": "A model in the MLflow Model Registry can be in Staging, Production, "
                                              "or Archived states."},
    },
    {
        "inputs": {"question": "What does groundedness measure in LLM evaluation?"},
        "expectations": {"expected_response": "Groundedness measures whether the LLM's answer is supported by the "
                                              "retrieved context, penalizing answers that introduce unsupported facts."},
    },
    {
        "inputs": {"question": "What is a RAG pipeline?"},
        "expectations": {"expected_response": "A RAG pipeline combines a retrieval step that fetches relevant documents "
                                              "with an LLM generation step that produces an answer conditioned on those documents."},
    },
    {
        "inputs": {"question": "What is MLflow autologging?"},
        "expectations": {"expected_response": "MLflow autologging automatically captures parameters and metrics for "
                                              "supported ML libraries without requiring manual log calls."},
    },
    {
        "inputs": {"question": "What does mlflow.evaluate() do?"},
        "expectations": {"expected_response": "mlflow.evaluate() is the primary MLflow API for evaluating LLM outputs. "
                                              "It supports built-in metrics like answer correctness, relevance, and groundedness."},
    },
]


# ---------------------------------------------------------------------------
# 3. Embeddings + retriever (cosine similarity over CORPUS)
# ---------------------------------------------------------------------------
def embed(texts: list[str]) -> np.ndarray:
    """Get dense vectors for a list of texts using OpenAI's embedding API.
    """
    resp = client.embeddings.create(input=texts, model=EMBED_MODEL)
    return np.array([r.embedding for r in resp.data], dtype=np.float32)
 
 
def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between two sets of vectors."""
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a_norm @ b_norm.T
 
 
corpus_embeddings = None
 
 
@mlflow.trace(span_type=SpanType.RETRIEVER)
def retrieve(question: str, top_k: int = 3) -> list[dict]:
    """Retrieve the top-k most relevant corpus chunks for a given question."""
    q_emb = embed([question])
    scores = cosine_sim(q_emb, corpus_embeddings)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [{"page_content": CORPUS[i]} for i in top_indices]


# ---------------------------------------------------------------------------
# 4. Prompt variants — this is what we're comparing
# ---------------------------------------------------------------------------
PROMPTS = {
    "concise": (
        "Answer the question using only the context below. Be concise.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    ),
    "detailed": (
        "You are a helpful assistant. Using ONLY the information in the context below, "
        "provide a thorough answer to the question. If the context does not contain enough "
        "information to answer, say so explicitly.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    ),
}


# ---------------------------------------------------------------------------
# 5. RAG function factory — returns a callable MLflow can use as a model
# ---------------------------------------------------------------------------
def make_rag_fn(prompt_template):
    @mlflow.trace(span_type=SpanType.CHAIN)
    def rag_fn(question: str) -> str:
        context = "\n\n".join(doc["page_content"] for doc in retrieve(question, top_k=3))
        prompt = prompt_template.format(context=context, question=question)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return response.choices[0].message.content.strip()
    return rag_fn

# ---------------------------------------------------------------------------
# 6. Run eval for both prompt variants and log to MLflow
# ---------------------------------------------------------------------------
def run_eval(prompt_name: str, prompt_template: str, eval_data: pd.DataFrame):
    print(f"\nRunning eval: prompt_variant={prompt_name}")
 
    with mlflow.start_run(run_name=f"rag_eval_{prompt_name}"):
        # Log everything that defines this run
        mlflow.log_param("prompt_variant", prompt_name)
        mlflow.log_param("llm_model", LLM_MODEL)
        mlflow.log_param("embed_model", EMBED_MODEL)
        mlflow.log_param("retriever", "cosine_similarity")
        mlflow.log_param("top_k", 3)
        mlflow.log_param("eval_n_questions", len(eval_data))
        mlflow.log_text(prompt_template, "prompt_template.txt")
 
        results = mlflow.genai.evaluate(
            predict_fn=make_rag_fn(prompt_template),
            data=eval_data,
            scorers=[
                Correctness(), RelevanceToQuery(), RetrievalGroundedness(),
            ],
        )
 
        print(f"             correctness : {results.metrics.get('correctness/mean', 'n/a')}")
        print(f"               relevance : {results.metrics.get('relevance_to_query/mean', 'n/a')}")
        print(f"  retrieval_groundedness : {results.metrics.get('retrieval_groundedness/mean', 'n/a')}")
 
        # Save per-question results as an artifact for easy inspection
        results.result_df.to_csv("eval_results.csv", index=False)
        mlflow.log_artifact("eval_results.csv", artifact_path="eval_results")
 
    return results


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Embedding corpus...")
    corpus_embeddings = embed(CORPUS)

    mlflow.set_experiment(EXPERIMENT_NAME)
 
    eval_data = pd.DataFrame(EVAL_DATA)
 
    all_results = {}
    for name, template in PROMPTS.items():
        all_results[name] = run_eval(name, template, eval_data)

    print("\nOpen the MLflow UI to compare runs:")
    print("  mlflow ui")
    print("  → http://127.0.0.1:5000")
