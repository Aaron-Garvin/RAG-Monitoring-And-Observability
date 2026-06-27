# RAGOps: Production-Grade Monitoring, Observability, and CI Gating for RAG Systems

Most RAG tutorials end with a basic query loop. This project implements the **remaining 70% of production LLM work**: collecting span-level execution traces, tracking API usage token costs, performing automated response evaluations, and running automated regression gating checks in CI/CD pipelines.

---

## 📖 Repository Description (For GitHub)
> "Production-grade terminal tool implementing span-level tracing, token cost tracking, automated quality metrics (Faithfulness, Relevance), and CI/CD regression gating for RAG pipelines."

---

## 🛠️ System Architecture

```text
                  +--------------------------------+
                  |         Developer CLI          |
                  |     (run_cli.py / ci_gate.py)  |
                  +--------------------------------+
                                  |
                                  v
                  +--------------------------------+
                  |        RAG Core Engine         |
                  |       (rag_system.py)          |
                  +--------------------------------+
                     /            |             \
                    /             |              \
                   v              v               v
  +------------------+   +------------------+   +----------------------+
  | Document Index   |   |   Mock / Real    |   |  Quality Evaluator   |
  | (Retrieval/Rerank|   |    LLM Agent     |   | (Faithfulness,       |
  +------------------+   +------------------+   |  Relevance Scores)   |
                                                +----------------------+
                                                            |
                                                            v
                                                +----------------------+
                                                |   SQLite Database    |
                                                |  (observability.db)  |
                                                +----------------------+
```

---

## 📂 Core Component Overview

* **`run_cli.py`**: The interactive terminal client. Generates rich, colored execution tree traces, performance logs, and CI gating summaries directly in the terminal interface.
* **`ci_gate.py`**: Gating logic that processes evaluations over a "Golden Dataset" of test queries, calculates latency percentiles, and exits with a non-zero code if safety metrics regression is detected.
* **`rag_system.py`**: The modular RAG pipeline implementing keyword search retrieval, passage reranking, prompt synthesis, mock LLM generation (with token/cost estimation), and response metric scorers.
* **`tracer.py`**: Tracing context manager backend that persists timing scopes, inputs/outputs, and token costs to a SQLite database (`observability.db`).
* **`requirements.txt`**: Declares package versions (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `rich`).
* **`.gitignore`**: Configured to exclude Python cache directories, IDE configuration folders, and local runtime databases (`observability.db`).

---

## 📊 Observability Metric Specifications

The quality evaluator calculates three critical RAG metrics:

### 1. Faithfulness (Hallucination Detection)
* **What it measures**: Is the answer grounded strictly in the retrieved facts?
* **Calculation**: Checks what percentage of statement terms in the generated response exist in the retrieved document chunks. High score = zero hallucination.

### 2. Context Relevance (Retrieval Precision)
* **What it measures**: Did the retrieval system pick passages that match the user's intent?
* **Calculation**: Measures intersection of query words with the retrieved passages.

### 3. Answer Relevance
* **What it measures**: Does the response directly address the user's query?
* **Calculation**: Measures keyword/concept overlap between the question and the final generated output.

---

## 🚀 Setup and Run Guide

### Installation
Install python dependencies in your environment:
```bash
pip install -r requirements.txt
```

### Running Interactive Queries
Evaluate single query execution paths:
```bash
python run_cli.py query "What is regression gating in CI?" --model gpt-3.5-turbo
```

### Running CI Gating Tests
Run the continuous integration regression suite against safety thresholds:
```bash
python run_cli.py ci --model gpt-3.5-turbo
```

### Simulating Deployment Regressions
Inject artificial delays to check if the gating system halts deployment upon latency violations:
```bash
python run_cli.py ci --model gpt-3.5-turbo --fail-latency
```

---

## ⚙️ Gating Rules
The safety thresholds are stored in `ci_gate.py`:

```python
DEFAULT_THRESHOLDS = {
    "max_p50_latency": 1.2,           # Median latency limit (seconds)
    "max_p95_latency": 1.8,           # Worst-case delay limit (seconds)
    "max_avg_cost": 0.0005,           # Token cost limit per query ($)
    "min_avg_faithfulness": 0.75,     # Groundedness limit (0.0 to 1.0)
    "min_avg_context_relevance": 0.50, # Retrieval precision (0.0 to 1.0)
    "min_avg_answer_relevance": 0.70   # Response relevance (0.0 to 1.0)
}
```

---

## 🗄️ SQLite Database Schema

Trace metrics are written to `observability.db` containing the following schemas:

### Spans Table
Logs individual execution steps:
* `span_id` (TEXT PRIMARY KEY) - Unique trace scope ID
* `trace_id` (TEXT) - Parent trace group identifier
* `parent_span_id` (TEXT) - Parent span reference for nested timelines
* `name` (TEXT) - Span name (e.g. `retrieval`)
* `latency` (REAL) - Execution speed (seconds)
* `inputs` / `outputs` (JSON) - Arguments and results
* `metadata` (JSON) - Token counts, model models, and cost details

### Traces Table
Logs overall request stats:
* `trace_id` (TEXT PRIMARY KEY)
* `name` (TEXT) - Root call description
* `latency` (REAL) - End-to-end processing time
* `cost` (REAL) - Aggregate LLM API token price
* `quality_metrics` (JSON) - Faithfulness, context, and answer relevance scores
