import sys
import time
import numpy as np
import json
import uuid
import argparse
from typing import Dict, Any, List
from rag_system import RAGSystem
from tracer import get_db_connection

# Golden Dataset of queries
GOLDEN_DATASET = [
    "What is tracing and why is it useful in production AI?",
    "How are p50 and p95 latencies calculated and why do they matter?",
    "What metrics are used to measure RAG quality?",
    "How does LLM token cost tracking work?",
    "What is regression gating in CI?"
]

DEFAULT_THRESHOLDS = {
    "max_p50_latency": 1.2,          # seconds
    "max_p95_latency": 1.8,          # seconds
    "max_avg_cost": 0.0005,          # dollars (gpt-4o mockup costs are small)
    "min_avg_faithfulness": 0.75,    # score 0 to 1
    "min_avg_context_relevance": 0.50, # score 0 to 1
    "min_avg_answer_relevance": 0.70  # score 0 to 1
}

def calculate_percentile(data: List[float], percentile: float) -> float:
    if not data:
        return 0.0
    return float(np.percentile(data, percentile))

def run_evaluation(model_name: str = "gpt-4o", inject_latency_fail: bool = False, inject_quality_fail: bool = False) -> Dict[str, Any]:
    print(f"Starting CI Evaluation Run on model '{model_name}'...")
    rag = RAGSystem(model_name=model_name)
    
    latencies = []
    costs = []
    faithfulness_scores = []
    context_relevance_scores = []
    answer_relevance_scores = []
    
    query_results = []
    
    for i, query in enumerate(GOLDEN_DATASET):
        print(f"[{i+1}/{len(GOLDEN_DATASET)}] Query: '{query}'")
        
        start_time = time.time()
        # Inject intentional artificial latency/quality faults for testing failure states
        if inject_latency_fail:
            time.sleep(1.5)  # Add huge delay to guarantee p50/p95 latency threshold breach
            
        res = rag.query(query)
        end_time = time.time()
        
        latency = end_time - start_time
        metrics = res["metrics"]
        cost = res["tokens"]["cost"]
        
        # Inject quality fault (override scores to fail)
        if inject_quality_fail:
            metrics["faithfulness"] = round(metrics["faithfulness"] * 0.4, 2)
            metrics["context_relevance"] = round(metrics["context_relevance"] * 0.4, 2)
            metrics["answer_relevance"] = round(metrics["answer_relevance"] * 0.4, 2)
            
        latencies.append(latency)
        costs.append(cost)
        faithfulness_scores.append(metrics["faithfulness"])
        context_relevance_scores.append(metrics["context_relevance"])
        answer_relevance_scores.append(metrics["answer_relevance"])
        
        query_results.append({
            "query": query,
            "answer": res["answer"],
            "latency": latency,
            "cost": cost,
            "metrics": metrics
        })
        
    p50_lat = round(calculate_percentile(latencies, 50), 3)
    p95_lat = round(calculate_percentile(latencies, 95), 3)
    avg_cost = round(float(np.mean(costs)), 6)
    avg_faithfulness = round(float(np.mean(faithfulness_scores)), 2)
    avg_context_relevance = round(float(np.mean(context_relevance_scores)), 2)
    avg_answer_relevance = round(float(np.mean(answer_relevance_scores)), 2)
    
    return {
        "p50_latency": p50_lat,
        "p95_latency": p95_lat,
        "avg_cost": avg_cost,
        "avg_faithfulness": avg_faithfulness,
        "avg_context_relevance": avg_context_relevance,
        "avg_answer_relevance": avg_answer_relevance,
        "results": query_results
    }

def gate_build(run_metrics: Dict[str, Any], thresholds: Dict[str, float]) -> List[str]:
    failures = []
    
    if run_metrics["p50_latency"] > thresholds["max_p50_latency"]:
        failures.append(f"p50 Latency ({run_metrics['p50_latency']}s) exceeded maximum threshold ({thresholds['max_p50_latency']}s)")
        
    if run_metrics["p95_latency"] > thresholds["max_p95_latency"]:
        failures.append(f"p95 Latency ({run_metrics['p95_latency']}s) exceeded maximum threshold ({thresholds['max_p95_latency']}s)")
        
    if run_metrics["avg_cost"] > thresholds["max_avg_cost"]:
        failures.append(f"Average cost (${run_metrics['avg_cost']:.6f}) exceeded maximum threshold (${thresholds['max_avg_cost']:.6f})")
        
    if run_metrics["avg_faithfulness"] < thresholds["min_avg_faithfulness"]:
        failures.append(f"Average Faithfulness ({run_metrics['avg_faithfulness']}) fell below minimum threshold ({thresholds['min_avg_faithfulness']})")
        
    if run_metrics["avg_context_relevance"] < thresholds["min_avg_context_relevance"]:
        failures.append(f"Average Context Relevance ({run_metrics['avg_context_relevance']}) fell below minimum threshold ({thresholds['min_avg_context_relevance']})")
        
    if run_metrics["avg_answer_relevance"] < thresholds["min_avg_answer_relevance"]:
        failures.append(f"Average Answer Relevance ({run_metrics['avg_answer_relevance']}) fell below minimum threshold ({thresholds['min_avg_answer_relevance']})")
        
    return failures

def main():
    parser = argparse.ArgumentParser(description="CI Regression Gating for RAG Observability.")
    parser.add_argument("--model", type=str, default="gpt-4o", help="Model name to run evaluation on")
    parser.add_argument("--fail-latency", action="store_true", help="Inject lag to cause latency threshold failure")
    parser.add_argument("--fail-quality", action="store_true", help="Inject bad quality metrics to cause score failure")
    
    args = parser.parse_args()
    
    run_metrics = run_evaluation(
        model_name=args.model,
        inject_latency_fail=args.fail_latency,
        inject_quality_fail=args.fail_quality
    )
    
    failures = gate_build(run_metrics, DEFAULT_THRESHOLDS)
    passed = 1 if len(failures) == 0 else 0
    
    # Save the CI run to SQLite
    conn = get_db_connection()
    run_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO ci_runs (
            run_id, timestamp, total_queries, p50_latency, p95_latency, avg_cost, 
            avg_faithfulness, avg_context_relevance, avg_answer_relevance, passed, thresholds, results
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            time.time(),
            len(GOLDEN_DATASET),
            run_metrics["p50_latency"],
            run_metrics["p95_latency"],
            run_metrics["avg_cost"],
            run_metrics["avg_faithfulness"],
            run_metrics["avg_context_relevance"],
            run_metrics["avg_answer_relevance"],
            passed,
            json.dumps(DEFAULT_THRESHOLDS),
            json.dumps(run_metrics["results"])
        )
    )
    conn.commit()
    conn.close()
    
    print("\n" + "="*50)
    print("CI EVALUATION RESULTS SUMMARY:")
    print(f"Run ID: {run_id}")
    print(f"p50 Latency: {run_metrics['p50_latency']}s (Max Threshold: {DEFAULT_THRESHOLDS['max_p50_latency']}s)")
    print(f"p95 Latency: {run_metrics['p95_latency']}s (Max Threshold: {DEFAULT_THRESHOLDS['max_p95_latency']}s)")
    print(f"Average Cost: ${run_metrics['avg_cost']:.6f} (Max Threshold: ${DEFAULT_THRESHOLDS['max_avg_cost']:.6f})")
    print(f"Average Faithfulness: {run_metrics['avg_faithfulness']} (Min Threshold: {DEFAULT_THRESHOLDS['min_avg_faithfulness']})")
    print(f"Average Context Relevance: {run_metrics['avg_context_relevance']} (Min Threshold: {DEFAULT_THRESHOLDS['min_avg_context_relevance']})")
    print(f"Average Answer Relevance: {run_metrics['avg_answer_relevance']} (Min Threshold: {DEFAULT_THRESHOLDS['min_avg_answer_relevance']})")
    print("="*50)
    
    if passed:
        print("\n[PASS] CI GATE PASSED: All metrics satisfied thresholds.")
        sys.exit(0)
    else:
        print("\n[FAIL] CI GATE FAILED: Regressions detected!")
        for fail in failures:
            print(f" - {fail}")
        sys.exit(1)

if __name__ == "__main__":
    main()
