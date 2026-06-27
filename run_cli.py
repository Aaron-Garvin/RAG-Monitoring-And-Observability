import sys
import time
import argparse
import json
import sqlite3
import os
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree
from rich.columns import Columns
from rich.text import Text

from rag_system import RAGSystem
from tracer import get_db_connection, DB_PATH
from ci_gate import DEFAULT_THRESHOLDS, GOLDEN_DATASET, calculate_percentile, gate_build

console = Console()

def display_welcome():
    console.print(Panel(
        "[bold purple]*** RAGOps Observability & Monitoring Terminal Hub ***[/bold purple]\n"
        "[dim]Production-Grade Tracing, Latency Tracking (p50/p95), Costs, & Quality Gating[/dim]",
        border_style="purple",
        expand=False
    ))

def display_trace_tree(trace_id: str):
    """Fetches spans for a trace and draws a beautiful nesting Tree in the terminal."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Get trace summary
    cursor.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,))
    trace_row = cursor.fetchone()
    if not trace_row:
        console.print(f"[red]Error: Trace ID {trace_id} not found in database.[/red]")
        conn.close()
        return
        
    # Get spans
    cursor.execute("SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time ASC", (trace_id,))
    spans = [dict(row) for row in cursor.fetchall()]
    conn.close()
    
    # Locate root span
    span_ids = {s["span_id"] for s in spans}
    roots = [s for s in spans if not s["parent_span_id"] or s["parent_span_id"] not in span_ids]
    
    if not roots:
        console.print("[yellow]No root span detected in this trace.[/yellow]")
        return
        
    # Build a rich tree
    root_span = roots[0]
    total_latency = trace_row["latency"] or 0.0
    total_cost = trace_row["cost"] or 0.0
    
    # Format trace info
    root_title = Text.assemble(
        (f"[TRACE] {root_span['name'].upper()} ", "bold purple"),
        (f"[Trace: {trace_id[:8]}...]", "dim"),
        (f" | Total Latency: ", "white"),
        (f"{total_latency:.3f}s", "bold yellow"),
        (f" | Cost: ", "white"),
        (f"${total_cost:.5f}", "bold green")
    )
    
    tree = Tree(root_title)
    
    # Map to parent spans for tree assembly
    node_map = {root_span["span_id"]: tree}
    
    # Sub-spans (excluding the root span itself)
    sub_spans = [s for s in spans if s["span_id"] != root_span["span_id"]]
    
    # Recursively append to parent nodes
    for s in sub_spans:
        parent_id = s["parent_span_id"]
        parent_node = node_map.get(parent_id, tree)
        
        latency = s["latency"] or 0.0
        meta = json.loads(s["metadata"]) if s["metadata"] else {}
        cost = meta.get("cost", 0.0)
        
        cost_str = f" | Cost: ${cost:.5f}" if cost > 0 else ""
        
        node_label = Text.assemble(
            (f"|- {s['name']}", "bold cyan"),
            (f" ({latency*1000:.0f}ms{cost_str})", "dim")
        )
        
        # Add details inside the node branch
        node_branch = parent_node.add(node_label)
        node_map[s["span_id"]] = node_branch
        
        # Show key properties depending on span name
        if s["name"] == "retrieval":
            outputs = json.loads(s["outputs"]) if s["outputs"] else {}
            docs = outputs.get("retrieved_documents", [])
            for doc in docs:
                node_branch.add(Text(f"[DOC] Chunk: {doc['title']} (overlap score: {doc.get('rerank_score', 1.0):.2f})", "dim italic"))
                
        elif s["name"] == "llm_generation":
            inputs = json.loads(s["inputs"]) if s["inputs"] else {}
            outputs = json.loads(s["outputs"]) if s["outputs"] else {}
            node_branch.add(Text(f"[LLM] Model: {meta.get('model', 'gpt-4o')}", "yellow"))
            node_branch.add(Text(f"[PROMPT] length: {meta.get('input_tokens', 0)} tokens", "dim"))
            node_branch.add(Text(f"[ANSWER] length: {meta.get('output_tokens', 0)} tokens", "dim"))
            
        elif s["name"] == "quality_evaluator":
            outputs = json.loads(s["outputs"]) if s["outputs"] else {}
            for k, v in outputs.items():
                score_color = "green" if v >= 0.7 else "yellow" if v >= 0.5 else "red"
                node_branch.add(Text.assemble(
                    (f"[EVAL] {k.replace('_', ' ').title()}: ", "white"),
                    (f"{v:.2f}", f"bold {score_color}")
                ))

    console.print(Panel(tree, border_style="cyan", expand=False))

def run_single_query(query: str, model: str):
    console.print(f"\n[bold yellow]Executing RAG Pipeline with Model: [underline]{model}[/underline]...[/bold yellow]")
    
    rag = RAGSystem(model_name=model)
    res = rag.query(query)
    
    console.print("\n[bold green]Answer Output:[/bold green]")
    console.print(f"[white]{res['answer']}[/white]\n")
    
    # Display the trace tree
    display_trace_tree(res["trace_id"])

def run_ci_suite(model: str, inject_lat: bool = False, inject_qual: bool = False):
    console.print(Panel(
        f"[bold yellow]Running CI Regression Gating Suite on model '{model}'...[/bold yellow]\n"
        f"[dim]Golden Dataset: {len(GOLDEN_DATASET)} queries[/dim]",
        border_style="yellow"
    ))
    
    latencies = []
    costs = []
    faithfulness_scores = []
    context_relevance_scores = []
    answer_relevance_scores = []
    
    rag = RAGSystem(model_name=model)
    for i, q in enumerate(GOLDEN_DATASET):
        start_time = time.time()
        if inject_lat:
            time.sleep(1.5)
            
        res = rag.query(q)
        latency = time.time() - start_time
        
        metrics = res["metrics"]
        cost = res["tokens"]["cost"]
        
        if inject_qual:
            metrics["faithfulness"] = round(metrics["faithfulness"] * 0.4, 2)
            metrics["context_relevance"] = round(metrics["context_relevance"] * 0.4, 2)
            metrics["answer_relevance"] = round(metrics["answer_relevance"] * 0.4, 2)
            
        latencies.append(latency)
        costs.append(cost)
        faithfulness_scores.append(metrics["faithfulness"])
        context_relevance_scores.append(metrics["context_relevance"])
        answer_relevance_scores.append(metrics["answer_relevance"])
        
        console.print(f" [dim]Query {i+1}/{len(GOLDEN_DATASET)} Completed[/dim] | Latency: [cyan]{latency:.2f}s[/cyan] | Cost: [green]${cost:.5f}[/green]")
        
    p50_lat = calculate_percentile(latencies, 50)
    p95_lat = calculate_percentile(latencies, 95)
    avg_cost = float(np.mean(costs))
    avg_faithfulness = float(np.mean(faithfulness_scores))
    avg_context_relevance = float(np.mean(context_relevance_scores))
    avg_answer_relevance = float(np.mean(answer_relevance_scores))
    
    run_metrics = {
        "p50_latency": p50_lat,
        "p95_latency": p95_lat,
        "avg_cost": avg_cost,
        "avg_faithfulness": avg_faithfulness,
        "avg_context_relevance": avg_context_relevance,
        "avg_answer_relevance": avg_answer_relevance
    }
    
    failures = gate_build(run_metrics, DEFAULT_THRESHOLDS)
    passed = len(failures) == 0
    
    # Draw results table
    table = Table(title="CI GATING COMPARISON SUMMARY", border_style="cyan")
    table.add_column("Metric Description", style="bold white")
    table.add_column("Safety Threshold", justify="right")
    table.add_column("Actual Run Value", justify="right")
    table.add_column("Status Check", justify="center")
    
    def check_status(is_fail: bool):
        return "[bold red]FAIL[/bold red]" if is_fail else "[bold green]PASS[/bold green]"
        
    # Latency p50
    table.add_row(
        "p50 Latency (median)",
        f"<= {DEFAULT_THRESHOLDS['max_p50_latency']:.2f}s",
        f"{p50_lat:.3f}s",
        check_status(p50_lat > DEFAULT_THRESHOLDS["max_p50_latency"])
    )
    # Latency p95
    table.add_row(
        "p95 Latency (worst-case)",
        f"<= {DEFAULT_THRESHOLDS['max_p95_latency']:.2f}s",
        f"{p95_lat:.3f}s",
        check_status(p95_lat > DEFAULT_THRESHOLDS["max_p95_latency"])
    )
    # Average Cost
    table.add_row(
        "Average Cost per Request",
        f"<= ${DEFAULT_THRESHOLDS['max_avg_cost']:.5f}",
        f"${avg_cost:.6f}",
        check_status(avg_cost > DEFAULT_THRESHOLDS["max_avg_cost"])
    )
    # Faithfulness
    table.add_row(
        "Faithfulness Score (Hallucination)",
        f">= {DEFAULT_THRESHOLDS['min_avg_faithfulness']:.2f}",
        f"{avg_faithfulness:.2f}",
        check_status(avg_faithfulness < DEFAULT_THRESHOLDS["min_avg_faithfulness"])
    )
    # Context Relevance
    table.add_row(
        "Context Relevance (Retrieval)",
        f">= {DEFAULT_THRESHOLDS['min_avg_context_relevance']:.2f}",
        f"{avg_context_relevance:.2f}",
        check_status(avg_context_relevance < DEFAULT_THRESHOLDS["min_avg_context_relevance"])
    )
    # Answer Relevance
    table.add_row(
        "Answer Relevance",
        f">= {DEFAULT_THRESHOLDS['min_avg_answer_relevance']:.2f}",
        f"{avg_answer_relevance:.2f}",
        check_status(avg_answer_relevance < DEFAULT_THRESHOLDS["min_avg_answer_relevance"])
    )
    
    console.print("\n")
    console.print(table)
    
    if passed:
        console.print(Panel(
            "[bold green][PASS] CI GATE PASSED: All performance, budget, and quality standards met.[/bold green]",
            border_style="green",
            expand=False
        ))
    else:
        console.print(Panel(
            "[bold red][FAIL] CI GATE FAILED: Performance or quality regression detected.[/bold red]\n" + 
            "\n".join([f" - [red]{fail}[/red]" for fail in failures]),
            border_style="red",
            expand=False
        ))

def main():
    display_welcome()
    
    parser = argparse.ArgumentParser(description="Terminal runner for RAG Observability Hub.")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Run a single RAG query and print its span tree")
    query_parser.add_argument("query_text", type=str, nargs="?", default="What is regression gating in CI?", help="Query to run")
    query_parser.add_argument("--model", type=str, default="gpt-3.5-turbo", choices=["gpt-4o", "gpt-3.5-turbo", "claude-3-sonnet", "gemini-1.5-pro"], help="LLM model name")
    
    # CI command
    ci_parser = subparsers.add_parser("ci", help="Run CI suite evaluation")
    ci_parser.add_argument("--model", type=str, default="gpt-3.5-turbo", choices=["gpt-4o", "gpt-3.5-turbo", "claude-3-sonnet", "gemini-1.5-pro"], help="LLM model name")
    ci_parser.add_argument("--fail-latency", action="store_true", help="Simulate artificial lag to fail latency p50/p95 gates")
    ci_parser.add_argument("--fail-quality", action="store_true", help="Simulate low scores to fail quality gates")
    
    args = parser.parse_args()
    
    if args.command == "query":
        run_single_query(args.query_text, args.model)
    elif args.command == "ci":
        run_ci_suite(args.model, args.fail_latency, args.fail_quality)
    else:
        run_single_query("What is regression gating in CI?", "gpt-3.5-turbo")

if __name__ == "__main__":
    main()
