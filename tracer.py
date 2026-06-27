import time
import uuid
import json
import sqlite3
import os
import functools
from contextvars import ContextVar
from typing import Optional, Dict, Any, List

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "observability.db")

# Context variables for trace tracking in asynchronous or nested synchronous execution
active_trace_id: ContextVar[Optional[str]] = ContextVar("active_trace_id", default=None)
active_span_id: ContextVar[Optional[str]] = ContextVar("active_span_id", default=None)

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the SQLite database tables for spans and traces."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Spans table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS spans (
        span_id TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        parent_span_id TEXT,
        name TEXT NOT NULL,
        start_time REAL NOT NULL,
        end_time REAL,
        latency REAL,
        inputs TEXT,
        outputs TEXT,
        metadata TEXT
    )
    """)
    
    # Traces summary table (for easy dashboard loading and filtering)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS traces (
        trace_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        start_time REAL NOT NULL,
        end_time REAL,
        latency REAL,
        cost REAL DEFAULT 0.0,
        status TEXT,
        quality_metrics TEXT
    )
    """)
    
    # CI runs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ci_runs (
        run_id TEXT PRIMARY KEY,
        timestamp REAL NOT NULL,
        total_queries INTEGER,
        p50_latency REAL,
        p95_latency REAL,
        avg_cost REAL,
        avg_faithfulness REAL,
        avg_context_relevance REAL,
        avg_answer_relevance REAL,
        passed INTEGER,
        thresholds TEXT,
        results TEXT
    )
    """)
    
    conn.commit()
    conn.close()

class trace_span:
    """
    Context manager and decorator for tracing execution blocks.
    Can be used as:
    
    with trace_span("retrieve_docs", inputs={"query": query}) as span:
        # do something
        span.set_output({"docs": docs})
    """
    def __init__(self, name: str, inputs: Optional[Dict[str, Any]] = None, metadata: Optional[Dict[str, Any]] = None):
        self.name = name
        self.inputs = inputs or {}
        self.metadata = metadata or {}
        self.outputs = {}
        self.span_id = str(uuid.uuid4())
        self.parent_span_id = None
        self.trace_id = None
        self.start_time = None
        
        # Tokens and custom tokens for tracking cost
        self.token_reset = False
        
    def __enter__(self):
        self.start_time = time.time()
        
        # Get active trace ID or create one if this is the root span
        current_trace = active_trace_id.get()
        if not current_trace:
            current_trace = str(uuid.uuid4())
            active_trace_id.set(current_trace)
            # Create a trace entry
            conn = get_db_connection()
            conn.execute(
                "INSERT INTO traces (trace_id, name, start_time, status) VALUES (?, ?, ?, ?)",
                (current_trace, self.name, self.start_time, "RUNNING")
            )
            conn.commit()
            conn.close()
            
        self.trace_id = current_trace
        self.parent_span_id = active_span_id.get()
        active_span_id.set(self.span_id)
        
        # Save span initialization to database
        conn = get_db_connection()
        conn.execute(
            "INSERT INTO spans (span_id, trace_id, parent_span_id, name, start_time, inputs, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                self.span_id,
                self.trace_id,
                self.parent_span_id,
                self.name,
                self.start_time,
                json.dumps(self.inputs),
                json.dumps(self.metadata)
            )
        )
        conn.commit()
        conn.close()
        
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = time.time()
        latency = end_time - self.start_time
        
        status = "SUCCESS"
        if exc_type:
            status = "FAILED"
            self.metadata["error"] = str(exc_val)
            
        # Update span in DB
        conn = get_db_connection()
        conn.execute(
            "UPDATE spans SET end_time = ?, latency = ?, outputs = ?, metadata = ? WHERE span_id = ?",
            (
                end_time,
                latency,
                json.dumps(self.outputs),
                json.dumps(self.metadata),
                self.span_id
            )
        )
        
        # If this is the root span (parent_span_id is None), finalize the trace
        if not self.parent_span_id:
            # Calculate total cost of this trace based on LLM spans' metadata
            # Get all child spans and summarize
            cursor = conn.cursor()
            cursor.execute("SELECT metadata FROM spans WHERE trace_id = ?", (self.trace_id,))
            rows = cursor.fetchall()
            
            total_cost = 0.0
            for row in rows:
                meta = json.loads(row[0]) if row[0] else {}
                total_cost += meta.get("cost", 0.0)
                
            conn.execute(
                "UPDATE traces SET end_time = ?, latency = ?, cost = ?, status = ? WHERE trace_id = ?",
                (end_time, latency, total_cost, status, self.trace_id)
            )
            
            # Reset ContextVars
            active_trace_id.set(None)
            active_span_id.set(None)
        else:
            # Restore parent span ID
            active_span_id.set(self.parent_span_id)
            
        conn.commit()
        conn.close()
        
    def set_output(self, outputs: Dict[str, Any]):
        self.outputs.update(outputs)
        
    def set_metadata(self, metadata: Dict[str, Any]):
        self.metadata.update(metadata)

def trace_decorator(name: Optional[str] = None):
    """
    Decorator to trace a function execution.
    Usage:
    
    @trace_decorator("my_function")
    def my_function(arg1):
        ...
    """
    def decorator(func):
        span_name = name or func.__name__
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Extract basic inputs
            inputs = {}
            if args:
                inputs["args"] = [str(a) for a in args]
            if kwargs:
                inputs["kwargs"] = {k: str(v) for k, v in kwargs.items()}
                
            with trace_span(span_name, inputs=inputs) as span:
                result = func(*args, **kwargs)
                if isinstance(result, dict):
                    span.set_output(result)
                else:
                    span.set_output({"result": str(result)})
                return result
        return wrapper
    return decorator

# Initialise database when imported
init_db()
