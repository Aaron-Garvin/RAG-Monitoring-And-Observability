import re
import math
import random
import time
import json
from typing import List, Dict, Any, Tuple
from tracer import trace_span, get_db_connection

# Mock knowledge base for RAG
KNOWLEDGE_BASE = [
    {
        "id": "doc1",
        "title": "Tracing in Production AI",
        "content": "Tracing is critical for LLM applications. Unlike traditional software, AI execution paths are non-deterministic. Spans track execution blocks, showing parent-child relationships between retrieval, routing, and LLM calls, facilitating detailed execution tree analysis."
    },
    {
        "id": "doc2",
        "title": "Latency Percentiles (p50 and p95)",
        "content": "p50 (median) latency represents the time under which 50% of requests complete. p95 represents the 95th percentile, capturing worst-case delays. For production RAG systems, p95 is crucial because slow retrieval or generation severely degrades user experience."
    },
    {
        "id": "doc3",
        "title": "LLM Token Cost & Pricing Models",
        "content": "LLM cost tracking requires capturing input and output token counts. Input tokens represent context and query size, while output tokens represent generated text. Pricing is calculated per million tokens (e.g., $5.00/1M input and $15.00/1M output for gpt-4o)."
    },
    {
        "id": "doc4",
        "title": "RAG Evaluation Metrics",
        "content": "Key RAG quality metrics include: 1) Faithfulness (is the answer grounded in context?), 2) Context Relevance (did we retrieve relevant docs for the query?), and 3) Answer Relevance (does the answer address the query directly?)."
    },
    {
        "id": "doc5",
        "title": "Regression Gating in CI",
        "content": "Continuous Integration (CI) regression gating runs a set of golden queries before deployment. If the build's p95 latency, average cost, or quality scores violate predefined safety thresholds, the CI build fails, blocking regressions from production."
    },
    {
        "id": "doc6",
        "title": "Vector Embeddings and Chunking",
        "content": "Chunking splits large documents into smaller, coherent passages (chunks) to fit within LLM context windows. Embeddings convert these text chunks into dense vectors. Vector databases index these embeddings to perform similarity searches."
    }
]

# Simple token estimator (4 characters per token approx)
def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))

# Model pricing configurations (Cost per 1M tokens)
MODEL_PRICING = {
    "gpt-4o": {"input": 5.00, "output": 15.00, "latency_factor": 1.2},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50, "latency_factor": 0.6},
    "claude-3-sonnet": {"input": 3.00, "output": 15.00, "latency_factor": 1.4},
    "gemini-1.5-pro": {"input": 1.25, "output": 3.75, "latency_factor": 1.0}
}

class RAGSystem:
    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name if model_name in MODEL_PRICING else "gpt-4o"
        self.pricing = MODEL_PRICING[self.model_name]
        
    def _retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        with trace_span("retrieval", inputs={"query": query, "top_k": top_k}) as span:
            # Simple TF-IDF/Keyword scoring
            query_words = set(re.findall(r'\w+', query.lower()))
            scored_docs = []
            
            # Simulate slight index search latency
            time.sleep(random.uniform(0.1, 0.25))
            
            for doc in KNOWLEDGE_BASE:
                doc_words = set(re.findall(r'\w+', doc["content"].lower()))
                overlap = len(query_words.intersection(doc_words))
                score = overlap / max(1, len(query_words))
                scored_docs.append((score, doc))
            
            # Sort by score descending
            scored_docs.sort(key=lambda x: x[0], reverse=True)
            results = [doc for score, doc in scored_docs[:top_k]]
            
            span.set_output({"retrieved_documents": results})
            return results

    def _rerank(self, query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        with trace_span("reranking", inputs={"query": query, "documents_count": len(documents)}) as span:
            # Simulate a small reranking model latency
            time.sleep(random.uniform(0.05, 0.12))
            
            # Sort based on title match or content overlap
            # Here we just keep the order, but add confidence scores
            reranked = []
            for i, doc in enumerate(documents):
                doc_copy = doc.copy()
                doc_copy["rerank_score"] = 0.95 - (i * 0.1)
                reranked.append(doc_copy)
                
            span.set_output({"reranked_documents": reranked})
            return reranked

    def _generate(self, query: str, context: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        context_str = "\n".join([d["content"] for d in context])
        prompt = f"Context:\n{context_str}\n\nQuestion: {query}\nAnswer:"
        
        input_tokens = estimate_tokens(prompt)
        
        with trace_span("llm_generation", inputs={"prompt": prompt, "model": self.model_name}) as span:
            # Simulate LLM generation latency depending on the model speed
            factor = self.pricing["latency_factor"]
            latency = random.uniform(0.4, 0.9) * factor
            time.sleep(latency)
            
            # Formulate response based on context overlap
            answer = ""
            matched = False
            query_lower = query.lower()
            
            for doc in KNOWLEDGE_BASE:
                keywords = re.findall(r'\w+', doc["title"].lower())
                # If query matches title keywords, extract key info
                if any(k in query_lower for k in keywords if len(k) > 3):
                    answer = f"Based on the documents, {doc['content']} In production, this can be monitored automatically."
                    matched = True
                    break
                    
            if not matched:
                if context:
                    answer = f"I retrieved information about RAG systems. The documents suggest that: {context[0]['content']}"
                else:
                    answer = "I could not find relevant documents in the knowledge base to answer your question."
            
            output_tokens = estimate_tokens(answer)
            
            # Calculate cost
            input_cost = (input_tokens / 1_000_000) * self.pricing["input"]
            output_cost = (output_tokens / 1_000_000) * self.pricing["output"]
            total_cost = input_cost + output_cost
            
            span.set_metadata({
                "model": self.model_name,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "cost": total_cost
            })
            
            span.set_output({"answer": answer})
            return answer, {"input_tokens": input_tokens, "output_tokens": output_tokens, "cost": total_cost}

    def _evaluate(self, query: str, context: List[Dict[str, Any]], answer: str) -> Dict[str, float]:
        with trace_span("quality_evaluator", inputs={"query": query, "context_count": len(context)}) as span:
            # Calculate heuristic quality metrics
            # 1. Context Relevance: overlap between query and retrieved context
            context_text = " ".join([d["content"].lower() for d in context])
            query_words = set(re.findall(r'\w+', query.lower()))
            
            if query_words and context_text:
                context_words = set(re.findall(r'\w+', context_text))
                context_relevance = len(query_words.intersection(context_words)) / len(query_words)
            else:
                context_relevance = 0.0
                
            # 2. Faithfulness: overlap between generated answer and context
            answer_words = set(re.findall(r'\w+', answer.lower()))
            if answer_words and context_text:
                context_words = set(re.findall(r'\w+', context_text))
                # How much of the answer is grounded in context
                grounded_words = answer_words.intersection(context_words)
                faithfulness = len(grounded_words) / len(answer_words)
                # Keep it within reasonable bounds unless response is empty/negative
                if "could not find" in answer or "cannot answer" in answer:
                    faithfulness = 1.0  # Safe response is faithful
            else:
                faithfulness = 1.0
                
            # 3. Answer Relevance: overlap between query and answer
            if query_words and answer_words:
                answer_relevance = len(query_words.intersection(answer_words)) / len(query_words)
                # Boost if keywords match
                answer_relevance = min(1.0, answer_relevance * 1.5)
            else:
                answer_relevance = 0.0
                
            # Add small random fluctuation for realistic simulation
            context_relevance = max(0.0, min(1.0, context_relevance + random.uniform(-0.05, 0.05)))
            faithfulness = max(0.0, min(1.0, faithfulness + random.uniform(-0.05, 0.05)))
            answer_relevance = max(0.0, min(1.0, answer_relevance + random.uniform(-0.05, 0.05)))
            
            # If no context retrieved, faithfulness is default 1.0 but context relevance is 0
            if not context:
                context_relevance = 0.0
                faithfulness = 1.0
                
            scores = {
                "faithfulness": round(faithfulness, 2),
                "context_relevance": round(context_relevance, 2),
                "answer_relevance": round(answer_relevance, 2)
            }
            
            span.set_output(scores)
            return scores

    def query(self, query_text: str) -> Dict[str, Any]:
        """Runs the entire RAG pipeline from retrieval, reranking, generation to evaluation."""
        with trace_span("rag_query", inputs={"query": query_text, "model": self.model_name}) as span:
            docs = self._retrieve(query_text)
            reranked_docs = self._rerank(query_text, docs)
            answer, llm_meta = self._generate(query_text, reranked_docs)
            eval_scores = self._evaluate(query_text, reranked_docs, answer)
            
            # Save final quality metrics to the trace row in database
            conn = get_db_connection()
            conn.execute(
                "UPDATE traces SET quality_metrics = ? WHERE trace_id = ?",
                (json.dumps(eval_scores), span.trace_id)
            )
            conn.commit()
            conn.close()
            
            result = {
                "trace_id": span.trace_id,
                "query": query_text,
                "answer": answer,
                "context": reranked_docs,
                "metrics": eval_scores,
                "tokens": llm_meta
            }
            span.set_output({"status": "SUCCESS", "metrics": eval_scores})
            return result
