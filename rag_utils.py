"""
Phase 2 — Retrieval + Causal Reasoning for the inspection report.

Pipeline:  detection result  ->  retrieve similar past cases (ChromaDB)
           ->  causal reasoning (LLM grounded in those cases)  ->  structured report

If the vector store or the LLM is unavailable the functions degrade gracefully:
retrieval returns nothing, and the report falls back to the best retrieved case
(or a plain template) instead of failing.
"""

from __future__ import annotations

import os
import re

DB_PATH    = "./chroma_db"
COLLECTION = "defect_history"

_collection = None


def get_collection():
    """Lazy-open the ChromaDB collection. Returns None if it isn't built."""
    global _collection
    if _collection is not None:
        return _collection
    try:
        import chromadb
        client = chromadb.PersistentClient(path=DB_PATH)
        _collection = client.get_collection(COLLECTION)
    except Exception:
        _collection = None
    return _collection


def kb_size() -> int:
    col = get_collection()
    try:
        return col.count() if col is not None else 0
    except Exception:
        return 0


def retrieve(defect_type: str, observation: str = "", k: int = 3) -> list[dict]:
    """Most similar historical cases for a predicted defect type."""
    col = get_collection()
    if col is None:
        return []
    query = f"Defect type: {defect_type}. {observation}".strip()
    try:
        res = col.query(query_texts=[query], n_results=k)
    except Exception:
        return []
    out = []
    for md, dist in zip(res["metadatas"][0], res["distances"][0]):
        item = dict(md)
        item["similarity"] = round(1.0 - float(dist), 3)  # cosine distance -> similarity
        out.append(item)
    return out


# ── report parsing ─────────────────────────────────────────────────────────
def parse_llm_report(text: str):
    m = re.search(
        r"(?is)(?:\*\*)?\s*(?:\d[\.\)]\s*)?(?:\*\*)?summary(?:\*\*)?\s*[:\-]\s*(.+?)\s*"
        r"(?:\*\*)?\s*root\s*cause(?:\*\*)?\s*[:\-]\s*(.+?)\s*"
        r"(?:\*\*)?\s*(?:recommended\s+)?(?:corrective\s+)?action(?:\*\*)?\s*[:\-]\s*(.+)",
        text)
    if not m:
        return None
    clean = lambda s: s.strip().strip("*").strip()
    return {"summary": clean(m.group(1)),
            "cause": clean(m.group(2)),
            "action": clean(m.group(3))}


def _context_block(cases: list[dict]) -> str:
    if not cases:
        return "(no historical cases retrieved)"
    lines = []
    for i, c in enumerate(cases, 1):
        lines.append(
            f"{i}. [{c.get('defect_type','?')}, severity {c.get('severity','?')}, "
            f"similarity {c.get('similarity','?')}] "
            f"{c.get('description','')} Cause: {c.get('cause','')} "
            f"Action: {c.get('action','')}")
    return "\n".join(lines)


def build_report(defect_type: str, confidence: float, cases: list[dict],
                 llm_client=None, llm_model: str = "llama3.1:8b"):
    """
    Returns (sections, source_label) where sections is a list of
    (icon, label, text) triples for the report card.
    """
    ctx = _context_block(cases)

    if llm_client is not None:
        prompt = f"""You are an industrial quality-control engineer analysing a metal-nut defect.

Vision system result: defect type "{defect_type}" detected at {confidence:.0%} confidence.

Similar past cases retrieved from the plant defect history:
{ctx}

Using the retrieved cases as evidence, think step by step, then give a concise report.
Respond in EXACTLY this format, nothing before or after:

SUMMARY: <1-2 sentences describing the defect>
ROOT CAUSE: <1-2 sentences; ground this in the retrieved cases, name the most likely process cause>
ACTION: <1-2 sentences; concrete corrective action>

Under 120 words total."""
        try:
            resp = llm_client.chat.completions.create(
                model=llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=600,
            )
            parsed = parse_llm_report(resp.choices[0].message.content)
            if parsed:
                src = f"🤖 RAG + {llm_model} · grounded in {len(cases)} retrieved case(s)"
                return [
                    ("📋", "Defect Summary", parsed["summary"]),
                    ("🔍", "Root Cause", parsed["cause"]),
                    ("✅", "Corrective Action", parsed["action"]),
                ], src
        except Exception:
            pass  # fall through to the grounded template

    # ── grounded fallback: use the top retrieved case ──────────────────────
    if cases:
        top = cases[0]
        src = f"📄 Retrieval-only · nearest of {len(cases)} case(s) (sim {top.get('similarity')})"
        return [
            ("📋", "Defect Summary",
             f"{defect_type.title()} defect detected at {confidence:.0%} confidence. "
             f"Closest historical case: {top.get('description','')}"),
            ("🔍", "Root Cause", top.get("cause", "See historical cases.")),
            ("✅", "Corrective Action", top.get("action", "Review process.")),
        ], src

    # ── nothing retrieved, no LLM ─────────────────────────────────────────
    return [
        ("📋", "Defect Summary",
         f"{defect_type.title()} defect detected at {confidence:.0%} confidence."),
        ("🔍", "Root Cause",
         "Knowledge base unavailable — run step5_build_knowledge_base.py to enable "
         "grounded root-cause analysis."),
        ("✅", "Corrective Action",
         "Remove the part from the line and review the relevant forming / handling step."),
    ], "📄 Template (no retrieval)"


if __name__ == "__main__":
    print("KB size:", kb_size())
    for dt in ["bent", "color", "flip", "scratch"]:
        print(f"\n=== {dt} ===")
        for c in retrieve(dt, k=2):
            print(f"  sim {c['similarity']}  {c['severity']:6}  {c['description'][:70]}")


def make_llm_client(base_url: str, api_key: str = "ollama", timeout: float = 60.0):
    """OpenAI-compatible client (Ollama, vLLM, NIM...). Returns None if the
    server is unreachable so the caller falls back to retrieval-only."""
    try:
        from openai import OpenAI
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        client.models.list()          # cheap reachability check
        return client
    except Exception:
        return None
