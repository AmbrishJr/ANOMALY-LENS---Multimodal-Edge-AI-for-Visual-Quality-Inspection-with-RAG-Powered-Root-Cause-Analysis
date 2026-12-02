# Phase 2 — RAG + Causal Reasoning: Method

Phase 2 replaces the retrieval-free report path (an LLM answering "what causes a
metal-nut defect?" with no grounding) with a proper
**retrieve → reason → report** pipeline.

## 1. Vector store

`step5_build_knowledge_base.py` builds a local **ChromaDB** collection
(`defect_history`) at `./chroma_db`:

* ChromaDB runs embedded — no server — and ships its own embedding model
  (`all-MiniLM-L6-v2`, ONNX), so there is no extra dependency.
* **19 seeded records**, written for this project: 4 `bent`, 5 `color`, 3
  `flip`, 5 `scratch`, 2 `good`. Each record has an observation, a likely
  process cause, a severity, and a corrective action. Several records per type
  describe *different* causes (e.g. `bent` from a worn die vs. from a fixture
  strike vs. from uneven quench) so retrieval has something to discriminate.
* Distance metric: cosine (`hnsw:space: cosine`).

## 2. Retrieval

`rag_utils.retrieve(defect_type, observation, k=3)`:

* Builds a query string from the predicted class plus the class's short
  description and returns the top-k nearest records with a similarity score
  (`1 - cosine_distance`).
* The store is opened lazily and cached; if `./chroma_db` doesn't exist,
  retrieval returns `[]` and the app falls back cleanly.

Example (predicted `flip`): top hit is
*"Part orientation reversed on the pallet versus the reference part"*
(sim 0.60), cause *"robot end-effector picked from a tumbled tote and did not
re-orient"*.

## 3. Causal reasoning

`rag_utils.build_report(defect_type, confidence, cases, llm_client, llm_model)`:

* Builds a **chain-of-thought prompt** that includes the retrieved cases as
  labelled evidence and asks the model to "use the retrieved cases as evidence,
  think step by step, then give a concise report" in a fixed
  `SUMMARY / ROOT CAUSE / ACTION` format.
* Calls a local Ollama LLM via its OpenAI-compatible API (model from `LLM_MODEL`, e.g. `llama3.1:8b`), temperature 0.3, and parses the three sections.

## 4. Graceful degradation

| Situation | Behaviour |
|---|---|
| KB built + Ollama reachable | LLM causal reasoning grounded in retrieved cases. Source chip: `🤖 RAG + <model> · grounded in N case(s)`. |
| KB built, Ollama unreachable / LLM error | Report is taken from the **nearest retrieved case** (its cause + action). Source chip: `📄 Retrieval-only · nearest of N case(s)`. |
| KB not built | Plain template + a hint to run `step5`. |
| Predicted `good` | Static "pass" report, no retrieval. |

## 5. App integration

`app.py` report section:

* Shows a **"Retrieved similar cases"** panel (type, severity, similarity,
  observation, cause) so the grounding is visible, not hidden.
* Then renders the causal-reasoning report card with the source chip.
* Sidebar shows `📚 RAG · N cases` and whether reasoning is `LLM` or
  `Retrieval-only`.

## 6. What was adapted vs. built

| Adapted / library | Built for this project |
|---|---|
| `chromadb` (embedded store + bundled MiniLM embeddings) | The 19 domain knowledge records (`step5`) |
| OpenAI-compatible chat-completions call to local Ollama | The retrieve → reason → report pipeline and its graceful-degradation ladder (`rag_utils.py`) |
| — | The chain-of-thought prompt that forces grounding in retrieved evidence |
| — | The app UI that surfaces the retrieved cases and the report source |

## 7. Relationship to the guide

The guide's Phase 2 also mentions wrapping the steps in a LangGraph
`StateGraph`. Here the chain is a plain three-function pipeline
(`retrieve` → `build_report`), which is functionally the same and easier to
test; a LangGraph wrapper can be added later as presentation scaffolding
without changing the logic.

## 8. Known limitations

* 19 hand-written records — a real deployment would grow this from logged
  inspections (and the active-learning loop in a later phase feeds exactly that).
* Retrieval is pure semantic similarity; it can pull a near-`good` record for a
  faint `color` defect. A metadata filter on `defect_type` is available if
  strict same-type retrieval is wanted.
* The LLM step needs a reachable Ollama server; the retrieval-only fallback keeps the
  demo working offline.
