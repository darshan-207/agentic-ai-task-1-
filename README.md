# Agentic Workflows Studio (FastAPI + Python)

An interactive, from-scratch web application demonstrating **5 core Agentic Workflow patterns** alongside the **Augmented LLM** building block, with a clean Light Mode UI, live architecture flow diagrams, and automatic local mock fallback when no API key is configured.

---

## Implemented Patterns

| # | Pattern | How It Works | Function |
|---|---------|--------------|----------|
| **1** | **Prompt Chaining** | Sequential `Plan → Gate 1 → Draft → Gate 2 → Polish` pipeline with programmatic quality checks between stages. | `run_prompt_chaining` |
| **2** | **Routing** | Deterministic rule-based classification (`coding_specialist`, `research_specialist`, `billing_specialist`) with LLM fallback and unclear-input handling. | `run_routing` |
| **3** | **Parallelization** | Runs multiple independent analyses (`Pros & Benefits`, `Risks & Edge Cases`, `Implementation Steps`) concurrently via `asyncio.gather` and aggregates results. | `run_parallelization` |
| **4** | **Orchestrator-Workers** | A manager decomposes the prompt into specialized worker roles (`Researcher`, `Architect`, `Tester`), runs them concurrently, and synthesizes the final output. | `run_orchestrator_workers` |
| **5** | **Evaluator-Optimizer** | Iterative `Generator ⇄ Evaluator` feedback loop scoring drafts out of 10 until the score reaches `>= 8/10` (up to `max_iters=3`). | `run_evaluator_optimizer` |
| **+** | **Augmented LLM** | Foundational block combining document retrieval (`retrieve_docs`), helper tools (`word_stats`, `extract_topics`), and per-session conversation memory. | `run_augmented_llm` |

---

## Project Structure

```text
agent_patterns_webapp/
├── main.py              # FastAPI server (/, /api/info, /api/run)
├── workflows.py         # All 5 workflows + Augmented LLM from scratch
├── llm.py               # AugmentedLLM (Groq / Gemini / OpenAI + mock fallback)
├── static/
│   └── index.html       # Light-mode Studio UI with live flow diagrams & Markdown rendering
├── test_workflows.py    # Unit tests using FastAPI TestClient
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── .env                 # Local API keys (do not commit secrets)
```

---

## Setup & Running Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment (optional)
The app works **without any API key** in `mock-local` mode. To use live AI responses, add a key to `.env` (provider priority: **Groq → Gemini → OpenAI → Mock fallback**):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.0-flash
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
```

### 3. Start the web app
```bash
python -m uvicorn main:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser.

---

## API Endpoints

- `GET /` — Serves the interactive Studio UI (`static/index.html`).
- `GET /api/info` — Returns server status and active LLM mode (`live-groq`, `live-gemini`, `live-openai`, or `mock-local`).
- `POST /api/run` — Executes a workflow and returns step traces + final synthesized output.

Example request body:
```json
{
  "workflow": "prompt_chaining",
  "prompt": "Design a student attendance tracker in Python.",
  "session_id": "student-demo"
}
```

Valid `workflow` values: `prompt_chaining`, `routing`, `parallelization`, `orchestrator_workers`, `evaluator_optimizer`, `augmented_llm`.

---

## Running Tests

```bash
python -m unittest test_workflows.py -v
```
