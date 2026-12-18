"""Clean, from-scratch implementations of Augmented LLM + the 5 Agentic Workflows."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from llm import AugmentedLLM


# ---------------------------------------------------------------------------
# Foundation: Augmented LLM (Retrieval + Tools + Memory)
# ---------------------------------------------------------------------------
async def run_augmented_llm(prompt: str, llm: AugmentedLLM, session_id: str = "default") -> dict[str, Any]:
    docs = llm.retrieve_docs(prompt, top_k=2)
    stats = llm.run_tool("word_stats", prompt)
    topics = llm.run_tool("extract_topics", prompt)
    past_turns = llm.get_memory(session_id)

    augmented_prompt = (
        f"Question: {prompt}\n"
        f"Retrieved Docs: {[d['title'] for d in docs]}\n"
        f"Tool Results: {stats}, {topics}\n"
        f"Previous Memory Turns: {len(past_turns)}"
    )
    mock_answer = (
        f"Augmented Answer for '{prompt}': Used {len(docs)} retrieved doc(s) "
        f"({', '.join(d['id'] for d in docs)}), tool stats ({stats['word_count']} words), "
        f"and {len(past_turns)} prior memory turn(s)."
    )
    answer = llm.ask(
        augmented_prompt,
        system="Answer concisely using the retrieved docs and tool outputs.",
        fallback=mock_answer,
    )

    history = llm.add_memory(session_id, prompt, answer)
    steps = [
        {"step": "1. Retrieve Docs", "detail": f"Found {len(docs)} relevant docs: {[d['title'] for d in docs]}"},
        {"step": "2. Run Tools", "detail": f"word_stats={stats['word_count']} words, topics={topics['topics']}"},
        {"step": "3. Load & Save Memory", "detail": f"Session '{session_id}' now has {len(history)} turn(s)."},
        {"step": "4. Generate Answer", "detail": answer},
    ]
    return {
        "workflow": "augmented_llm",
        "steps": steps,
        "final_answer": answer,
        "data": {"docs": docs, "tools": [stats, topics], "memory_turns": len(history)},
    }


# ---------------------------------------------------------------------------
# 1. Prompt Chaining (Step 1 -> Gate -> Step 2 -> Gate -> Step 3)
# ---------------------------------------------------------------------------
async def run_prompt_chaining(prompt: str, llm: AugmentedLLM) -> dict[str, Any]:
    steps: list[dict[str, str]] = []

    plan = llm.ask(
        f"Create a concise 2-step plan for: {prompt}",
        fallback=f"Plan for '{prompt}': (1) Identify core requirements, (2) Build safe implementation.",
    )
    steps.append({"step": "Step 1: Plan", "detail": plan})

    gate1_ok = len(plan.strip()) > 20
    steps.append({"step": "Gate 1 Check", "detail": "PASSED (plan is detailed)" if gate1_ok else "FAILED"})

    draft = llm.ask(
        f"Write a concise draft following this plan:\n{plan}",
        fallback=f"Draft Solution: Based on the plan, '{prompt}' is solved using modular steps, input validation, and clear logging.",
    )
    steps.append({"step": "Step 2: Draft", "detail": draft})

    gate2_ok = len(draft.strip()) > 30
    steps.append({"step": "Gate 2 Check", "detail": "PASSED (draft meets quality length)" if gate2_ok else "FAILED"})

    final = llm.ask(
        f"Polish and summarize this draft cleanly in 3-4 sentences:\n{draft}",
        fallback=f"Final Verified Output: {draft}",
    )
    steps.append({"step": "Step 3: Polish & Format", "detail": final})

    return {
        "workflow": "prompt_chaining",
        "steps": steps,
        "final_answer": final,
        "data": {"gate1_passed": gate1_ok, "gate2_passed": gate2_ok},
    }


# ---------------------------------------------------------------------------
# 2. Routing (Classify input -> Pick specialist handler)
# ---------------------------------------------------------------------------
async def run_routing(prompt: str, llm: AugmentedLLM) -> dict[str, Any]:
    text = prompt.lower().strip()
    steps: list[dict[str, str]] = []

    if any(w in text for w in ("bug", "code", "python", "error", "api", "debug")):
        route = "coding_specialist"
        method = "rule-based"
    elif any(w in text for w in ("compare", "research", "architecture", "report", "explain")):
        route = "research_specialist"
        method = "rule-based"
    elif any(w in text for w in ("price", "refund", "invoice", "billing", "payment")):
        route = "billing_specialist"
        method = "rule-based"
    elif len(text) < 5:
        route = "clarification_needed"
        method = "fallback"
    else:
        route_guess = llm.ask(
            f"Reply with ONLY one label (coding_specialist, research_specialist, billing_specialist, or general_qa) for: {prompt}",
            fallback="general_qa",
        ).lower()
        route = "general_qa"
        for candidate in ("coding_specialist", "research_specialist", "billing_specialist", "general_qa"):
            if candidate in route_guess:
                route = candidate
                break
        method = "llm-fallback"

    steps.append({"step": "1. Classify Input", "detail": f"Selected route '{route}' using {method}."})

    if route == "clarification_needed":
        answer = "Your prompt is too short/unclear. Please tell me if this is about coding, research, or billing."
    else:
        answer = llm.ask(
            f"Respond concisely as {route} to: {prompt}",
            fallback=f"[{route}] Handled '{prompt}' with domain-specific logic.",
        )

    steps.append({"step": f"2. Run {route}", "detail": answer})
    return {"workflow": "routing", "steps": steps, "final_answer": answer, "data": {"route": route, "method": method}}


# ---------------------------------------------------------------------------
# 3. Parallelization (Run subtasks at the same time with asyncio.gather)
# ---------------------------------------------------------------------------
async def run_parallelization(prompt: str, llm: AugmentedLLM) -> dict[str, Any]:
    aspects = ["Pros & Benefits", "Risks & Edge Cases", "Implementation Steps"]

    async def analyze_aspect(aspect: str) -> dict[str, str]:
        result = await asyncio.to_thread(
            llm.ask,
            f"In 2 sentences, analyze '{aspect}' for: {prompt}",
            "You are a concise technical analyst.",
            f"[{aspect}] Key points analyzed concurrently for '{prompt[:50]}'.",
        )
        return {"aspect": aspect, "output": result}

    results = await asyncio.gather(*(analyze_aspect(a) for a in aspects))

    steps = [{"step": f"Parallel Worker: {r['aspect']}", "detail": r["output"]} for r in results]
    final = " | ".join(r["output"] for r in results)
    steps.append({"step": "Aggregator", "detail": f"Combined {len(results)} parallel outputs into final answer."})

    return {"workflow": "parallelization", "steps": steps, "final_answer": final, "data": {"parallel_results": results}}


# ---------------------------------------------------------------------------
# 4. Orchestrator-Workers (Manager splits task -> Workers execute -> Manager merges)
# ---------------------------------------------------------------------------
async def run_orchestrator_workers(prompt: str, llm: AugmentedLLM) -> dict[str, Any]:
    steps: list[dict[str, str]] = []

    subtasks = [
        {"role": "Researcher", "task": f"Gather background concepts for: {prompt}"},
        {"role": "Architect", "task": f"Design structure and data flow for: {prompt}"},
        {"role": "Tester", "task": f"List test cases and failure checks for: {prompt}"},
    ]
    steps.append({"step": "1. Orchestrator (Manager)", "detail": f"Split task into {len(subtasks)} worker subtasks."})

    async def run_worker(item: dict[str, str]) -> dict[str, str]:
        out = await asyncio.to_thread(
            llm.ask,
            f"You are {item['role']}. In 2 sentences, complete: {item['task']}",
            f"You are a specialized {item['role']} agent.",
            f"[{item['role']}] Completed subtask for '{prompt[:45]}'.",
        )
        return {"role": item["role"], "output": out}

    worker_outputs = await asyncio.gather(*(run_worker(s) for s in subtasks))
    for w in worker_outputs:
        steps.append({"step": f"2. Worker ({w['role']})", "detail": w["output"]})

    combined = " ".join(w["output"] for w in worker_outputs)
    final = llm.ask(
        f"Synthesize these worker outputs into one clear summary:\n{combined}",
        fallback=f"Synthesized Deliverable from {len(worker_outputs)} workers: {combined}",
    )

    steps.append({"step": "3. Orchestrator Synthesis", "detail": final})
    return {"workflow": "orchestrator_workers", "steps": steps, "final_answer": final, "data": {"workers": worker_outputs}}


# ---------------------------------------------------------------------------
# 5. Evaluator-Optimizer (Generate -> Score & Critique -> Improve loop)
# ---------------------------------------------------------------------------
async def run_evaluator_optimizer(prompt: str, llm: AugmentedLLM, max_iters: int = 3) -> dict[str, Any]:
    steps: list[dict[str, str]] = []
    history: list[dict[str, Any]] = []
    draft = ""
    feedback = ""

    for i in range(1, max_iters + 1):
        mock_draft = (
            f"Draft v1: Basic answer for '{prompt[:45]}'."
            if i == 1
            else f"Draft v{i}: Improved answer for '{prompt[:45]}' addressing '{feedback}' with clear examples."
        )
        draft = llm.ask(
            f"Write or improve a concise response for: {prompt}\nPrevious feedback to fix: {feedback or 'None'}",
            fallback=mock_draft,
        )

        # Ask live LLM to evaluate, or use deterministic score progression if mock fallback occurred
        mock_score = 5 if i == 1 else (7 if i == 2 else 9)
        mock_eval = f"SCORE: {mock_score}\nFEEDBACK: " + (
            "Great! Clear, complete, and well-structured."
            if mock_score >= 8
            else f"Needs more concrete examples and edge-case handling (score {mock_score}/10)."
        )
        eval_text = llm.ask(
            f"Score this draft from 1 to 10 for clarity and completeness, and give 1 sentence of feedback.\n"
            f"Format strictly as:\nSCORE: <number>\nFEEDBACK: <text>\n\nDraft:\n{draft}",
            system="You are a strict technical evaluator.",
            fallback=mock_eval,
        )

        match = re.search(r"SCORE:\s*(\d+)", eval_text, re.I)
        score = int(match.group(1)) if match else mock_score
        score = max(1, min(10, score))
        fb_match = re.search(r"FEEDBACK:\s*(.+)", eval_text, re.I | re.S)
        feedback = fb_match.group(1).strip() if fb_match else eval_text
        passed = score >= 8

        steps.append({"step": f"Iteration {i} - Generator", "detail": draft})
        steps.append({"step": f"Iteration {i} - Evaluator ({score}/10)", "detail": feedback})
        history.append({"iteration": i, "draft": draft, "score": score, "passed": passed, "feedback": feedback})

        if passed:
            break

    return {"workflow": "evaluator_optimizer", "steps": steps, "final_answer": draft, "data": {"iterations": history}}
