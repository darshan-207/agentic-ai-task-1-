"""Simple Augmented LLM building block: LLM call + Knowledge Search + Tools + Memory.
Supports GROQ_API_KEY (free & fast), GEMINI_API_KEY, and OPENAI_API_KEY from .env,
with automatic fallback to local mock if no working key is configured.
"""

from __future__ import annotations

import os
import re
import requests
from dotenv import load_dotenv

DOCS = [
    {"id": "doc-1", "title": "Prompt Chaining", "text": "Break a big task into Step 1 -> Step 2 -> Step 3 with checks in between."},
    {"id": "doc-2", "title": "Routing", "text": "Classify a user query first and send it to the right specialist handler."},
    {"id": "doc-3", "title": "Parallelization", "text": "Run multiple subtasks or evaluators at the same time using asyncio.gather."},
    {"id": "doc-4", "title": "Orchestrator-Workers", "text": "A manager LLM splits work dynamically, workers finish pieces, and manager merges."},
    {"id": "doc-5", "title": "Evaluator-Optimizer", "text": "One LLM generates a draft, another scores and critiques it in a loop until good enough."},
]


class AugmentedLLM:
    """An LLM equipped with retrieval, tools, and conversation memory."""

    def __init__(self) -> None:
        load_dotenv(override=True)
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.memory: dict[str, list[dict[str, str]]] = {}
        self.last_call_used_mock: bool = False
        self.last_error: str | None = None

    @property
    def mode(self) -> str:
        if self.groq_key:
            return f"live-groq ({self.groq_model})"
        if self.gemini_key:
            return f"live-gemini ({self.gemini_model})"
        if self.openai_key:
            return f"live-openai ({self.openai_model})"
        return "mock-local"

    # 1. Retrieval Tool
    def retrieve_docs(self, query: str, top_k: int = 2) -> list[dict[str, str]]:
        words = {w.lower() for w in re.findall(r"\w+", query) if len(w) > 2}
        scored = []
        for doc in DOCS:
            text = f"{doc['title']} {doc['text']}".lower()
            hits = sum(1 for w in words if w in text)
            scored.append((hits, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    # 2. Function / Tool Execution
    def run_tool(self, name: str, text: str) -> dict:
        if name == "word_stats":
            words = text.split()
            return {"tool": name, "word_count": len(words), "char_count": len(text)}
        if name == "extract_topics":
            topics = [w.strip(".,?!").lower() for w in text.split() if len(w) > 4]
            return {"tool": name, "topics": list(dict.fromkeys(topics))[:5]}
        return {"tool": name, "error": "Unknown tool"}

    # 3. Session Memory
    def add_memory(self, session_id: str, user_msg: str, reply: str) -> list[dict[str, str]]:
        history = self.memory.setdefault(session_id, [])
        history.append({"user": user_msg, "assistant": reply})
        return history

    def get_memory(self, session_id: str) -> list[dict[str, str]]:
        return self.memory.get(session_id, [])

    def _call_openai_compatible(self, url: str, api_key: str, model: str, system: str, prompt: str, label: str) -> str:
        res = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.4,
            },
            timeout=15,
        )
        if not res.ok:
            err_msg = res.text[:180].replace("\n", " ")
            try:
                err_msg = res.json().get("error", {}).get("message", err_msg)
            except Exception:
                pass
            raise RuntimeError(f"{label} HTTP {res.status_code}: {err_msg}")
        text = res.json()["choices"][0]["message"]["content"].strip()
        self.last_call_used_mock = False
        print(f"[OK] [{label}:{model}]", flush=True)
        return text

    # 4. Core LLM Call (Groq -> Gemini -> OpenAI -> Mock fallback)
    def ask(self, prompt: str, system: str = "You are a helpful AI assistant.", fallback: str | None = None) -> str:
        self.last_error = None

        if self.groq_key:
            try:
                return self._call_openai_compatible(
                    "https://api.groq.com/openai/v1/chat/completions",
                    self.groq_key,
                    self.groq_model,
                    system,
                    prompt,
                    "Groq",
                )
            except Exception as exc:
                self.last_error = str(exc)
                print(f"[WARN] [Groq Fallback] {exc}", flush=True)

        if self.gemini_key:
            try:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.gemini_model}:generateContent?key={self.gemini_key}"
                )
                res = requests.post(
                    url,
                    json={"contents": [{"parts": [{"text": f"{system}\n\n{prompt}"}]}]},
                    timeout=12,
                )
                if not res.ok:
                    err_msg = res.text[:180].replace("\n", " ")
                    try:
                        err_msg = res.json().get("error", {}).get("message", err_msg)
                    except Exception:
                        pass
                    raise RuntimeError(f"Gemini HTTP {res.status_code}: {err_msg}")

                text = res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                self.last_call_used_mock = False
                print(f"[OK] [Gemini:{self.gemini_model}]", flush=True)
                return text
            except Exception as exc:
                clean_err = re.sub(r"key=[^&\s]+", "key=***", str(exc))
                self.last_error = clean_err
                print(f"[WARN] [Gemini Fallback] {clean_err}", flush=True)

        if self.openai_key:
            try:
                return self._call_openai_compatible(
                    "https://api.openai.com/v1/chat/completions",
                    self.openai_key,
                    self.openai_model,
                    system,
                    prompt,
                    "OpenAI",
                )
            except Exception as exc:
                self.last_error = str(exc)
                print(f"[WARN] [OpenAI Fallback] {exc}", flush=True)

        self.last_call_used_mock = True
        return fallback if fallback is not None else f"[Mock LLM] Processed: {prompt[:140]}"
