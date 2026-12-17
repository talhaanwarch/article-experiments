"""Shared client: one call to one model with its default settings, saved as one JSONL row.

Default settings means no temperature, no reasoning field and no tool_choice.
Needs RUNWARE_API_KEY. The spend cap covers all three tests together, at list price.
"""
import asyncio
import json
import os
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parent.parent / "data"
RESULTS = DATA / "results"
BASE = "https://api.runware.ai/v1/"
MAX_SPEND = 3.00
# name -> Runware id, list price per million input tokens, per million output tokens
MODELS = {
    "claude-haiku-5.5": ("anthropic-claude-haiku-5-5", 0.10, 0.50),
    "gpt-6-luna": ("openai-gpt-6-luna", 0.10, 0.50),
    "deepseek-v4.1-flash": ("deepseek-v4-1-flash", 0.15, 0.60),
    "gemini-3.5-flash-lite": ("google-gemini-3-5-flash-lite", 0.30, 2.50),
    "glm-5.3-flash": ("zai-glm-5-3-flash", 0.15, 0.50),
    "gemma-4-31b": ("google-gemma-4-31b", 0.102, 0.297),
}


def rows(name):
    path = RESULTS / f"{name}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def cost(rs):
    return sum(r["in"] * MODELS[r["model"]][1] + r["out"] * MODELS[r["model"]][2] for r in rs) / 1e6


def body(model, system, user, tools, replay=None):
    """replay = (tool name, arguments, tool output): a tool call that already happened."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    name, args, out = replay or (None, None, None)
    if model == "gpt-6-luna":
        # Chat Completions rejects tools while Luna reasons, and reasoning is its default,
        # so Luna goes through the Responses API. strict=False matches the Chat default.
        if replay:
            msgs += [{"type": "function_call", "call_id": "call_1", "name": name, "arguments": json.dumps(args)},
                     {"type": "function_call_output", "call_id": "call_1", "output": out}]
        return "responses", {"model": MODELS[model][0], "max_output_tokens": 4000, "store": False, "input": msgs,
                             "tools": [{"type": "function", "strict": False, **t} for t in tools]}
    if replay:
        msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                 {"role": "tool", "tool_call_id": "call_1", "content": out}]
        if model.startswith("gemini"):
            # Gemini 3 rejects a replayed tool call without a thought signature. This is Google's
            # documented placeholder for a call that the model did not make itself.
            msgs[2]["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "skip_thought_signature_validator"}}
    return "chat/completions", {"model": MODELS[model][0], "max_tokens": 4000, "messages": msgs,
                                "tools": [{"type": "function", "function": t} for t in tools]}


def parse(d):
    u = d["usage"]
    if "output" in d:  # Responses API
        calls = [o for o in d["output"] if o["type"] == "function_call"]
        return {"finish": d.get("status"), "text": "".join(p.get("text", "") for o in d["output"] if o["type"] == "message" for p in o["content"]),
                "calls": [c["name"] for c in calls], "in": u["input_tokens"], "out": u["output_tokens"]}
    c = d["choices"][0]
    return {"finish": c.get("finish_reason"), "text": c["message"].get("content"),
            "calls": [t["function"]["name"] for t in c["message"].get("tool_calls") or []], "in": u["prompt_tokens"], "out": u["completion_tokens"]}


async def run(name, jobs):
    """jobs: (key fields of the row, arguments for body()). Saves each reply; a re-run resumes."""
    spent, gate = sum(cost(rows(p.stem)) for p in RESULTS.glob("*.jsonl")), asyncio.Semaphore(16)
    failed = 0
    async with httpx.AsyncClient(timeout=180, headers={"Authorization": f"Bearer {os.environ['RUNWARE_API_KEY']}"}) as http:
        async def one(key, args):
            nonlocal spent, failed
            async with gate:
                if spent >= MAX_SPEND:
                    failed += 1
                    return
                path, payload = body(key["model"], *args)
                error = None
                for attempt in range(5):
                    try:
                        r = await http.post(BASE + path, json=payload)
                        if r.status_code == 200:
                            row = {**key, **parse(r.json())}
                            break
                        error = f"HTTP {r.status_code} {r.text[:300]}"
                        if r.status_code not in (429, 500, 502, 503, 504):
                            attempt = 4
                    except (httpx.TransportError, KeyError, IndexError, ValueError) as e:
                        error = repr(e)
                    if attempt == 4:
                        failed += 1
                        return print("failed", key, error)
                    await asyncio.sleep(2 ** attempt)
                spent += cost([row])
                with (RESULTS / f"{name}.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
        await asyncio.gather(*(one(*j) for j in jobs))
    print(f"{name}: {len(jobs)} planned, {failed} failed, ${spent:.3f} spent in total")
