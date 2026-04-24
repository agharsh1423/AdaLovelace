"""
Lab 1.2 — LlamaIndex Agent (modern API)
Tools: DuckDuckGo Search + Calculator
LLM  : Llama-3.3-70b via Groq (free tier)
"""

import os
import math
import asyncio
from dotenv import load_dotenv
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import FunctionTool
from llama_index.llms.groq import Groq

load_dotenv()

# ── 1. LLM ────────────────────────────────────────────────────────────────────
llm = Groq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
)

# ── 2. Tool functions ─────────────────────────────────────────────────────────
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo. Use this to find current facts or information."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        return "\n\n".join(f"[{i+1}] {r['title']}\n{r['body']}" for i, r in enumerate(results))
    except Exception as ex:
        return f"Search error: {ex}"

def calculator(expression: str) -> str:
    """Evaluates a math expression. Input must be a valid Python expression e.g. '2345 * 6789'. Numbers and operators only."""
    try:
        allowed = set("0123456789eE.+-*/(). ")
        if not all(c in allowed for c in expression):
            return "Error: disallowed characters."
        result = eval(expression, {"__builtins__": {}, "math": math})
        return f"{result:,.2f}"
    except Exception as ex:
        return f"Error: {ex}"

# ── 3. Tools ──────────────────────────────────────────────────────────────────
tools = [
    FunctionTool.from_defaults(fn=duckduckgo_search, name="duckduckgo_search"),
    FunctionTool.from_defaults(fn=calculator, name="calculator"),
]

# ── 4. Agent ──────────────────────────────────────────────────────────────────
agent = ReActAgent(tools=tools, llm=llm, verbose=True)

TASK = "What is 2345 multiplied by 6789? Use the calculator tool."

async def main():
    print("\n" + "=" * 60)
    print("  LlamaIndex ReAct Agent — Llama-3.3 via Groq")
    print("=" * 60)
    print(f"\nTask: {TASK}\n")
    print("-" * 60)
    response = await agent.run(TASK)
    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(response)

if __name__ == "__main__":
    asyncio.run(main())