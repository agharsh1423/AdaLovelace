"""Lab 1.2 - LangChain Agent
Task: Find Japan's GDP and project it 5 years forward at 3.5% annual growth.
Tools: DuckDuckGo Search + Calculator
LLM  : Groq (Llama 3.3 70B Versatile)
"""

import os
import math
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool

load_dotenv()

# ── 1. LLM ────────────────────────────────────────────────────────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

# ── 2. Tools ──────────────────────────────────────────────────────────────────
search = DuckDuckGoSearchRun()


def calculator(expression: str) -> str:
    """
    Evaluates a safe math expression.
    Input: a Python-style math expression, e.g. '4.2e12 * (1.035 ** 5)'
    Output: the numeric result as a string
    """
    try:
        allowed = set("0123456789eE.+-*/(). ")
        if not all(c in allowed for c in expression):
            return "Error: expression contains disallowed characters."
        result = eval(expression, {"__builtins__": {}, "math": math})
        return f"{result:,.2f}"
    except Exception as ex:
        return f"Error evaluating expression: {ex}"


tools = [
    search,
    Tool(
        name="Calculator",
        func=calculator,
        description=(
            "Evaluates a mathematical expression and returns the result. "
            "Use this for any arithmetic or financial calculations. "
            "Input must be a valid Python math expression, "
            "e.g. '4.2e12 * (1.035 ** 5)'. Do NOT include text, only the expression."
        ),
    ),
]

# ── 3. Prompt ─────────────────────────────────────────────────────────────────
prompt = PromptTemplate.from_template(
    """Answer the following question as best you can.
You have access to the following tools:

{tools}

Use the following format STRICTLY:

Question: the input question you must answer
Thought: think about what to do
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
)

# ── 4. Agent ──────────────────────────────────────────────────────────────────
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=8,
    handle_parsing_errors=True,
)

# ── 5. Run ────────────────────────────────────────────────────────────────────
TASK = (
    "What is the current GDP of Japan in USD? "
    "If it grows at 3.5% annually, what will it be in 5 years? "
    "Show the calculation clearly."
)

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  LangChain ReAct Agent — Groq (Llama 3.3 70B)")
    print("=" * 60)
    print(f"\nTask: {TASK}\n")
    print("-" * 60)

    result = agent_executor.invoke({"input": TASK})

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(result["output"])