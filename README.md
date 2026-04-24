# AdaLovelace

Collection of small agent demos built for lab-style exercises.

## Contents

- `lab1/react_agent.py` - a minimal ReAct-style agent built with Google Gemini and custom tools.
- `lab2/langchain_agent.py` - a LangChain ReAct agent using Groq and DuckDuckGo search.
- `lab2/llamaindex_agent.py` - a LlamaIndex ReAct agent using Groq and simple tools.

## Setup

1. Create and activate a virtual environment.
2. Install the dependencies listed in `requirements.txt`.
3. Create a local `.env` file with the required API keys.

## Environment Variables

- `GEMINI_API_KEY` - required for `lab1/react_agent.py`
- `GROQ_API_KEY` - required for the LangChain and LlamaIndex examples

## Running the scripts

```bash
python lab1/react_agent.py
python lab2/langchain_agent.py
python lab2/llamaindex_agent.py
```

## Notes

- The `.env` file is intentionally excluded from version control.
- `venv/` and Python cache files are ignored so the repository stays clean.# AdaLovelace
