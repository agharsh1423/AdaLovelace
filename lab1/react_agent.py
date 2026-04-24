# Lab 1.1 - Minimal ReAct Agent from Scratch
# Using Google Gemini API (Free) + Real Tools

import os
from dotenv import load_dotenv
import google.generativeai as genai
from google.generativeai.types import FunctionDeclaration, Tool
from duckduckgo_search import DDGS
from google.api_core.exceptions import ResourceExhausted, NotFound
import requests
from datetime import datetime
from urllib.parse import quote_plus

# Load .env from the parent directory
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(dotenv_path)

# Verify API key
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY is not set.")

genai.configure(api_key=api_key)

# ── REAL TOOLS ────────────────────────────────────────────────────────────────

def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"

def get_weather(city: str) -> str:
    try:
        geo = requests.get(
            f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1",
            timeout=5
        ).json()

        if not geo.get("results"):
            return f"City '{city}' not found."

        lat = geo["results"][0]["latitude"]
        lon = geo["results"][0]["longitude"]
        name = geo["results"][0]["name"]
        country = geo["results"][0].get("country", "")

        weather = requests.get(
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code"
            f"&timezone=auto",
            timeout=5
        ).json()

        current = weather["current"]
        temp = current["temperature_2m"]
        humidity = current["relative_humidity_2m"]
        wind = current["wind_speed_10m"]
        code = current["weather_code"]

        conditions = {
            0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Foggy", 48: "Foggy", 51: "Drizzle", 53: "Drizzle", 55: "Drizzle",
            61: "Rainy", 63: "Rainy", 65: "Heavy rain", 71: "Snowy", 73: "Snowy",
            75: "Heavy snow", 80: "Rain showers", 81: "Rain showers", 82: "Heavy showers",
            95: "Thunderstorm", 96: "Thunderstorm", 99: "Thunderstorm"
        }
        condition = conditions.get(code, "Unknown")

        return (
            f"{name}, {country}: {condition}, "
            f"Temp: {temp}°C, Humidity: {humidity}%, Wind: {wind} km/h"
        )
    except Exception as e:
        return f"Weather error: {e}"

def search_web(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            wiki_search = requests.get(
                f"https://en.wikipedia.org/w/api.php?action=opensearch&search={quote_plus(query)}&limit=3&namespace=0&format=json",
                timeout=5,
            ).json()

            titles = wiki_search[1] if len(wiki_search) > 1 else []
            descriptions = wiki_search[2] if len(wiki_search) > 2 else []
            links = wiki_search[3] if len(wiki_search) > 3 else []

            if not titles:
                return "No results found."

            wiki_output = ""
            for i, title in enumerate(titles, 1):
                desc = descriptions[i - 1] if i - 1 < len(descriptions) else ""
                link = links[i - 1] if i - 1 < len(links) else ""
                wiki_output += f"{i}. {title}\n{desc}\n{link}\n\n"
            return wiki_output.strip()

        output = ""
        for i, r in enumerate(results, 1):
            output += f"{i}. {r['title']}\n{r['body']}\n\n"
        return output.strip()
    except Exception as e:
        return f"Search error: {e}"

def get_datetime() -> str:
    return datetime.now().strftime("Date: %A, %d %B %Y | Time: %I:%M %p")

# Tool registry
TOOLS = {
    "calculator": calculator,
    "get_weather": get_weather,
    "search_web": search_web,
    "get_datetime": get_datetime,
}

# ── GEMINI TOOL DEFINITIONS (correct format) ──────────────────────────────────

tools = Tool(function_declarations=[
    FunctionDeclaration(
        name="calculator",
        description="Evaluate a math expression. Use for any calculations.",
        parameters={
            "type_": "OBJECT",
            "properties": {
                "expression": {
                    "type_": "STRING",
                    "description": "A valid Python math expression e.g. '12 * 0.15 + 30'"
                }
            },
            "required": ["expression"]
        }
    ),
    FunctionDeclaration(
        name="get_weather",
        description="Get real current weather for any city in the world.",
        parameters={
            "type_": "OBJECT",
            "properties": {
                "city": {
                    "type_": "STRING",
                    "description": "Name of the city e.g. 'London'"
                }
            },
            "required": ["city"]
        }
    ),
    FunctionDeclaration(
        name="search_web",
        description="Search the web for any real-time information, news, or facts.",
        parameters={
            "type_": "OBJECT",
            "properties": {
                "query": {
                    "type_": "STRING",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    ),
    FunctionDeclaration(
        name="get_datetime",
        description="Get the current real date and time.",
        parameters={
            "type_": "OBJECT",
            "properties": {}
        }
    ),
])

# ── ReAct LOOP ────────────────────────────────────────────────────────────────

def run_agent(user_query: str):
    print(f"\n{'='*60}")
    print(f"USER: {user_query}")
    print(f"{'='*60}")

    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash-lite",
        tools=[tools],
        system_instruction=(
            "You are a helpful AI agent with access to real-time tools. "
            "Always use tools to get accurate real information. "
            "Never make up answers — use search_web or get_weather for real data. "
            "Think step by step and use tools when needed."
        )
    )

    chat = model.start_chat(enable_automatic_function_calling=False)

    def safe_send(payload):
        try:
            return chat.send_message(payload)
        except ResourceExhausted as e:
            print("\n⚠️ Gemini API quota reached. Please wait and try again.")
            print(f"Details: {e}")
            return None
        except NotFound as e:
            print("\n⚠️ Configured Gemini model is unavailable for this API key/version.")
            print(f"Details: {e}")
            return None
        except Exception as e:
            print(f"\n⚠️ Model call failed: {e}")
            return None

    response = safe_send(user_query)
    if response is None:
        return "Unable to process request due to model/API issue."

    step = 1

    while True:
        print(f"\n[STEP {step}] Thinking...")

        tool_calls = []
        for part in response.parts:
            if hasattr(part, "function_call") and part.function_call.name:
                tool_calls.append(part.function_call)

        if not tool_calls:
            final_answer = response.text
            print(f"\n✅ FINAL ANSWER: {final_answer}")
            return final_answer

        print(f"[STEP {step}] Using tools:")
        tool_results = []

        for tool_call in tool_calls:
            tool_name = tool_call.name
            tool_args = dict(tool_call.args)

            print(f"  → Tool: {tool_name}")
            print(f"  → Input: {tool_args}")

            result = TOOLS[tool_name](**tool_args) if tool_name in TOOLS else f"Unknown tool: {tool_name}"
            print(f"  → Result: {result}")

            tool_results.append(
                genai.protos.Part(
                    function_response=genai.protos.FunctionResponse(
                        name=tool_name,
                        response={"result": result}
                    )
                )
            )

        response = safe_send(tool_results)
        if response is None:
            return "Unable to continue due to model/API issue."
        step += 1

# ── INTERACTIVE MODE ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🤖 ReAct Agent Ready! (Powered by Gemini + Real Tools)")
    print("─" * 50)
    print("🧮 Calculator  — real math")
    print("🌤️  Weather     — real live weather anywhere")
    print("🔍 Search      — real DuckDuckGo web search")
    print("📅 Date/Time   — current date and time")
    print("─" * 50)
    print("Type 'exit' to quit\n")

    while True:
        try:
            query = input("You: ").strip()
        except EOFError:
            print("\nGoodbye!")
            break
        if query.lower() == "exit":
            print("Goodbye!")
            break
        if query == "":
            continue
        run_agent(query)
        print()