import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

# 1. LLM Setup
# Fixed: gemini-3.1 does not exist. Using gemini-1.5-flash (stable & fast)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# 2. Tools
# Fixed: @tools (plural) -> @tool (singular). @tools is not a decorator!
search_api = DuckDuckGoSearchRun()

@tool
def calculator(expression: str) -> str:
    """Useful for math calculations. Input must be a valid Python mathematical expression."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

@tool
def search_internet(query: str) -> str:
    """Useful for searching the internet for latest news and information. Input: a search query string."""
    return search_api.run(query)

tools = [search_internet, calculator]

# 3. Create Agent
current_date = datetime.now().strftime("%B %d, %Y")

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=f"You are a helpful assistant. Today's date is {current_date}. When asked about current events, search for information from 2025 and 2026. Use tools when needed."
)

# 4. Run Loop
print(f"--- Agent Active (Today: {current_date}) ---")
while True:
    user_input = input("\nASK : ")
    if user_input.lower() in ["exit", "stop", "quit"]:
        break
    if not user_input.strip():
        continue
    try:
        result = agent.invoke({"messages": [("user", user_input)]})
        # Extract the last message (AI's final answer)
        last_message = result["messages"][-1]
        # Handle both string and list content formats from Gemini
        content = last_message.content
        if isinstance(content, list):
            # Gemini sometimes returns a list of content blocks
            text = " ".join(block.get("text", "") for block in content if isinstance(block, dict))
        else:
            text = content
        print(f"\nAI: {text}\n")
    except Exception as e:
        print(f"\nError: {e}\n")