try:
    from ddgs import DDGS
except Exception:
    DDGS = None

try:
    from tavily import TavilyClient
except Exception:
    TavilyClient = None

try:
    from googlesearch import search
except Exception:
    search = None

try:
    from groq import Groq
except Exception:
    Groq = None
from json import load, dump
import datetime
from dotenv import dotenv_values

env_vars = dotenv_values(".env")

Username = env_vars.get("Username")
AssistantName = env_vars.get("AssistantName")
GROQ_API_KEY = env_vars.get("GROQ_API_KEY")

try:
    client = Groq(api_key=GROQ_API_KEY) if (Groq is not None and GROQ_API_KEY) else None
except Exception:
    client = None

System = f"""Hello, I am {Username}, You are a very accurate and advanced AI chatbot named {AssistantName} which has real-time up-to-date information from the internet.
*** Provide Answers In a Professional Way, make sure to add full stops, commas, question marks, and use proper grammar.***
*** Just answer the question from the provided data in a professional way. ***"""

try:
    with open(r"Data\ChatLog.json", "r") as f:
        messages = load(f)
except Exception:
    messages = []


def GoogleSearch(query):
    if DDGS is not None:
        try:
            results = list(DDGS().text(query, max_results=5))
        except Exception:
            results = []
        if results:
            Answer = f"The search results for '{query}' are:\n[start]\n"
            for r in results:
                Answer += f"Title: {r.get('title', '')}\nDescription: {r.get('body', '')}\n\n"
            Answer += "[end]"
            return Answer
    if search is None:
        return (
            "Web search unavailable: install a search backend with "
            "pip install ddgs (preferred) or pip install googlesearch-python"
        )
    try:
        results = list(search(query, advanced=True, num_results=5))
    except Exception as exc:
        return f"Web search error: {exc}"
    Answer = f"The search results for '{query}' are:\n[start]\n"

    for i in results:
        title = getattr(i, 'title', str(i))
        description = getattr(i, 'description', '')
        Answer += f"Title: {title}\nDescription: {description}\n\n"

    Answer += "[end]"
    return Answer

def AnswerModifier(Answer):
    lines = Answer.splitlines()  # Fixed: splitlines takes no arguments
    non_empty_lines = [line for line in lines if line.strip()]
    modified_answer = '\n'.join(non_empty_lines)
    return modified_answer

systemChatBot = [
    {"role": "system", "content": System},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello! How can I help you?"}
]

def Information():
    data = ""
    current_date_time = datetime.datetime.now()
    day = current_date_time.strftime("%A")
    date = current_date_time.strftime("%d")
    month = current_date_time.strftime("%B")
    year = current_date_time.strftime("%Y")
    hour = current_date_time.strftime("%H")
    minute = current_date_time.strftime("%M")
    second = current_date_time.strftime("%S")
    data += f"use this Real-time information if needed:\n"
    data += f"Day: {day}\n"
    data += f"Date: {date}\n"
    data += f"Month: {month}\n"
    data += f"Year: {year}\n"
    data += f"Time: {hour}hours, {minute}minutes, {second}seconds\n"
    return data


def RealtimeSearchEngine(Prompt):
    global SystemChatBot, messages

    try:
        with open(r"Data\ChatLog.json", "r") as f:
            messages = load(f)
    except Exception:
        messages = []
    messages.append({"role": "user", "content": Prompt})

    search_results = GoogleSearch(Prompt)
    systemChatBot.append({"role": "user", "content": search_results})

    Answer = ""
    if client is None:
        Answer = search_results
    else:
        try:
            completion = client.chat.completions.create(
                model="openai/gpt-oss-20b",  # Matches the working self-serve model in Chatbot.py
                messages=systemChatBot + [{"role": "user", "content": Information()}] + messages,
                max_tokens=2000,
                temperature=0.7,
                top_p=1,
                stream=True,
                stop=None
            )

            for chunks in completion:
                if chunks.choices[0].delta.content:
                    Answer += chunks.choices[0].delta.content
        except Exception as exc:
            Answer = search_results

    Answer = Answer.strip().replace("</s>", "")
    messages.append({"role": "assistant", "content": Answer})

    try:
        with open(r"Data\ChatLog.json", "w") as f:
            dump(messages, f, indent=4)
    except Exception:
        pass

    systemChatBot.pop()
    return AnswerModifier(Answer)

if __name__ == "__main__":
    while True:
        prompt = input("Enter your query ")
        print(RealtimeSearchEngine(prompt))
