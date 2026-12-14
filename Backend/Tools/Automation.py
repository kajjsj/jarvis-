from AppOpener import close, open as appopen
from webbrowser import open as webopen
from pywhatkit.misc import search, playonyt
from dotenv import dotenv_values
from bs4 import BeautifulSoup
from rich import print
from groq import Groq
import webbrowser
import subprocess
import requests
import keyboard
import asyncio
import os
import re
from pathlib import Path

# Load environment variables from .env file
env_vars = dotenv_values(".env")
GROQ_API_KEY = env_vars.get("GROQ_API_KEY")
Username = env_vars.get("Username") or "User"

classes = [
    "zCubwf", "hgKElc", "LTKOO SY7ric", "Z0LcW", "gsrt vk_bk FzvWSb YwPhnf", "pclqee",
    "tw-Data-text tw-text-small tw-ta", "IZ6rdc", "O5uR6d LTKOO", "vlzY6d",
    "webanswers-webanswers_table___webanswers-table", "dDoNo ikb4Bb gsrt", "sXLaOe",
    "LWkfKe", "VQF4g", "qv3Wpe", "kno-rdesc", "SPZz6b"
]

# Define a user agent for making web requests
useragent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/100.0.4896.75 Safari/537.36'

# Initialize Groq client with the API key
client = Groq(api_key=GROQ_API_KEY)

professional_resposnse = [
    "your satisfaction is my top priority: feel free to reach out if there's anything else i can help you with,",
    "I'm at your serives for any additional questions or support you may need-dont't hesitate to ask."
]

# List to store chatbot messages with explicit typing to satisfy Groq SDK overloads
messages: list = []

# System message to provide context to the chatbot
SystemChatBot: list = [{"role": "system", "content": f"Hello, I am {Username}, You're a content writer. You have to write content like letters, codes, applications, essays, notes, songs, poems, etc."}]


def _resolve_contained_path(
    raw_name: str,
    base_dir: Path = Path("Data/workspace"),
    *,
    default_stem: str = "untitled",
    default_ext: str = ".txt",
) -> Path:
    """
    Safely resolves a user/model-supplied filename against a canonical root directory.
    Prevents path traversal (../), drive/root overrides, and symlink escapes.
    """
    root = base_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    cleaned = (raw_name or "").strip().replace("\\", "/")
    # Strip optional leading base folder prefix (e.g., "Data/workspace/" or "Data/")
    for prefix in ("data/workspace/", "workspace/", "data/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break

    # Sanitize segments: replace invalid chars with '_', strip leading/trailing dots
    parts = [
        re.sub(r"[^A-Za-z0-9._-]+", "_", seg).strip("._")
        for seg in cleaned.split("/")
        if seg and seg not in (".", "..")
    ]
    parts = [p for p in parts if p]
    
    if not parts:
        parts = [f"{default_stem}{default_ext}"]
    elif default_ext and not Path(parts[-1]).suffix:
        parts[-1] = f"{parts[-1]}{default_ext}"

    candidate = (root / Path(*parts)).resolve()
    
    # Strict containment check
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError(f"Path escapes allowed root '{root}': {candidate}")

    # Guard against symlinked parent segments pointing outside root
    cur = root
    for part in candidate.relative_to(root).parts:
        cur = cur / part
        if cur.is_symlink() and not cur.resolve().is_relative_to(root):
            raise ValueError(f"Symlink escapes allowed root '{root}': {cur}")

    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


# Function to perform a Google search
def GoogleSearch(Topic):
    search(Topic)
    return True


# Function to generate content using AI and save to file
def Content(Topic):
    # Nested function to open a file in Notepad
    def OpenNotepad(File):
        default_text_editor = 'notepad.exe'
        subprocess.Popen([default_text_editor, str(File)])

    # Nested function to generate content using AI
    def ContentWriterAI(prompt):
        messages.append({"role": "user", "content": f"{prompt}"})
        completion = client.chat.completions.create(
            model="mixtral-8x7b-32768",
            messages=SystemChatBot + messages,
            max_tokens=2048,
            temperature=0.7,
            top_p=1,
            stream=True,
            stop=None
        )
        Answer = ""
        # Process streamed response chunks
        for chunk in completion:
            if chunk.choices[0].delta.content:
                Answer += chunk.choices[0].delta.content
        Answer = Answer.replace("</s>", "")
        messages.append({"role": "assistant", "content": Answer})
        return Answer

    Topic = Topic.replace("content ", "")
    ContentByAI = ContentWriterAI(Topic)
    
    # --- SECURE FILE WRITE ---
    # Resolve the topic into a safe path contained strictly within Data/workspace
    safe_path = _resolve_contained_path(Topic, Path("Data/workspace"))
    
    with open(safe_path, "w", encoding="utf-8") as file:
        file.write(ContentByAI)
        
    OpenNotepad(safe_path)
    return True


def YouTubeSearch(Topic):
    Url4Search = f"https://www.youtube.com/results?search_query={Topic}"
    webbrowser.get('chrome').open(Url4Search)
    return True


def PlayYouTube(query):
    playonyt(query)
    return True


def OpenApp(app, sess=requests.session()):
    try:
        appopen(app, match_closest=True, output=True, throw_error=True)
        return True
    except:
        def extract_links(html):
            if html is None:
                return []
            soup = BeautifulSoup(html, 'html.parser')
            links = []
            for link in soup.find_all('a', href=True):
                href = link['href']
                # Safely handle list/multi-valued attributes without importing unknown symbols
                if isinstance(href, list):
                    href = "".join(href)
                href_str = str(href) if href else ""
                if href_str and href_str.startswith("/url?q="):
                    href_str = href_str.split("/url?q=")[1].split("&")[0]
                    if "http" in href_str and "google.com" not in href_str:
                        links.append(href_str)
            return links

        def search_google(query):
            url = f"https://www.google.com/search?q={query}"
            headers = {"User-Agent": useragent}
            response = sess.get(url, headers=headers)
            return response.text if response.status_code == 200 else None

        html = search_google(app)
        if html:
            links = extract_links(html)
            if links:
                try:
                    webbrowser.get('chrome').open(links[0])
                    return True
                except Exception as e:
                    return False
        return False


def CloseApp(app):
    if "chrome" in app:
        pass
    else:
        try:
            close(app, match_closest=True, output=True, throw_error=True)
            return True
        except:
            return False


def System(command):
    if command == "mute":
        keyboard.press_and_release("volume mute")
    elif command == "unmute":
        keyboard.press_and_release("volume unmute")
    elif command == "volume up":
        keyboard.press_and_release("volume up")
    elif command == "volume down":
        keyboard.press_and_release("volume down")
    return True


async def TranslateAndExecute(commands: list[str]):
    funcs = []
    for command in commands:
        if command.startswith("open "):
            if "open it" in command or "open file" in command:
                pass
            else:
                fun = asyncio.to_thread(OpenApp, command.removeprefix("open "))
                funcs.append(fun)
        elif command.startswith("close "):
            fun = asyncio.to_thread(CloseApp, command.removeprefix("close "))
            funcs.append(fun)
        elif command.startswith("play "):
            fun = asyncio.to_thread(PlayYouTube, command.removeprefix("play "))
            funcs.append(fun)
        elif command.startswith("content "):
            fun = asyncio.to_thread(Content, command.removeprefix("content "))
            funcs.append(fun)
        elif command.startswith("google search "):
            fun = asyncio.to_thread(GoogleSearch, command.removeprefix("google search "))
            funcs.append(fun)
        elif command.startswith("youtube search "):
            fun = asyncio.to_thread(YouTubeSearch, command.removeprefix("youtube search "))
            funcs.append(fun)
        elif command.startswith("system "):
            fun = asyncio.to_thread(System, command.removeprefix("system "))
            funcs.append(fun)
            
    results = await asyncio.gather(*funcs)
    for result in results:
        yield result


async def Automation(commands: list[str]):
    async for _ in TranslateAndExecute(commands):
        pass
    return True