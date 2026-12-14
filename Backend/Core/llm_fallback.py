import os
import time
from typing import Any, Dict, List, Optional

import litellm
from litellm import Router
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

DEFAULT_GROQ_MODEL = os.environ.get(
    "JARVIS_PRIMARY_MODEL",
    os.environ.get("GROQ_MODEL", "groq/llama-3.3-70b-versatile"),
)
DEFAULT_OLLAMA_MODEL = os.environ.get(
    "JARVIS_FALLBACK_MODEL",
    os.environ.get("OLLAMA_MODEL", "ollama/llama3.2:3b"),
)
DEFAULT_OLLAMA_BASE_URL = os.environ.get(
    "OLLAMA_API_BASE",
    os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
)


def build_jarvis_llm_router(
    groq_api_key: Optional[str] = None,
    groq_model: str = DEFAULT_GROQ_MODEL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> Router:
    """Builds a LiteLLM Router that falls back from Groq to local Ollama."""
    key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip()
    model_list: List[Dict[str, Any]] = []

    if key:
        model_list.append(
            {
                "model_name": "jarvis-llm",
                "litellm_params": {
                    "model": groq_model,
                    "api_key": key,
                },
            }
        )

    model_list.append(
        {
            "model_name": "jarvis-ollama",
            "litellm_params": {
                "model": ollama_model,
                "api_base": ollama_base_url,
            },
        }
    )

    fallbacks = [{"jarvis-llm": ["jarvis-ollama"]}] if key else []
    return Router(
        model_list=model_list,
        fallbacks=fallbacks,
        num_retries=1,
        timeout=30,
    )


def _is_connection_refused_or_offline(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionRefusedError, ConnectionError, OSError, litellm.APIConnectionError)):
        return True
    err_str = str(exc).lower()
    return "10061" in err_str or "actively refused" in err_str or "connection" in err_str


def complete_jarvis_turn(
    messages: List[Dict[str, str]],
    router: Optional[Router] = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> str:
    """Completes a turn via Router (Groq -> Ollama) with a safe offline guard."""
    active_router = router or build_jarvis_llm_router(
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
    )
    local_only = (os.environ.get("JARVIS_LOCAL_ONLY") or "").strip().lower() in (
        "1", "true", "yes", "on"
    )
    target_group = (
        "jarvis-ollama"
        if local_only or not os.environ.get("GROQ_API_KEY", "").strip()
        else "jarvis-llm"
    )
    started = time.perf_counter()
    print(f"[TIMING] llm target={target_group} started", flush=True)

    try:
        response = active_router.completion(
            model=target_group,
            messages=messages,
            stream=False,
        )
        elapsed = time.perf_counter() - started
        served_by = getattr(response, "model", None) or response.get("model", "unknown")
        print(
            f"[TIMING] llm target={target_group} router_completion={elapsed:.2f}s "
            f"served_by={served_by}",
            flush=True,
        )
        return response["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(f"[TIMING] llm target={target_group} router_error_after={elapsed:.2f}s", flush=True)
        if _is_connection_refused_or_offline(exc):
            # If Groq failed offline and Router didn't already use Ollama, try Ollama directly once
            if target_group != "jarvis-ollama":
                try:
                    local_started = time.perf_counter()
                    local_resp = active_router.completion(
                        model="jarvis-ollama",
                        messages=messages,
                        stream=False,
                    )
                    print(
                        f"[TIMING] llm target=jarvis-ollama direct_fallback="
                        f"{time.perf_counter() - local_started:.2f}s",
                        flush=True,
                    )
                    return local_resp["choices"][0]["message"]["content"].strip()
                except Exception as local_exc:
                    print(
                        f"[TIMING] llm target=jarvis-ollama fallback_error_after="
                        f"{time.perf_counter() - local_started:.2f}s",
                        flush=True,
                    )
                    exc = local_exc

            if _is_connection_refused_or_offline(exc):
                return (
                    f"Local LLM server ({ollama_base_url}) is not reachable (connection refused). "
                    "Start Ollama (`ollama serve` or the Ollama app) to enable offline replies."
                )
        raise
