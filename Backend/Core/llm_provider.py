import os
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

LLMCompleteFn = Callable[[str, str], str]


@dataclass
class BudgetConfig:
    max_calls: int = 100
    max_chars: int = 400_000
    local_only: bool = False


class ModelBudgetTracker:
    """Tracks model calls and character/token volume within a runtime session."""

    def __init__(self, config: Optional[BudgetConfig] = None):
        self.config = config or BudgetConfig()
        self.calls_used: int = 0
        self.chars_used: int = 0

    def can_spend(self, prompt_chars: int) -> Tuple[bool, str]:
        if self.calls_used >= self.config.max_calls:
            return False, f"Model call budget reached ({self.config.max_calls} calls)."
        if self.chars_used + prompt_chars > self.config.max_chars:
            return False, f"Model character budget reached ({self.config.max_chars} chars)."
        return True, "ok"

    def record(self, prompt_chars: int, completion_chars: int) -> None:
        self.calls_used += 1
        self.chars_used += max(0, prompt_chars) + max(0, completion_chars)


def build_litellm_reasoner(
    primary_model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    budget: Optional[ModelBudgetTracker] = None,
    local_only: Optional[bool] = None,
) -> LLMCompleteFn:
    """
    Returns an llm_complete(system_prompt, user_prompt) function using LiteLLM:
    Groq primary -> local Ollama fallback, with optional local-only & budget guardrails.
    max_tokens overrides JARVIS_MAX_TOKENS, which defaults to 800.
    """
    if max_tokens is None:
        raw_max_tokens = (os.getenv("JARVIS_MAX_TOKENS") or "800").strip()
        try:
            resolved_max_tokens = int(raw_max_tokens)
        except ValueError as exc:
            raise ValueError("JARVIS_MAX_TOKENS must be a positive integer.") from exc
    else:
        resolved_max_tokens = max_tokens
    if resolved_max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")

    groq_model = primary_model or os.getenv("JARVIS_PRIMARY_MODEL", "groq/openai/gpt-oss-120b")
    ollama_model = fallback_model or os.getenv(
        "JARVIS_FALLBACK_MODEL", "ollama/llama3.2:3b"
    )
    ollama_base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    tracker = budget or ModelBudgetTracker()
    router_holder: Dict[str, object] = {}
    router_lock = threading.Lock()
    env_local_only = (os.getenv("JARVIS_LOCAL_ONLY") or "").strip().lower() in ("1", "true", "yes")
    force_local = env_local_only if local_only is None else bool(local_only)

    def complete(system_prompt: str, user_prompt: str) -> str:
        prompt_chars = len(system_prompt or "") + len(user_prompt or "")
        allowed, reason = tracker.can_spend(prompt_chars)
        if not allowed:
            safe_reason = reason.replace('"', "'")
            return f'{{"action": "respond", "text": "Budget limit hit ({safe_reason})."}}'

        try:
            from litellm import Router
        except ImportError:
            return '{"action": "respond", "text": "LiteLLM is not installed; install litellm or pass a custom llm_complete."}'

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        deployments: List[Dict[str, object]] = []
        if groq_model:
            deployments.append(
                {
                    "model_name": "jarvis-primary",
                    "litellm_params": {"model": groq_model},
                }
            )
        if ollama_model:
            deployments.append(
                {
                    "model_name": "jarvis-local",
                    "litellm_params": {
                        "model": ollama_model,
                        "api_base": ollama_base,
                    },
                }
            )

        if not deployments:
            return '{"action": "respond", "text": "No LLM provider is configured."}'

        fallbacks = (
            [{"jarvis-primary": ["jarvis-local"]}]
            if groq_model and ollama_model and not force_local
            else []
        )
        try:
            router = router_holder.get("router")
            if router is None:
                with router_lock:
                    router = router_holder.get("router")
                    if router is None:
                        router = Router(
                            model_list=deployments,
                            fallbacks=fallbacks,
                            num_retries=1,
                            timeout=15,
                        )
                        router_holder["router"] = router
            model_alias = (
                "jarvis-local"
                if (force_local or not groq_model) and ollama_model
                else "jarvis-primary"
            )
            if force_local and not ollama_model:
                raise RuntimeError("JARVIS_LOCAL_ONLY is set but no Ollama model is configured")

            resp = router.completion(
                model=model_alias,
                messages=messages,
                temperature=temperature,
                max_tokens=resolved_max_tokens,
            )
            content = resp.choices[0].message.content
            if content and content.strip():
                cleaned = content.strip()
                tracker.record(prompt_chars, len(cleaned))
                return cleaned
            raise RuntimeError("The configured model returned an empty response")
        except Exception as exc:
            tracker.record(prompt_chars, 0)
            detail = f"{type(exc).__name__}: {exc}"
            lowered = detail.lower()
            connection_failure = any(
                marker in lowered
                for marker in (
                    "10061",
                    "connection",
                    "connectionerror",
                    "connection refused",
                    "connecterror",
                    "all attempts failed",
                    "timeout",
                    "timed out",
                )
            )
            if connection_failure:
                message = (
                    "Offline mode: could not reach the cloud model or local Ollama. "
                    "Start Ollama with `ollama serve` and ensure the configured model "
                    f"({ollama_model}) is available, or reconnect to the internet."
                )
            else:
                message = f"Model error: {detail}"
            return json_response(message)

    return complete


def json_response(message: str) -> str:
    """Encode a user-facing reasoner response as valid JSON."""
    import json

    return json.dumps({"action": "respond", "text": message}, ensure_ascii=False)
