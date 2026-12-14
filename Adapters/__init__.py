# Adapters/__init__.py
from typing import Any

__all__ = [
    "TelegramPollingAdapter",
    "run_telegram_adapter",
    "DiscordBridge",
    "run_discord_adapter",
    "WhatsAppBridge",
    "WhatsAppWebhookServer",
    "run_whatsapp_adapter",
]


def __getattr__(name: str) -> Any:
    if name in ("TelegramPollingAdapter", "run_telegram_adapter"):
        from Adapters import telegram_adapter

        return getattr(telegram_adapter, name)
    if name in ("DiscordBridge", "run_discord_adapter"):
        from Adapters import discord_adapter

        return getattr(discord_adapter, name)
    if name in ("WhatsAppBridge", "WhatsAppWebhookServer", "run_whatsapp_adapter"):
        from Adapters import whatsapp_adapter

        return getattr(whatsapp_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")