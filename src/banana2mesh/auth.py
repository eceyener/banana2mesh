"""Cross-platform OS keyring + environment variable credential management."""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

SERVICE_NAME = "banana2mesh"

PROVIDER_ENV_VARS: Dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def env_var_for_provider(provider: str) -> str:
    """Return the environment variable name for a given provider."""
    key = provider.strip().lower()
    if key in PROVIDER_ENV_VARS:
        return PROVIDER_ENV_VARS[key]
    normalized = "".join(ch if ch.isalnum() else "_" for ch in key).upper()
    return f"{normalized}_API_KEY"


def mask_key(key: Optional[str]) -> Optional[str]:
    """Return a safe masked representation of an API key (e.g. 'AIza...9f3k')."""
    if not key:
        return None
    s = key.strip()
    if len(s) <= 8:
        return "*" * max(4, len(s))
    return f"{s[:4]}...{s[-4:]}"


def get_api_key(provider: str) -> Optional[str]:
    """Retrieve API key for provider: environment variable first, then OS keyring."""
    norm = provider.strip().lower()
    env_name = env_var_for_provider(norm)
    env_val = os.environ.get(env_name)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        stored = keyring.get_password(SERVICE_NAME, norm)
        if stored and stored.strip():
            return stored.strip()
    except KeyringError:
        return None
    return None


def set_api_key(provider: str, key: str) -> str:
    """Store an API key in the OS keyring and return its masked form."""
    norm = provider.strip().lower()
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("API key cannot be empty.")
    keyring.set_password(SERVICE_NAME, norm, cleaned)
    return mask_key(cleaned) or "****"


def delete_api_key(provider: str) -> bool:
    """Delete an API key from the OS keyring. Returns True if removed, False if absent."""
    norm = provider.strip().lower()
    try:
        keyring.delete_password(SERVICE_NAME, norm)
        return True
    except PasswordDeleteError:
        return False


def auth_status(providers: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Return safe, masked credential status for each provider (never plaintext)."""
    targets = list(providers) if providers is not None else list(PROVIDER_ENV_VARS.keys())
    result: Dict[str, Dict[str, Any]] = {}
    for prov in targets:
        norm = prov.strip().lower()
        env_name = env_var_for_provider(norm)
        env_val = (os.environ.get(env_name) or "").strip()
        if env_val:
            result[norm] = {
                "configured": True,
                "source": "env",
                "env_var": env_name,
                "masked_key": mask_key(env_val),
            }
            continue

        stored: Optional[str] = None
        keyring_error: Optional[str] = None
        try:
            stored = keyring.get_password(SERVICE_NAME, norm)
        except KeyringError as exc:
            keyring_error = str(exc)

        if stored and stored.strip():
            result[norm] = {
                "configured": True,
                "source": "keyring",
                "env_var": env_name,
                "masked_key": mask_key(stored),
            }
        else:
            entry: Dict[str, Any] = {
                "configured": False,
                "source": "none",
                "env_var": env_name,
                "masked_key": None,
            }
            if keyring_error:
                entry["keyring_warning"] = keyring_error
            result[norm] = entry
    return result
