"""Provider registry for Banana2Mesh."""
from __future__ import annotations

from typing import Any, Dict, List, Type

from banana2mesh.auth import auth_status
from banana2mesh.providers.base import ImageProvider
from banana2mesh.providers.gemini import GeminiProvider
from banana2mesh.providers.local import LocalProvider
from banana2mesh.providers.omni_toolkit import OmniToolkitProvider, is_omni_available
from banana2mesh.providers.openrouter import OpenRouterProvider

PROVIDER_REGISTRY: Dict[str, Type[ImageProvider]] = {
    "gemini": GeminiProvider,
    "openrouter": OpenRouterProvider,
    "omni-toolkit": OmniToolkitProvider,
    "local": LocalProvider,
}

DEFAULT_PROVIDER = "gemini"


def get_provider(name: str, **kwargs: Any) -> ImageProvider:
    """Instantiate a registered image provider by name."""
    key = name.strip().lower()
    if key not in PROVIDER_REGISTRY:
        valid = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider '{name}'. Available providers: {valid}")
    cls = PROVIDER_REGISTRY[key]
    return cls(**kwargs)


def list_providers() -> List[Dict[str, Any]]:
    """Return metadata and readiness status for all registered providers."""
    creds = auth_status(["gemini", "openrouter"])
    items: List[Dict[str, Any]] = []
    for name, cls in PROVIDER_REGISTRY.items():
        if name in creds:
            configured = bool(creds[name]["configured"])
            available = True
            auth_source = creds[name]["source"]
        elif name == "omni-toolkit":
            available = is_omni_available()
            configured = available
            auth_source = "dpapi-vault" if available else "unavailable"
        else:
            available = True
            configured = True
            auth_source = "none"

        items.append(
            {
                "name": name,
                "description": cls.description,
                "default_model": cls.default_model,
                "requires_api_key": cls.requires_api_key,
                "available": available,
                "configured": configured,
                "auth_source": auth_source,
            }
        )
    return items


__all__ = [
    "DEFAULT_PROVIDER",
    "ImageProvider",
    "GeminiProvider",
    "OpenRouterProvider",
    "OmniToolkitProvider",
    "LocalProvider",
    "PROVIDER_REGISTRY",
    "get_provider",
    "list_providers",
]
