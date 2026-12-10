"""Official Google Gemini (google-genai) provider using Nano Banana 3."""
from __future__ import annotations

import base64
from typing import Any, Optional

from banana2mesh.auth import get_api_key
from banana2mesh.providers.base import ImageProvider

DEFAULT_GEMINI_MODEL = "gemini-nano-banana-3"


def _decode_bytes(data: Any) -> Optional[bytes]:
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        raw = data.strip()
        if raw.startswith("data:") and "," in raw:
            raw = raw.split(",", 1)[1]
        return base64.b64decode(raw)
    return None


def _extract_interaction_image_bytes(interaction: Any) -> bytes:
    """Extract PNG image bytes from a v1beta interactions.create response."""
    outputs = getattr(interaction, "outputs", None)
    if outputs is None and isinstance(interaction, dict):
        outputs = interaction.get("outputs")
    for item in outputs or []:
        if isinstance(item, dict):
            item_type = str(item.get("type", "")).lower()
            mime = str(item.get("mime_type", "")).lower()
            if item_type == "image" or mime.startswith("image/"):
                raw = _decode_bytes(item.get("data"))
                if raw:
                    return raw
            inline = item.get("inline_data")
            if isinstance(inline, dict):
                raw = _decode_bytes(inline.get("data"))
                if raw:
                    return raw
        else:
            item_type = str(getattr(item, "type", "")).lower()
            mime = str(getattr(item, "mime_type", "")).lower()
            if item_type == "image" or mime.startswith("image/"):
                raw = _decode_bytes(getattr(item, "data", None))
                if raw:
                    return raw
            inline = getattr(item, "inline_data", None)
            if inline is not None:
                raw = _decode_bytes(getattr(inline, "data", None))
                if raw:
                    return raw
            # Some SDK versions wrap parts under content
            content = getattr(item, "content", None)
            for part in getattr(content, "parts", None) or []:
                p_inline = getattr(part, "inline_data", None)
                if p_inline is not None:
                    raw = _decode_bytes(getattr(p_inline, "data", None))
                    if raw:
                        return raw
    raise RuntimeError("Gemini interactions response did not contain image bytes.")


def _extract_generate_content_image_bytes(response: Any) -> bytes:
    """Extract image bytes from a generate_content response."""
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline else None
            raw = _decode_bytes(data)
            if raw:
                return raw
    raise RuntimeError("Gemini generate_content response did not contain image bytes.")


class GeminiProvider(ImageProvider):
    """Official google-genai SDK provider for Nano Banana 3 (native RGBA + conditioned passes)."""

    name = "gemini"
    description = "Google Gemini API via official google-genai SDK (native RGBA alpha via v1beta interactions)."
    requires_api_key = True
    default_model = DEFAULT_GEMINI_MODEL

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self.model = model or DEFAULT_GEMINI_MODEL
        resolved_key = api_key or get_api_key("gemini")
        if not resolved_key:
            raise RuntimeError(
                "Gemini API key not configured. Run `banana2mesh auth set gemini` "
                "or set the GEMINI_API_KEY environment variable."
            )
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai is not installed. Run `pip install google-genai`."
            ) from exc
        self._client = genai.Client(api_key=resolved_key)

    def generate_albedo(
        self,
        prompt: str,
        aspect: str,
        image_size: str,
        transparent: bool = True,
        thinking_level: str = "medium",
    ) -> bytes:
        response_format: dict[str, Any] = {
            "type": "image",
            "mime_type": "image/png",
            "image_size": image_size,
            "aspect_ratio": aspect,
        }
        if transparent:
            response_format["background"] = "transparent"

        interaction = self._client.interactions.create(
            api_version="v1beta",
            model=self.model,
            input=prompt,
            generation_config={"thinking_level": thinking_level},
            response_format=response_format,
        )
        return _extract_interaction_image_bytes(interaction)

    def generate_conditioned(
        self,
        ref_png: bytes,
        prompt: str,
        aspect: str,
        image_size: str,
        thinking_level: str = "medium",
    ) -> bytes:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "response_modalities": ["IMAGE"],
            "image_config": types.ImageConfig(
                aspect_ratio=aspect,
                image_size=image_size,
            ),
        }
        try:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        except Exception:
            pass

        resp = self._client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=ref_png, mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        return _extract_generate_content_image_bytes(resp)
