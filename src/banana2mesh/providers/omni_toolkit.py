"""Optional local omni-toolkit provider adapter (zero hard dependency for OSS users)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

from banana2mesh.providers.base import ImageProvider
from banana2mesh.providers.gemini import (
    DEFAULT_GEMINI_MODEL,
    _extract_generate_content_image_bytes,
)

def resolve_omni_root() -> Optional[Path]:
    """Return the omni_media root path if OMNI_MEDIA_ROOT is set and exists on disk."""
    env_root = os.environ.get("OMNI_MEDIA_ROOT")
    if env_root:
        candidate = Path(env_root)
        if candidate.exists():
            return candidate
    return None


def is_omni_available() -> bool:
    """Return True if local omni_media package directory is present on disk."""
    root = resolve_omni_root()
    return root is not None and (root / "omni_media").exists()


class OmniToolkitProvider(ImageProvider):
    """Optional local adapter using omni_media (DPAPI vault + Nano Banana 3)."""

    name = "omni-toolkit"
    description = "Optional local omni-toolkit adapter (loads omni_media from OMNI_MEDIA_ROOT if present)."
    requires_api_key = False
    default_model = DEFAULT_GEMINI_MODEL

    def __init__(self, model: Optional[str] = None, omni_root: Optional[Path] = None) -> None:
        self.model = model or DEFAULT_GEMINI_MODEL
        root = Path(omni_root) if omni_root else resolve_omni_root()
        if root is None or not (root / "omni_media").exists():
            raise RuntimeError(
                "omni-toolkit provider is not available on this machine. "
                "Set OMNI_MEDIA_ROOT to a directory containing `omni_media`, "
                "or use `--provider gemini` / `--provider openrouter`."
            )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        from omni_media.backends import BackendType, TierMode, create_genai_client
        from omni_media.pipelines import _extract_interaction_media_bytes

        resolved = create_genai_client(
            backend=BackendType.STUDIO,
            tier=TierMode.PAID,
            model_name=self.model,
        )
        self._client = resolved.client
        self._extract_interaction_media_bytes = _extract_interaction_media_bytes

    def generate_albedo(
        self,
        prompt: str,
        aspect: str,
        image_size: str,
        transparent: bool = True,
        thinking_level: str = "medium",
    ) -> bytes:
        response_format = {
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
        data = self._extract_interaction_media_bytes(interaction, expect_svg=False)
        if not data:
            raise RuntimeError("omni-toolkit did not return Albedo PNG bytes.")
        return bytes(data)

    def generate_conditioned(
        self,
        ref_png: bytes,
        prompt: str,
        aspect: str,
        image_size: str,
        thinking_level: str = "medium",
    ) -> bytes:
        from google.genai import types

        cfg_kwargs = {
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
