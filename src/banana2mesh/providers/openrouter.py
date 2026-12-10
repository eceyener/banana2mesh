"""OpenRouter HTTP image generation provider (zero extra HTTP dependencies)."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from banana2mesh.auth import get_api_key
from banana2mesh.providers.base import ImageProvider

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "google/gemini-3-pro-image-preview"
_DATA_URL_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=\s]+)")


def _ensure_png(raw: bytes) -> bytes:
    """Convert arbitrary image bytes (JPEG/WebP/PNG) to PNG bytes when Pillow is available."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return raw
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return raw


def _decode_data_url_or_b64(value: str) -> Optional[bytes]:
    s = value.strip()
    if s.startswith("data:") and "," in s:
        return base64.b64decode(s.split(",", 1)[1])
    if s.startswith("http://") or s.startswith("https://"):
        req = urllib.request.Request(s, headers={"User-Agent": "banana2mesh/0.2.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()
    m = _DATA_URL_RE.search(s)
    if m:
        return base64.b64decode(m.group(1))
    return None


def _extract_openrouter_image(payload: dict[str, Any]) -> bytes:
    choices = payload.get("choices") or []
    for choice in choices:
        msg = choice.get("message") or {}
        # OpenRouter standard multimodal image output array: message.images
        for img in msg.get("images") or []:
            if isinstance(img, dict):
                url = (img.get("image_url") or {}).get("url") or img.get("url") or img.get("b64_json")
                if isinstance(url, str):
                    if img.get("b64_json") and not url.startswith("data:"):
                        return _ensure_png(base64.b64decode(url))
                    decoded = _decode_data_url_or_b64(url)
                    if decoded:
                        return _ensure_png(decoded)
            elif isinstance(img, str):
                decoded = _decode_data_url_or_b64(img)
                if decoded:
                    return _ensure_png(decoded)

        # Fallback: content list or string containing inline image data URL
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("image_url", "output_image", "image"):
                    url = (part.get("image_url") or {}).get("url") or part.get("url")
                    if isinstance(url, str):
                        decoded = _decode_data_url_or_b64(url)
                        if decoded:
                            return _ensure_png(decoded)
                if "inline_data" in part and isinstance(part["inline_data"], dict):
                    data = part["inline_data"].get("data")
                    if isinstance(data, str):
                        return _ensure_png(base64.b64decode(data))
        elif isinstance(content, str):
            decoded = _decode_data_url_or_b64(content)
            if decoded:
                return _ensure_png(decoded)

    err_msg = payload.get("error")
    if err_msg:
        raise RuntimeError(f"OpenRouter returned an error: {err_msg}")
    raise RuntimeError(
        "OpenRouter response did not include an image. "
        "Ensure the selected model supports image output (e.g. google/gemini-3-pro-image-preview)."
    )


class OpenRouterProvider(ImageProvider):
    """OpenRouter HTTP adapter using stdlib urllib.request."""

    name = "openrouter"
    description = "OpenRouter API adapter (configurable model via OPENROUTER_IMAGE_MODEL or --model)."
    requires_api_key = True
    default_model = DEFAULT_OPENROUTER_MODEL

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 180,
    ) -> None:
        self.model = model or os.environ.get("OPENROUTER_IMAGE_MODEL") or DEFAULT_OPENROUTER_MODEL
        self.timeout = timeout
        resolved_key = api_key or get_api_key("openrouter")
        if not resolved_key:
            raise RuntimeError(
                "OpenRouter API key not configured. Run `banana2mesh auth set openrouter` "
                "or set the OPENROUTER_API_KEY environment variable."
            )
        self._api_key = resolved_key

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        raw = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/banana2mesh/banana2mesh",
            "X-Title": "Banana2Mesh",
        }
        req = urllib.request.Request(OPENROUTER_API_URL, data=raw, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(
                f"OpenRouter HTTP {exc.code} for model '{self.model}': {detail or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenRouter network error: {exc.reason}") from exc

    def generate_albedo(
        self,
        prompt: str,
        aspect: str,
        image_size: str,
        transparent: bool = True,
        thinking_level: str = "medium",
    ) -> bytes:
        full_prompt = prompt
        if transparent:
            full_prompt = (
                f"{prompt}\n\n"
                "NOTE: Output a clean transparent PNG background (or pure uniform solid background "
                "if alpha is unavailable) with crisp un-aliased silhouettes."
            )
        payload = {
            "model": self.model,
            "modalities": ["image", "text"],
            "image_config": {
                "aspect_ratio": aspect,
                "image_size": image_size,
            },
            "messages": [{"role": "user", "content": full_prompt}],
        }
        return _extract_openrouter_image(self._post(payload))

    def generate_conditioned(
        self,
        ref_png: bytes,
        prompt: str,
        aspect: str,
        image_size: str,
        thinking_level: str = "medium",
    ) -> bytes:
        b64 = base64.b64encode(ref_png).decode("ascii")
        payload = {
            "model": self.model,
            "modalities": ["image", "text"],
            "image_config": {
                "aspect_ratio": aspect,
                "image_size": image_size,
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        return _extract_openrouter_image(self._post(payload))
