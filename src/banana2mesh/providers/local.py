"""Offline local file provider (zero API cost)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from banana2mesh.providers.base import ImageProvider


class LocalProvider(ImageProvider):
    """Reads pre-existing local Albedo / Normal / Depth PNG files with zero API calls."""

    name = "local"
    description = "Offline provider reading pre-existing local --albedo / --normal / --depth files ($0)."
    requires_api_key = False
    default_model = "local-files"

    def __init__(
        self,
        albedo_path: Optional[Path | str] = None,
        normal_path: Optional[Path | str] = None,
        depth_path: Optional[Path | str] = None,
    ) -> None:
        self.albedo_path = Path(albedo_path) if albedo_path else None
        self.normal_path = Path(normal_path) if normal_path else None
        self.depth_path = Path(depth_path) if depth_path else None

    def generate_albedo(
        self,
        prompt: str,
        aspect: str,
        image_size: str,
        transparent: bool = True,
        thinking_level: str = "medium",
    ) -> bytes:
        if not self.albedo_path or not self.albedo_path.exists():
            raise FileNotFoundError(
                f"LocalProvider requires an existing --albedo file (got: {self.albedo_path})."
            )
        return self.albedo_path.read_bytes()

    def generate_conditioned(
        self,
        ref_png: bytes,
        prompt: str,
        aspect: str,
        image_size: str,
        thinking_level: str = "medium",
    ) -> bytes:
        low = prompt.lower()
        if "normal" in low:
            if not self.normal_path or not self.normal_path.exists():
                raise FileNotFoundError(
                    f"LocalProvider normal pass requested, but --normal file not found: {self.normal_path}"
                )
            return self.normal_path.read_bytes()
        if "depth" in low or "z-buffer" in low:
            if not self.depth_path or not self.depth_path.exists():
                raise FileNotFoundError(
                    f"LocalProvider depth pass requested, but --depth file not found: {self.depth_path}"
                )
            return self.depth_path.read_bytes()
        raise ValueError(
            "LocalProvider could not determine whether conditioned pass is normal or depth."
        )
