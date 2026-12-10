"""Abstract base class for pluggable Banana2Mesh image generation providers."""
from __future__ import annotations

from abc import ABC, abstractmethod


class ImageProvider(ABC):
    """Interface implemented by all Banana2Mesh multi-view image providers."""

    name: str = "base"
    description: str = ""
    requires_api_key: bool = True
    default_model: str = ""

    @abstractmethod
    def generate_albedo(
        self,
        prompt: str,
        aspect: str,
        image_size: str,
        transparent: bool = True,
        thinking_level: str = "medium",
    ) -> bytes:
        """Generate the orthographic multi-view Albedo turnaround PNG bytes."""

    @abstractmethod
    def generate_conditioned(
        self,
        ref_png: bytes,
        prompt: str,
        aspect: str,
        image_size: str,
        thinking_level: str = "medium",
    ) -> bytes:
        """Generate an image-conditioned pass (Normal or Depth) aligned to ref_png."""
