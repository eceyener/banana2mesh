"""Standardized multi-view orthographic prompt templates for Banana2Mesh."""
from __future__ import annotations

from typing import Dict, Optional


def aspect_for_layout(layout: str) -> str:
    """Return the canonical aspect ratio for a turnaround layout."""
    return "3:2" if layout == "6view" else "1:1"


def build_albedo_prompt(subject: str, layout: str = "6view") -> str:
    """Build the unlit orthographic RGBA turnaround Albedo prompt."""
    if layout == "6view":
        grid_desc = (
            "Exact 3x2 equal orthographic turnaround grid (3 columns, 2 rows) on a completely transparent background "
            "with NO grid lines, NO borders, NO text labels, NO shadows, NO floor reflections:\n"
            "- Row 1, Col 1 (Top-Left): Exact FRONT orthographic view (+Z).\n"
            "- Row 1, Col 2 (Top-Center): Exact RIGHT orthographic view (+X, rotated 90 degrees clockwise from Front).\n"
            "- Row 1, Col 3 (Top-Right): Exact BACK orthographic view (-Z, exact opposite of Front).\n"
            "- Row 2, Col 1 (Bottom-Left): Exact LEFT orthographic view (-X, exact opposite of Right).\n"
            "- Row 2, Col 2 (Bottom-Center): Exact TOP-DOWN orthographic view (+Y, front side facing bottom of tile).\n"
            "- Row 2, Col 3 (Bottom-Right): Exact BOTTOM-UP orthographic view (-Y, front side facing top of tile)."
        )
    else:
        grid_desc = (
            "Exact 2x2 equal orthographic turnaround grid on a completely transparent background "
            "with NO grid lines, NO borders, NO text labels, NO shadows, NO floor reflections:\n"
            "- Top-Left: Exact FRONT orthographic view (+Z).\n"
            "- Top-Right: Exact RIGHT orthographic view (+X, rotated 90 degrees from Front).\n"
            "- Bottom-Left: Exact BACK orthographic view (-Z, exact opposite of Front).\n"
            "- Bottom-Right: Exact TOP-DOWN orthographic view (+Y, looking straight down)."
        )

    return (
        f"Clean studio-grade orthographic 3D asset model sheet of: {subject.strip()}.\n\n"
        f"{grid_desc}\n\n"
        "CRITICAL GEOMETRIC & LIGHTING CONSTRAINTS:\n"
        "- Strictly orthographic parallel projection (ZERO perspective foreshortening).\n"
        "- Identical scale, identical vertical alignment, and consistent 3D proportions across ALL views.\n"
        "- Flat, even, diffuse unlit albedo lighting (no harsh specular highlights, no cast shadows, no ambient dark vignette) "
        "so surface colors are clean for 3D texture projection.\n"
        "- Solid, well-defined, closed 3D form with clear silhouette edges."
    )


def build_normal_prompt(layout: str = "6view") -> str:
    """Build the pixel-registered OpenGL camera-space normal map prompt."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    return (
        f"Convert this exact {grid_name} orthographic turnaround sheet into a PIXEL-EXACT OpenGL Camera-Space Surface Normal Map.\n\n"
        "CRITICAL REGISTRATION RULES:\n"
        f"- Preserve the EXACT pixel coordinates, silhouette, scale, and {grid_name} grid layout of every view. "
        "Do NOT shift, resize, crop, rotate, or alter ANY silhouette edge by even 1 pixel.\n"
        "- NO text, NO borders, NO grid lines, NO lighting/shading, NO albedo colors.\n"
        "- Encode surface normals per-view in each view's own camera space: RGB = (N * 0.5 + 0.5) where:\n"
        "  * Camera-facing (+Z): lavender-blue RGB(128, 128, 255)\n"
        "  * Right-facing (+X): pink/red RGB(255, 128, 128)\n"
        "  * Left-facing (-X): cyan/teal RGB(0, 128, 128)\n"
        "  * Up-facing (+Y): bright green RGB(128, 255, 128)\n"
        "  * Down-facing (-Y): magenta/purple RGB(128, 0, 128)\n"
        "- Fill the ENTIRE background outside the silhouettes with pure flat neutral normal lavender-blue RGB(128, 128, 255).\n"
        "- Include smooth accurate 3D curvature and crisp fine normal bevels for surface details."
    )


def build_depth_prompt(layout: str = "6view") -> str:
    """Build the pixel-registered linear orthographic depth map prompt."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    return (
        f"Convert this exact {grid_name} orthographic turnaround sheet into a PIXEL-EXACT Linear Orthographic Depth Map (Z-buffer).\n\n"
        "CRITICAL REGISTRATION RULES:\n"
        f"- Preserve the EXACT pixel coordinates, silhouette, scale, and {grid_name} grid layout of every view. "
        "Do NOT shift, resize, crop, rotate, or alter ANY silhouette edge by even 1 pixel.\n"
        "- NO text, NO borders, NO grid lines, NO shading, NO textures, NO specular highlights — pure monochrome grayscale depth ONLY.\n"
        "- Depth encoding per-view (orthographic camera Z):\n"
        "  * Closest surface points to that view's camera: pure white RGB(255, 255, 255)\n"
        "  * Smooth linear grayscale gradient receding away from camera to mid/dark gray at the farthest silhouette rim\n"
        "  * Background outside all silhouettes: pure solid black RGB(0, 0, 0).\n"
        "- Maintain physically consistent 3D depth across all views."
    )


def build_prompt_bundle(
    subject: str,
    layout: str = "6view",
    include_normal: bool = True,
    include_depth: bool = True,
) -> Dict[str, Optional[str]]:
    """Build all prompts needed for a run."""
    return {
        "albedo_prompt": build_albedo_prompt(subject, layout),
        "normal_prompt": build_normal_prompt(layout) if include_normal else None,
        "depth_prompt": build_depth_prompt(layout) if include_depth else None,
    }
