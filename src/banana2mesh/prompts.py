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
            "- Row 1, Col 1 (Top-Left, FRONT +Z): Exact FRONT orthographic view (subject facing directly toward the viewer).\n"
            "- Row 1, Col 2 (Top-Center, RIGHT +X): Exact RIGHT-SIDE orthographic view — the FRONT of the subject MUST face LEFT of this tile.\n"
            "- Row 1, Col 3 (Top-Right, BACK -Z): Exact BACK orthographic view (exact opposite of Front).\n"
            "- Row 2, Col 1 (Bottom-Left, LEFT -X): Exact LEFT-SIDE orthographic view — the FRONT of the subject MUST face RIGHT of this tile.\n"
            "- Row 2, Col 2 (Bottom-Center, TOP-DOWN +Y): Exact TOP-DOWN orthographic view — the FRONT of the subject MUST face BOTTOM of this tile.\n"
            "- Row 2, Col 3 (Bottom-Right, BOTTOM-UP -Y): Exact BOTTOM-UP orthographic view — the FRONT of the subject MUST face TOP of this tile."
        )
    else:
        grid_desc = (
            "Exact 2x2 equal orthographic turnaround grid on a completely transparent background "
            "with NO grid lines, NO borders, NO text labels, NO shadows, NO floor reflections:\n"
            "- Top-Left (FRONT +Z): Exact FRONT orthographic view (subject facing directly toward the viewer).\n"
            "- Top-Right (RIGHT +X): Exact RIGHT-SIDE orthographic view — the FRONT of the subject MUST face LEFT of this tile.\n"
            "- Bottom-Left (BACK -Z): Exact BACK orthographic view (exact opposite of Front).\n"
            "- Bottom-Right (TOP-DOWN +Y): Exact TOP-DOWN orthographic view — the FRONT of the subject MUST face BOTTOM of this tile."
        )

    return (
        f"Clean 3D-sculpted studio orthographic model sheet of: {subject.strip()}.\n\n"
        f"{grid_desc}\n\n"
        "CRITICAL GEOMETRIC & LIGHTING CONSTRAINTS:\n"
        "- Strictly orthographic parallel projection (ZERO perspective foreshortening).\n"
        "- Identical scale, identical vertical alignment, and RIGIDLY FROZEN identical 3D pose (limbs, hair, accessories) across ALL views.\n"
        "- Smooth 3D sculpted surface colors ONLY: NO 2D black ink outlines, NO cartoon contour strokes, NO cross-hatching.\n"
        "- Flat, even, diffuse unlit albedo lighting (no harsh specular highlights, no cast shadows, no ambient dark vignette) "
        "so surface colors are clean for 3D texture projection.\n"
        "- Solid, well-defined, closed 3D form with crisp silhouette edges."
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
    """Build the pixel-registered HIGH-CONTRAST full-range linear orthographic depth map prompt."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    return (
        f"Convert this exact {grid_name} orthographic turnaround sheet into a PIXEL-EXACT, HIGH-CONTRAST Full-Range Linear Orthographic Depth Map (Z-buffer).\n\n"
        "CRITICAL REGISTRATION & SILHOUETTE RULES:\n"
        f"- Preserve the EXACT pixel coordinates, silhouette, scale, and {grid_name} grid layout of every view. "
        "Do NOT shift, resize, crop, rotate, hallucinate missing body parts, or alter ANY silhouette edge by even 1 pixel.\n"
        "- ONLY render depth for pixels that are opaque foreground in the input image; every transparent/empty pixel MUST remain pure solid black RGB(0, 0, 0).\n"
        "- NO text, NO borders, NO grid lines, NO lighting/shading, NO albedo textures, NO specular highlights — pure monochrome grayscale Z-depth ONLY.\n\n"
        "HIGH-CONTRAST FULL-RANGE DEPTH ENCODING (PER VIEW, ORTHOGRAPHIC CAMERA Z):\n"
        "- Maximize dynamic range across the full 8-bit grayscale spectrum inside each view's foreground silhouette:\n"
        "  * Closest foreground surface point to that view's camera: pure bright white RGB(255, 255, 255).\n"
        "  * Mid-depth surfaces: clear linear tonal separation across RGB(190..110) so subtle relief (facial features, nose, eyes, hands, thumbs, individual fingers, clothing folds, armor plates, belt pouches, hair locks) has crisp tonal contrast.\n"
        "  * Farthest visible foreground surface / receding rim edge: deep dark charcoal RGB(35, 35, 35) — NEVER flat washed-out light gray!\n"
        "  * Empty background outside silhouettes: pure solid black RGB(0, 0, 0).\n"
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


def _character_grid_description(layout: str, background_desc: str) -> str:
    """Return explicit per-tile orthographic layout & facing rules for character sheets."""
    if layout == "6view":
        return (
            f"Exact 3x2 equal orthographic turnaround grid (3 columns, 2 rows) on {background_desc} "
            "with NO grid lines, NO borders, NO text labels, NO shadows, NO floor reflections:\n"
            "- Row 1, Col 1 (Top-Left, FRONT +Z): Exact FRONT orthographic view (character facing directly toward the viewer).\n"
            "- Row 1, Col 2 (Top-Center, RIGHT +X): Exact RIGHT-SIDE orthographic view — the FRONT of the character MUST face LEFT of this tile.\n"
            "- Row 1, Col 3 (Top-Right, BACK -Z): Exact BACK orthographic view (exact opposite of Front).\n"
            "- Row 2, Col 1 (Bottom-Left, LEFT -X): Exact LEFT-SIDE orthographic view — the FRONT of the character MUST face RIGHT of this tile.\n"
            "- Row 2, Col 2 (Bottom-Center, TOP-DOWN +Y): Exact TOP-DOWN orthographic view — the FRONT of the character MUST face BOTTOM of this tile.\n"
            "- Row 2, Col 3 (Bottom-Right, BOTTOM-UP -Y): Exact BOTTOM-UP orthographic view — the FRONT of the character MUST face TOP of this tile."
        )
    return (
        f"Exact 2x2 equal orthographic turnaround grid on {background_desc} "
        "with NO grid lines, NO borders, NO text labels, NO shadows, NO floor reflections:\n"
        "- Top-Left (FRONT +Z): Exact FRONT orthographic view (character facing directly toward the viewer).\n"
        "- Top-Right (RIGHT +X): Exact RIGHT-SIDE orthographic view — the FRONT of the character MUST face LEFT of this tile.\n"
        "- Bottom-Left (BACK -Z): Exact BACK orthographic view (exact opposite of Front).\n"
        "- Bottom-Right (TOP-DOWN +Y): Exact TOP-DOWN orthographic view — the FRONT of the character MUST face BOTTOM of this tile."
    )


def build_character_base_prompt(subject: str, layout: str = "6view") -> str:
    """Build the hairless, outfit-free A-pose base mannequin albedo prompt."""
    grid_desc = _character_grid_description(layout, "a completely transparent background")
    return (
        f"Clean 3D-sculpted stylized collectible figure BASE MANNEQUIN of: {subject.strip()}.\n\n"
        f"{grid_desc}\n\n"
        "STRICT BASE MANNEQUIN & POSE RULES:\n"
        "- STRICTLY LOCKED SYMMETRICAL A-POSE across ALL views: standing upright, head straight forward, "
        "both arms angled ~38 degrees outward from the torso (clear gap between arms and hips), legs straight and slightly apart.\n"
        "- 3D-CONSISTENT PALMS-INWARD 5-FINGER HAND POSE across ALL views: palms ALWAYS face INWARD toward the thighs "
        "with thumbs pointing forward (+Z) and all four fingers straight, relaxed, and cleanly separated with crisp narrow gaps in Right/Left views:\n"
        "  * In FRONT (+Z) and BACK (-Z): narrow thumb-side edge of each hand hanging cleanly away from the hips.\n"
        "  * In RIGHT (+X) and LEFT (-X): flat outer back of the hand with all five fingers clearly sculpted (NO dark 2D ink outlines between fingers!) "
        "at the EXACT SAME vertical pixel Y-coordinates for shoulders, elbows, wrists, thumb tips, and fingertips as Front and Back — NEVER rotate the hands or shift hand height between views.\n"
        "- COMPLETELY HAIRLESS / SMOOTH BALD SCALP: NO hair, NO bangs, NO pigtails, NO helmet, NO hat, NO headband, NO horns.\n"
        "- COMPLETELY OUTFIT-FREE BASE BODY: wearing ONLY a simple, smooth, tight form-fitting matte neutral-gray bodysuit/underwear "
        "(NO coat, NO cape, NO skirt, NO dress, NO armor, NO belt, NO boots, NO gloves, NO accessories, NO weapons).\n"
        "- Expressive, clean 3D-sculpted stylized face and eyes matching the character's proportions and skin tone, "
        "rendered as smooth 3D painted surfaces ONLY.\n\n"
        "CRITICAL GEOMETRIC & LIGHTING CONSTRAINTS:\n"
        "- Strictly orthographic parallel projection (ZERO perspective foreshortening).\n"
        "- Identical scale, identical vertical head-to-foot alignment, identical skin tone brightness across ALL 4 horizontal views (Front, Right, Back, Left), and RIGIDLY FROZEN identical A-pose across ALL tiles.\n"
        "- Smooth 3D sculpted PBR albedo colors ONLY: NO 2D black ink outlines, NO anime lineart strokes, NO cross-hatching.\n"
        "- Flat, even, diffuse unlit studio albedo lighting (no harsh specular highlights, no cast shadows, no directional left/right skin shading drift, no dark vignette).\n"
        "- Solid, watertight, well-defined 3D silhouette with crisp clean edges."
    )


def build_character_hair_prompt(subject: str, layout: str = "6view") -> str:
    """Build the chroma-keyed 3D hair prompt conditioned on base/albedo.png."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    grid_desc = _character_grid_description(
        layout,
        "a PURE FLAT UNLIT CHROMA-KEY MAGENTA #FF00FF (RGB 255, 0, 255) background",
    )
    return (
        f"Using the reference {grid_name} base mannequin sheet as an EXACT pixel-coordinate blueprint, "
        f"sculpt ONLY the 3D solid anime/stylized HAIR for: {subject.strip()}.\n\n"
        f"{grid_desc}\n\n"
        "PIXEL-EXACT REGISTRATION & CHROMA-KEY MASKING RULES:\n"
        f"- Preserve the EXACT {grid_name} pixel coordinates, tile boundaries, head position, pose, and scale of the reference base sheet "
        "with ZERO pixel drift — do NOT shift, resize, crop, or rotate any view.\n"
        "- Paint the ENTIRE reference base mannequin (face, eyes, ears, neck, torso, bodysuit, arms, hands, legs, feet) AND the ENTIRE "
        "background in PURE FLAT UNLIT CHROMA-KEY MAGENTA #FF00FF (RGB 255, 0, 255) with ZERO shading, ZERO gradients, and ZERO shadows.\n"
        "- Leave ONLY the 3D sculpted hair (bangs, crown, volume, locks, ponytails/pigtails, hairband/hairpins) visible in full unlit albedo color, "
        "fitted tightly and naturally onto the reference head in every view.\n"
        "- Respect occlusion accurately: where hair passes in front of the head/shoulders, show the hair; where the head/body occludes the hair "
        "(e.g., back hair behind the face in Front view), mask that foreground head/body cleanly in pure flat #FF00FF.\n\n"
        "CRITICAL 3D HAIR SCULPTING CONSTRAINTS:\n"
        "- Thick, chunky, solid 3D-sculpted collectible-figure hair volumes ONLY: NO wispy semi-transparent strands, NO fine flyaway hairs, "
        "NO 2D black ink outlines, NO clothes/outfit.\n"
        "- Never paint the hair itself in neon chroma magenta #FF00FF (if the character has pink/magenta hair, shift it toward warm rose, coral, or crimson).\n"
        "- Flat, even, diffuse unlit albedo lighting with crisp hard edges between hair and pure #FF00FF (no pink halo or soft shadow spill)."
    )


def build_character_outfit_prompt(subject: str, layout: str = "6view") -> str:
    """Build the chroma-keyed 3D outfit prompt conditioned on base/albedo.png."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    grid_desc = _character_grid_description(
        layout,
        "a PURE FLAT UNLIT CHROMA-KEY MAGENTA #FF00FF (RGB 255, 0, 255) background",
    )
    return (
        f"Using the reference {grid_name} base mannequin sheet as an EXACT pixel-coordinate blueprint, "
        f"sculpt ONLY the 3D solid OUTFIT / COSTUME for: {subject.strip()}.\n\n"
        f"{grid_desc}\n\n"
        "PIXEL-EXACT REGISTRATION & CHROMA-KEY MASKING RULES:\n"
        f"- Preserve the EXACT {grid_name} pixel coordinates, tile boundaries, symmetrical A-pose, limb positions, and scale of the reference base sheet "
        "with ZERO pixel drift — do NOT shift, resize, crop, or rotate any view.\n"
        "- Dress the reference mannequin cleanly in the character's full 3D sculpted outfit (jacket/tunic/dress, armor plates, cape/scarf, "
        "belt, pouches, skirt/pants, full closed gloves/bracers, socks, boots/shoes) wrapping naturally around the exact A-pose torso and limbs in every view.\n"
        "- Keep gloves/bracers clean, slim, and form-fitting around the forearms and all five fingers matching the EXACT vertical pixel Y-coordinates of the wrists, thumb tips, and fingertips of the reference base sheet in ALL 4 horizontal views (prefer full closed 5-finger gloves or clean forearm bracers stopping above the wrist — NO dark 2D ink outlines between fingers and NO vertical hand-length drift between Front and Right/Left views), and keep waist pouches/bottles tucked neatly onto the belt AWAY from overlapping the forearms in side views.\n"
        "- Paint ALL exposed mannequin body parts (entire bald head, face, ears, neck, exposed skin, exposed hands/arms/legs, uncovered bodysuit areas) "
        "AND the ENTIRE background in PURE FLAT UNLIT CHROMA-KEY MAGENTA #FF00FF (RGB 255, 0, 255) with ZERO shading, ZERO gradients, and ZERO shadows.\n"
        "- NO hair at all — keep the entire head region masked in pure flat #FF00FF.\n"
        "- Respect occlusion accurately: where exposed body parts occlude behind-body fabric (e.g., head/neck in front of a collar or cape), "
        "mask those foreground body parts cleanly in pure flat #FF00FF.\n\n"
        "CRITICAL 3D OUTFIT SCULPTING CONSTRAINTS:\n"
        "- Solid, thick, closed 3D-sculpted collectible-figure PBR garments and armor ONLY: crisp sculpted folds and real material thickness "
        "(NO paper-thin transparent gauze, NO 2D black ink outlines, NO anime lineart).\n"
        "- Never paint the outfit itself in neon chroma magenta #FF00FF (if the costume has pink/magenta accents, shift them toward rose, berry, or crimson).\n"
        "- Flat, even, diffuse unlit albedo lighting with crisp hard edges between outfit and pure #FF00FF (no pink halo or soft shadow spill)."
    )
