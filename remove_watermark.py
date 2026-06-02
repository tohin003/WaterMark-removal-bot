#!/usr/bin/env python3
"""
Watermark Remover — Terminal Script
====================================
This script processes all PNG images in a given folder,
removing the watermark at the coordinates you provide.

Usage:
  1. Open coordinate_picker.html in your browser to get coordinates.
  2. Run this script in your terminal.
  3. Enter the folder path and paste the coordinates when prompted.

The OpenAI API key is read from the OPENAI_API_KEY environment variable.
It is only needed for the optional "gpt" and "hybrid" engines — the default
"gemini" engine works without any key.
"""

import os
import sys
import glob
import time
import io
import base64
import webbrowser
import requests
import numpy as np
from openai import OpenAI
from PIL import Image, ImageChops, ImageDraw, ImageFilter

# Auto-launch the coordinate picker in the browser
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PICKER_PATH = os.path.join(SCRIPT_DIR, "coordinate_picker.html")
if os.path.exists(PICKER_PATH) and sys.stdin.isatty():
    try:
        webbrowser.open(f"file://{PICKER_PATH}")
    except Exception:
        pass

# ============================================================
# OPENAI API KEY — read from the OPENAI_API_KEY environment variable.
# Only required for the optional "gpt" and "hybrid" engines.
#   export OPENAI_API_KEY="sk-..."
# ============================================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEFAULT_ENGINE = "gemini"

SQUARE_EDIT_SIZE = (1024, 1024)
WIDE_EDIT_SIZE = (1536, 1024)
TALL_EDIT_SIZE = (1024, 1536)
HORIZONTAL_CONTEXT_SCALE = 3.0
VERTICAL_CONTEXT_SCALE = 2.4
MIN_CROP_WIDTH = 320
MIN_CROP_HEIGHT = 320
MASK_PADDING_RATIO = 0.05
MIN_MASK_PADDING = 4
BLEND_PADDING_RATIO = 0.10
MIN_BLEND_PADDING = 6
GEMINI_MODEL_BORDER = 6
GEMINI_MODEL_NOISE_FLOOR = 4
GEMINI_MIN_DARK_SAMPLES = 3
GEMINI_MAX_DARK_SAMPLES = 6
GEMINI_MODEL_PERCENTILE = 30
GEMINI_STRENGTH_MIN = 0.84
GEMINI_STRENGTH_MAX = 1.12
GEMINI_STRENGTH_FLOOR = 0.68
GEMINI_STRENGTH_BIAS = 0.22
GEMINI_STRENGTH_SEARCH_RANGE = 0.12
GEMINI_STRENGTH_SEARCH_STEP = 0.04
GEMINI_MASK_CORE_THRESHOLD = 0.08
GEMINI_MASK_CORE_GAIN = 0.50
GEMINI_MASK_RING_GAIN = 1.80
GEMINI_EDGE_PENALTY = 0.18
GEMINI_DEOVERLAY_ALPHA_FLOOR = 0.08
GEMINI_POLISH_MIN = 0.08
GEMINI_POLISH_BRIGHT_BIAS = 0.16
GEMINI_FLAT_AREA_THRESHOLD = 10.0
GEMINI_INPAINT_BLEND = 0.72
GEMINI_GLASS_BLEND_LUMA_CEILING = 145.0
GEMINI_GLASS_BLEND_GRADIENT_LIMIT = 14.0
GEMINI_GLASS_BLEND_MIN = 0.28
GEMINI_GLASS_BLEND_MAX = 0.68


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def normalize_rect(orig_w, orig_h, x, y, w, h):
    if w <= 0 or h <= 0:
        raise ValueError("Watermark width and height must be positive.")

    left = clamp(x, 0, orig_w - 1)
    top = clamp(y, 0, orig_h - 1)
    right = clamp(x + w, left + 1, orig_w)
    bottom = clamp(y + h, top + 1, orig_h)
    return left, top, right - left, bottom - top


def parse_coordinate_input(coord_str):
    parts = [int(c.strip()) for c in coord_str.replace(" ", "").split(",")]

    if len(parts) == 4:
        x, y, w, h = parts
        return x, y, w, h, None

    if len(parts) == 6:
        x, y, w, h, ref_w, ref_h = parts
        if ref_w <= 0 or ref_h <= 0:
            raise ValueError("Reference image dimensions must be positive.")
        return x, y, w, h, (ref_w, ref_h)

    raise ValueError("Expected 4 or 6 comma-separated integers.")


def get_image_size(image_path):
    with Image.open(image_path) as image:
        return image.size


def scale_rect(x, y, w, h, reference_size, target_size):
    ref_w, ref_h = reference_size
    target_w, target_h = target_size

    scaled_x = int(round(x * target_w / ref_w))
    scaled_y = int(round(y * target_h / ref_h))
    scaled_w = max(1, int(round(w * target_w / ref_w)))
    scaled_h = max(1, int(round(h * target_h / ref_h)))

    return scaled_x, scaled_y, scaled_w, scaled_h


def choose_edit_size(crop_w, crop_h):
    ratio = crop_w / crop_h
    if ratio >= 1.25:
        return WIDE_EDIT_SIZE
    if ratio <= 0.8:
        return TALL_EDIT_SIZE
    return SQUARE_EDIT_SIZE


def compute_crop_box(orig_w, orig_h, x, y, w, h):
    crop_w = min(orig_w, max(MIN_CROP_WIDTH, int(round(w * HORIZONTAL_CONTEXT_SCALE))))
    crop_h = min(orig_h, max(MIN_CROP_HEIGHT, int(round(h * VERTICAL_CONTEXT_SCALE))))
    edit_size = choose_edit_size(crop_w, crop_h)
    target_ratio = edit_size[0] / edit_size[1]
    current_ratio = crop_w / crop_h

    if current_ratio < target_ratio:
        crop_w = min(orig_w, int(round(crop_h * target_ratio)))
    else:
        crop_h = min(orig_h, int(round(crop_w / target_ratio)))

    # Re-balance after clamping so the crop stays close to the selected edit aspect.
    crop_w = min(orig_w, crop_w)
    crop_h = min(orig_h, crop_h)
    if crop_w / crop_h < target_ratio:
        crop_h = min(orig_h, int(round(crop_w / target_ratio)))
    else:
        crop_w = min(orig_w, int(round(crop_h * target_ratio)))

    center_x = x + (w / 2)
    center_y = y + (h / 2)

    left = int(round(center_x - crop_w / 2))
    top = int(round(center_y - crop_h / 2))
    left = clamp(left, 0, max(0, orig_w - crop_w))
    top = clamp(top, 0, max(0, orig_h - crop_h))
    return (left, top, left + crop_w, top + crop_h), edit_size


def build_blend_mask(crop_size, local_x, local_y, w, h):
    blend_pad = max(MIN_BLEND_PADDING, int(round(max(w, h) * BLEND_PADDING_RATIO)))
    feather = max(2, int(round(blend_pad * 0.75)))

    mask = Image.new("L", crop_size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(
        [
            max(0, local_x - blend_pad),
            max(0, local_y - blend_pad),
            min(crop_size[0], local_x + w + blend_pad),
            min(crop_size[1], local_y + h + blend_pad),
        ],
        fill=255,
    )
    return mask.filter(ImageFilter.GaussianBlur(feather))


def build_repair_mask(crop_size, local_x, local_y, w, h):
    repair_pad = max(MIN_BLEND_PADDING, int(round(max(w, h) * BLEND_PADDING_RATIO)))

    mask = Image.new("L", crop_size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(
        [
            max(0, local_x - repair_pad),
            max(0, local_y - repair_pad),
            min(crop_size[0], local_x + w + repair_pad),
            min(crop_size[1], local_y + h + repair_pad),
        ],
        fill=255,
    )
    return mask


def prepare_local_edit(image_path, x, y, w, h):
    """
    Builds a local square crop around the watermark so the model edits only the
    affected area instead of reinterpreting the full image.
    """
    original = Image.open(image_path).convert("RGBA")
    orig_w, orig_h = original.size
    x, y, w, h = normalize_rect(orig_w, orig_h, x, y, w, h)
    crop_box, edit_size = compute_crop_box(orig_w, orig_h, x, y, w, h)
    crop = original.crop(crop_box)
    crop_width = crop_box[2] - crop_box[0]
    crop_height = crop_box[3] - crop_box[1]
    resized = crop.resize(edit_size, Image.LANCZOS)

    local_x = x - crop_box[0]
    local_y = y - crop_box[1]
    scale_x = edit_size[0] / crop_width
    scale_y = edit_size[1] / crop_height
    sx = local_x * scale_x
    sy = local_y * scale_y
    sw = w * scale_x
    sh = h * scale_y

    pad = max(MIN_MASK_PADDING, int(round(max(sw, sh) * MASK_PADDING_RATIO)))
    sx = max(0, sx - pad)
    sy = max(0, sy - pad)
    sw += pad * 2
    sh += pad * 2

    mask = Image.new("RGBA", edit_size, (0, 0, 0, 255))
    draw = ImageDraw.Draw(mask)
    draw.rectangle([sx, sy, sx + sw, sy + sh], fill=(0, 0, 0, 0))

    img_buf = io.BytesIO()
    resized.save(img_buf, format="PNG")
    img_buf.seek(0)
    img_buf.name = "image.png"

    mask_buf = io.BytesIO()
    mask.save(mask_buf, format="PNG")
    mask_buf.seek(0)
    mask_buf.name = "mask.png"

    context = {
        "original": original,
        "crop_box": crop_box,
        "blend_mask": build_blend_mask(crop.size, local_x, local_y, w, h),
        "repair_mask": build_repair_mask(crop.size, local_x, local_y, w, h),
        "edit_size": edit_size,
    }

    return img_buf, mask_buf, context


def format_edit_size(edit_size):
    return f"{edit_size[0]}x{edit_size[1]}"


def gpt_inpaint(client, img_buf, mask_buf, edit_size):
    """Send the image + mask to GPT Image 1.5 and return PNG bytes."""
    response = client.images.edit(
        model="gpt-image-1.5",
        image=img_buf,
        mask=mask_buf,
        prompt=(
            "Remove only the watermark inside the masked area. Reconstruct the "
            "hidden original design behind it and preserve every unmasked "
            "letter, word, button edge, border, icon, color, gradient, and "
            "shadow exactly. Continue nearby shapes and textures so the result "
            "looks untouched. Do not invent new text or change existing text."
        ),
        n=1,
        size=format_edit_size(edit_size),
        output_format="png",
    )

    image_data = response.data[0]
    if getattr(image_data, "b64_json", None):
        return base64.b64decode(image_data.b64_json)

    if getattr(image_data, "url", None):
        r = requests.get(image_data.url, timeout=60)
        r.raise_for_status()
        return r.content

    raise RuntimeError("Image edit response did not include image data.")


def merge_edited_region(edited_bytes, context):
    crop_box = context["crop_box"]
    crop_size = (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1])

    edited_crop = Image.open(io.BytesIO(edited_bytes)).convert("RGBA")
    edited_crop = edited_crop.resize(crop_size, Image.LANCZOS)

    original = context["original"]
    original_crop = original.crop(crop_box)
    blended_crop = Image.composite(edited_crop, original_crop, context["blend_mask"])

    result = original.copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    return result


def has_visible_change(original, candidate):
    original_rgb = original.convert("RGB")
    candidate_rgb = candidate.convert("RGB")
    return ImageChops.difference(original_rgb, candidate_rgb).getbbox() is not None


def extract_border_pixels(array, border_width):
    border_width = max(1, min(border_width, array.shape[0] // 4, array.shape[1] // 4))
    top = array[:border_width, :, :].reshape(-1, 3)
    bottom = array[-border_width:, :, :].reshape(-1, 3)
    left = array[:, :border_width, :].reshape(-1, 3)
    right = array[:, -border_width:, :].reshape(-1, 3)
    return np.concatenate([top, bottom, left, right], axis=0)


def border_luma_score(array):
    border = extract_border_pixels(array, GEMINI_MODEL_BORDER)
    luma = (0.2126 * border[:, 0]) + (0.7152 * border[:, 1]) + (0.0722 * border[:, 2])
    return float(np.percentile(luma, 20))


def normalize_crop_for_gemini_model(array):
    normalized = array.copy()
    border = extract_border_pixels(normalized, GEMINI_MODEL_BORDER)

    for channel in range(3):
        baseline = float(np.percentile(border[:, channel], 20))
        normalized[:, :, channel] = np.clip(normalized[:, :, channel] - baseline, 0, 254)

    return normalized


def build_gemini_watermark_model(image_files, image_sizes, x, y, w, h, reference_size):
    import numpy as np

    dark_samples = []

    for img_path, target_size in zip(image_files, image_sizes):
        scaled_x, scaled_y, scaled_w, scaled_h = scale_rect(
            x, y, w, h, reference_size, target_size
        )

        with Image.open(img_path).convert("RGB") as image:
            left, top, scaled_w, scaled_h = normalize_rect(
                image.width, image.height, scaled_x, scaled_y, scaled_w, scaled_h
            )
            crop = image.crop((left, top, left + scaled_w, top + scaled_h)).resize(
                (w, h), Image.LANCZOS
            )

        crop_array = np.asarray(crop, dtype=np.float32)
        dark_samples.append((border_luma_score(crop_array), crop_array))

    if not dark_samples:
        raise RuntimeError("Could not build a Gemini watermark model from the folder.")

    dark_samples.sort(key=lambda item: item[0])
    sample_count = clamp(
        max(GEMINI_MIN_DARK_SAMPLES, len(dark_samples) // 3),
        1,
        min(GEMINI_MAX_DARK_SAMPLES, len(dark_samples)),
    )
    selected_samples = [sample for _, sample in dark_samples[:sample_count]]

    normalized_stack = np.stack(
        [normalize_crop_for_gemini_model(sample) for sample in selected_samples],
        axis=0,
    )

    mask = np.percentile(normalized_stack, GEMINI_MODEL_PERCENTILE, axis=0)
    mask[np.mean(mask, axis=2) < GEMINI_MODEL_NOISE_FLOOR] = 0

    # A light blur reduces hard pixel edges from percentile stacking.
    mask_image = Image.fromarray(mask.astype("uint8"), mode="RGB").filter(
        ImageFilter.GaussianBlur(radius=0.6)
    )
    return np.asarray(mask_image, dtype=np.float32)


def estimate_gemini_strength(crop_array):
    border_luma = border_luma_score(crop_array)
    normalized_luma = 1.0 - (border_luma / 255.0)
    strength = GEMINI_STRENGTH_MIN + (normalized_luma * GEMINI_STRENGTH_BIAS)
    env_strength = os.getenv("GEMINI_WATERMARK_STRENGTH")
    if env_strength:
        try:
            strength = float(env_strength)
        except ValueError:
            pass
    return clamp(strength, GEMINI_STRENGTH_FLOOR, GEMINI_STRENGTH_MAX)


def compute_luma(array):
    return (0.2126 * array[:, :, 0]) + (0.7152 * array[:, :, 1]) + (0.0722 * array[:, :, 2])


def compute_gradient_magnitude(luma):
    grad_x = np.zeros_like(luma)
    grad_y = np.zeros_like(luma)
    grad_x[:, 1:-1] = luma[:, 2:] - luma[:, :-2]
    grad_y[1:-1, :] = luma[2:, :] - luma[:-2, :]
    return np.hypot(grad_x, grad_y)


def weighted_mean(values, weights):
    total_weight = float(weights.sum())
    if total_weight <= 1e-6:
        return 0.0
    return float((values * weights).sum() / total_weight)


def build_gemini_footprint_masks(model_array):
    alpha = np.clip(compute_luma(model_array) / 255.0, 0.0, 1.0)
    core = np.clip(
        (alpha - GEMINI_MASK_CORE_THRESHOLD) / GEMINI_MASK_CORE_GAIN,
        0.0,
        1.0,
    )
    ring = np.clip((alpha * GEMINI_MASK_RING_GAIN) - core, 0.0, 1.0)
    return alpha, core, ring


def deoverlay_crop(crop_array, model_array, strength):
    alpha_mask = np.clip((compute_luma(model_array) / 255.0) * strength, 0.0, 0.985)
    restored = (crop_array - (255.0 * alpha_mask[:, :, None])) / np.maximum(
        1.0 - alpha_mask[:, :, None],
        GEMINI_DEOVERLAY_ALPHA_FLOOR,
    )
    return np.clip(restored, 0, 255)


def score_gemini_candidate(restored_array, core_mask, ring_mask):
    luma = compute_luma(restored_array)
    gradient = compute_gradient_magnitude(luma)
    contrast = abs(weighted_mean(luma, core_mask) - weighted_mean(luma, ring_mask))
    edge_score = weighted_mean(gradient, core_mask)
    return contrast + (GEMINI_EDGE_PENALTY * edge_score)


def pick_best_gemini_restore(crop_array, model_array, initial_strength):
    alpha, core_mask, ring_mask = build_gemini_footprint_masks(model_array)
    strengths = []
    step_count = int(round(GEMINI_STRENGTH_SEARCH_RANGE / GEMINI_STRENGTH_SEARCH_STEP))

    for offset_index in range(-step_count, step_count + 1):
        candidate = initial_strength + (offset_index * GEMINI_STRENGTH_SEARCH_STEP)
        candidate = clamp(candidate, GEMINI_STRENGTH_FLOOR, GEMINI_STRENGTH_MAX)
        strengths.append(round(candidate, 4))

    best = None

    for strength in sorted(set(strengths)):
        restored = deoverlay_crop(crop_array, model_array, strength)
        score = score_gemini_candidate(restored, core_mask, ring_mask)
        if best is None or score < best[0]:
            best = (score, strength, restored)

    _, best_strength, best_restored = best
    return best_restored, best_strength, alpha, core_mask


def polish_gemini_restore(restored_array, alpha_mask, border_luma):
    height, width = alpha_mask.shape
    polish_mask = Image.fromarray((alpha_mask * 255).astype("uint8"), mode="L").filter(
        ImageFilter.GaussianBlur(radius=max(1.0, min(width, height) / 18.0))
    )
    polish_alpha = np.asarray(polish_mask, dtype=np.float32) / 255.0
    polish_strength = GEMINI_POLISH_MIN + (
        min(1.0, border_luma / 255.0) * GEMINI_POLISH_BRIGHT_BIAS
    )

    softened = np.asarray(
        Image.fromarray(restored_array.astype("uint8"), mode="RGB").filter(
            ImageFilter.GaussianBlur(radius=max(0.8, min(width, height) / 42.0))
        ),
        dtype=np.float32,
    )

    blend_alpha = polish_alpha * polish_strength
    polished = (
        (restored_array * (1.0 - blend_alpha[:, :, None]))
        + (softened * blend_alpha[:, :, None])
    )
    return np.clip(polished, 0, 255)


def fit_background_plane(source_array, alpha_mask):
    height, width = alpha_mask.shape
    support_mask = alpha_mask < 0.10
    if int(support_mask.sum()) < max(12, (height * width) // 5):
        return None

    yy, xx = np.mgrid[0:height, 0:width]
    design = np.column_stack(
        [xx[support_mask], yy[support_mask], np.ones(int(support_mask.sum()))]
    )
    target = np.column_stack([xx.ravel(), yy.ravel(), np.ones(height * width)])
    plane = np.zeros_like(source_array, dtype=np.float32)

    for channel in range(3):
        coefficients, _, _, _ = np.linalg.lstsq(
            design,
            source_array[:, :, channel][support_mask],
            rcond=None,
        )
        plane[:, :, channel] = (target @ coefficients).reshape(height, width)

    return np.clip(plane, 0, 255)


def glass_blend_background(restored_array, source_array, alpha_mask, core_mask, border_luma):
    if border_luma > GEMINI_GLASS_BLEND_LUMA_CEILING:
        return restored_array

    background_structure = weighted_mean(
        compute_gradient_magnitude(compute_luma(source_array)),
        alpha_mask,
    )
    if background_structure > GEMINI_GLASS_BLEND_GRADIENT_LIMIT:
        return restored_array

    plane = fit_background_plane(source_array, alpha_mask)
    if plane is None:
        return restored_array

    height, width = alpha_mask.shape
    feather_mask = Image.fromarray((core_mask * 255).astype("uint8"), mode="L").filter(
        ImageFilter.GaussianBlur(radius=max(1.0, min(width, height) / 14.0))
    )
    feather_alpha = np.asarray(feather_mask, dtype=np.float32) / 255.0
    darkness = 1.0 - min(1.0, border_luma / GEMINI_GLASS_BLEND_LUMA_CEILING)
    blend_strength = GEMINI_GLASS_BLEND_MIN + (
        darkness * (GEMINI_GLASS_BLEND_MAX - GEMINI_GLASS_BLEND_MIN)
    )
    blend_alpha = feather_alpha * blend_strength

    blended = (
        (restored_array * (1.0 - blend_alpha[:, :, None]))
        + (plane * blend_alpha[:, :, None])
    )
    return np.clip(blended, 0, 255)


def cleanup_flat_residue(restored_array, source_array, alpha_mask, core_mask, border_luma):
    restored_array = glass_blend_background(
        restored_array,
        source_array,
        alpha_mask,
        core_mask,
        border_luma,
    )

    structure = weighted_mean(
        compute_gradient_magnitude(compute_luma(source_array)),
        alpha_mask,
    )
    if structure >= GEMINI_FLAT_AREA_THRESHOLD:
        return restored_array

    binary_mask = np.uint8(alpha_mask >= 0.55) * 255
    if binary_mask.max() == 0:
        return restored_array

    try:
        import cv2
    except ImportError:
        return restored_array

    inpainted = cv2.inpaint(
        cv2.cvtColor(restored_array.astype("uint8"), cv2.COLOR_RGB2BGR),
        binary_mask,
        2,
        cv2.INPAINT_TELEA,
    )
    inpainted = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB).astype(np.float32)

    feather_mask = Image.fromarray(binary_mask, mode="L").filter(
        ImageFilter.GaussianBlur(
            radius=max(1.0, min(binary_mask.shape[0], binary_mask.shape[1]) / 18.0)
        )
    )
    feather_alpha = (
        np.asarray(feather_mask, dtype=np.float32) / 255.0
    ) * GEMINI_INPAINT_BLEND

    cleaned = (
        (restored_array * (1.0 - feather_alpha[:, :, None]))
        + (inpainted * feather_alpha[:, :, None])
    )
    return np.clip(cleaned, 0, 255)


def gemini_deoverlay(image_path, x, y, w, h, watermark_model):
    with Image.open(image_path).convert("RGBA") as original:
        left, top, w, h = normalize_rect(original.width, original.height, x, y, w, h)
        original_crop = original.crop((left, top, left + w, top + h)).convert("RGB")

        crop_array = np.asarray(original_crop, dtype=np.float32)
        model = Image.fromarray(watermark_model.astype("uint8"), mode="RGB").resize(
            (w, h), Image.LANCZOS
        )
        model_array = np.asarray(model, dtype=np.float32)
        initial_strength = estimate_gemini_strength(crop_array)
        restored, _, alpha_mask, core_mask = pick_best_gemini_restore(
            crop_array,
            model_array,
            initial_strength,
        )
        border_luma = border_luma_score(crop_array)
        restored = polish_gemini_restore(restored, alpha_mask, border_luma)
        restored = cleanup_flat_residue(
            restored,
            crop_array,
            alpha_mask,
            core_mask,
            border_luma,
        ).astype("uint8")

        result = original.copy()
        result.paste(Image.fromarray(restored, mode="RGB").convert("RGBA"), (left, top))
        return result


def opencv_inpaint(context):
    import cv2
    import numpy as np

    crop_box = context["crop_box"]
    original = context["original"]
    original_crop = original.crop(crop_box).convert("RGB")

    crop_bgr = cv2.cvtColor(np.array(original_crop), cv2.COLOR_RGB2BGR)
    repair_mask = np.array(context["repair_mask"])
    repaired_bgr = cv2.inpaint(crop_bgr, repair_mask, 3, cv2.INPAINT_TELEA)
    repaired_crop = Image.fromarray(cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")

    blended_crop = Image.composite(repaired_crop, original.crop(crop_box), context["blend_mask"])

    result = original.copy()
    result.paste(blended_crop, (crop_box[0], crop_box[1]))
    return result


def save_image(image, path):
    image.save(path, format="PNG")


def main():
    print()
    print("=" * 55)
    print("   ✨  Watermark Remover Experimental")
    print("=" * 55)
    print()

    # --- Step 1: Get folder path ---
    folder = input("📂 Enter the full path to your image folder:\n   > ").strip()
    folder = folder.strip("'\"")  # Remove quotes if user wraps the path

    if not os.path.isdir(folder):
        print(f"\n❌ Folder not found: {folder}")
        sys.exit(1)

    # --- Step 2: Get coordinates ---
    print()
    print("📐 Paste the coordinates from the picker (format: x,y,w,h or x,y,w,h,img_w,img_h):")
    coord_str = input("   > ").strip()

    try:
        x, y, w, h, reference_size = parse_coordinate_input(coord_str)
    except ValueError:
        print("\n❌ Invalid format. Expected: x,y,w,h or x,y,w,h,img_w,img_h")
        sys.exit(1)

    print(f"\n   Coordinates: x={x}, y={y}, w={w}, h={h}")

    # --- Step 3: Find images ---
    image_files = sorted(
        glob.glob(os.path.join(folder, '*.png')) +
        glob.glob(os.path.join(folder, '*.jpg')) +
        glob.glob(os.path.join(folder, '*.jpeg'))
    )

    if not image_files:
        print(f"\n❌ No PNG/JPG images found in: {folder}")
        sys.exit(1)

    image_sizes = [get_image_size(path) for path in image_files]
    unique_sizes = sorted(set(image_sizes))

    if reference_size is None:
        reference_size = image_sizes[0]
        if len(unique_sizes) > 1:
            print(
                f"   ℹ️ Mixed image sizes detected. Using the first image size "
                f"{reference_size[0]}x{reference_size[1]} as the coordinate reference."
            )
            print("      For exact scaling on future runs, copy the new 6-number picker format.")
    else:
        print(f"   Coordinate reference image: {reference_size[0]}x{reference_size[1]}")

    output_dir = os.path.join(folder, "cleaned")
    os.makedirs(output_dir, exist_ok=True)

    engine = os.getenv("WATERMARK_ENGINE", DEFAULT_ENGINE).strip().lower()
    if engine not in {"gemini", "opencv", "gpt", "hybrid"}:
        print(f"\n❌ Unsupported WATERMARK_ENGINE: {engine}")
        print("   Use one of: gemini, opencv, gpt, hybrid")
        sys.exit(1)

    if engine in {"gpt", "hybrid"} and not OPENAI_API_KEY:
        print(f"\n❌ The '{engine}' engine needs an OpenAI API key.")
        print('   Set it first:  export OPENAI_API_KEY="sk-..."')
        sys.exit(1)

    total = len(image_files)
    name_width = max(2, len(str(total)))
    print(f"\n🔍 Found {total} image(s) in the folder.")
    print(f"🛠️ Engine: {engine}")
    print(f"💾 Results will be saved to: {output_dir}")
    print()
    print("-" * 55)

    # --- Step 4: Process ---
    watermark_model = None
    if engine == "gemini":
        print("🧩 Building Gemini watermark model from the folder...")
        print("   Experimental mode adds a stronger residue cleanup pass.")
        watermark_model = build_gemini_watermark_model(
            image_files, image_sizes, x, y, w, h, reference_size
        )

    client = OpenAI(api_key=OPENAI_API_KEY) if engine in {"gpt", "hybrid"} else None
    success_count = 0
    fail_count = 0

    for idx, img_path in enumerate(image_files, 1):
        basename = os.path.basename(img_path)
        print(f"\n[{idx}/{total}] {basename}")

        # Rate-limit safety for API-backed runs.
        if idx > 1 and engine in {"gpt", "hybrid"}:
            time.sleep(2)

        try:
            target_size = image_sizes[idx - 1]
            scaled_x, scaled_y, scaled_w, scaled_h = scale_rect(
                x, y, w, h, reference_size, target_size
            )

            if target_size != reference_size:
                print(
                    f"   ↔️ Scaled box for {target_size[0]}x{target_size[1]} → "
                    f"x={scaled_x}, y={scaled_y}, w={scaled_w}, h={scaled_h}"
                )

            if engine == "gemini":
                print("   ⏳ Removing Gemini watermark by de-overlaying the selected box...")
                result_image = gemini_deoverlay(
                    img_path, scaled_x, scaled_y, scaled_w, scaled_h, watermark_model
                )
            else:
                img_buf, mask_buf, edit_context = prepare_local_edit(
                    img_path, scaled_x, scaled_y, scaled_w, scaled_h
                )

            if engine == "opencv":
                print("   ⏳ Applying OpenCV inpaint...")
                result_image = opencv_inpaint(edit_context)
            elif engine in {"gpt", "hybrid"}:
                print("   ⏳ Sending to GPT Image 1.5...")
                image_bytes = gpt_inpaint(client, img_buf, mask_buf, edit_context["edit_size"])
                result_image = merge_edited_region(image_bytes, edit_context)

                if engine == "hybrid" and not has_visible_change(edit_context["original"], result_image):
                    print("   ℹ️ GPT edit made no local change. Using OpenCV fallback...")
                    result_image = opencv_inpaint(edit_context)

            out_name = f"TH{idx:0{name_width}d}.png"
            out_path = os.path.join(output_dir, out_name)
            save_image(result_image, out_path)

            print(f"   ✅ Saved → {out_name}")
            success_count += 1

        except Exception as e:
            print(f"   ❌ Failed: {e}")
            fail_count += 1

    # --- Done ---
    print()
    print("=" * 55)
    print(f"   🎉 Done! {success_count} succeeded, {fail_count} failed.")
    print(f"   📁 Output: {output_dir}")
    print("=" * 55)
    print()


if __name__ == "__main__":
    main()
