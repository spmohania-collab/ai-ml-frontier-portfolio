from __future__ import annotations

import io
import time
from typing import Any, Literal

import cv2
from google import genai
from google.genai import types
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field


class ActionStep(BaseModel):
    action_type: Literal["CLICK", "TYPE"] = Field(description="UI action type: CLICK or TYPE")
    target_box_id: int = Field(description="Set-of-Mark Box ID [1..N] to interact with")
    x: int = Field(description="Exact center X coordinate in pixels")
    y: int = Field(description="Exact center Y coordinate in pixels")
    text_to_type: str | None = Field(default=None, description="Text to type if action_type is TYPE")
    reasoning: str = Field(description="Brief visual grounding explanation")


class ActionPlan(BaseModel):
    task_summary: str = Field(description="One-sentence summary of the UI action plan")
    steps: list[ActionStep] = Field(description="Ordered sequence of grounded UI actions")


MODEL_FALLBACK_CHAIN = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"]


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_synthetic_ui(screen_preset: str = "SaaS Analytics Console") -> tuple[Image.Image, list[dict[str, Any]]]:
    """
    Render a realistic mock SaaS/Desktop UI screen (1120x680) with buttons, search bar,
    toggle switches, nav tabs, and optional modal dialog at known ground-truth (x, y) coordinates.
    """
    W, H = 1120, 680
    img = Image.new("RGB", (W, H), (244, 246, 250))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20)
    f_body = _load_font(15)
    f_small = _load_font(13)

    gt_elements: list[dict[str, Any]] = []

    def add_box(name: str, x1: int, y1: int, x2: int, y2: int, fill: tuple, outline: tuple, text: str, text_color=(255, 255, 255), radius: int = 8):
        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, fill=fill, outline=outline, width=2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        draw.text((x1 + 14, y1 + max(6, (y2 - y1 - 16) // 2)), text, fill=text_color, font=f_body)
        gt_elements.append({"name": name, "cx": cx, "cy": cy, "bbox": (x1, y1, x2, y2)})

    # Top Window Chrome
    draw.rectangle([0, 0, W, 56], fill=(24, 34, 56))
    draw.text((24, 17), f"AcmeOS Cloud Studio — {screen_preset}", fill=(255, 255, 255), font=f_title)

    # Nav Tabs
    tabs = [("Tab: Overview", 30), ("Tab: Analytics", 180), ("Tab: Pipelines", 330), ("Tab: Settings", 480)]
    for idx, (label, tx) in enumerate(tabs):
        active = (idx == 1 and screen_preset == "SaaS Analytics Console") or (idx == 3 and screen_preset != "SaaS Analytics Console")
        bg = (37, 99, 235) if active else (51, 65, 85)
        add_box(label, tx, 74, tx + 135, 114, bg, (148, 163, 184), label.replace("Tab: ", ""), (255, 255, 255))

    # Search Input
    add_box("Search Input", 650, 74, 930, 114, (255, 255, 255), (148, 163, 184), "Search orders, users...", (100, 116, 139))

    # Primary Action Buttons (Top Right)
    add_box("Export CSV Button", 948, 74, 1090, 114, (5, 150, 105), (4, 120, 87), "Export CSV", (255, 255, 255))

    # Main Content Card
    draw.rounded_rectangle([30, 138, 1090, 645], radius=12, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.text((54, 158), "Operational Controls & Telemetry", fill=(30, 41, 59), font=f_title)

    # Toggle Switches
    add_box("Toggle: Dark Mode", 54, 210, 290, 256, (241, 245, 249), (148, 163, 184), "Dark Mode: OFF", (30, 41, 59))
    draw.rounded_rectangle([228, 221, 274, 245], radius=12, fill=(148, 163, 184))
    draw.ellipse([231, 224, 249, 242], fill=(255, 255, 255))

    add_box("Toggle: Auto-Sync", 320, 210, 560, 256, (241, 245, 249), (148, 163, 184), "Auto-Sync: ON", (30, 41, 59))
    draw.rounded_rectangle([498, 221, 544, 245], radius=12, fill=(37, 99, 235))
    draw.ellipse([523, 224, 541, 242], fill=(255, 255, 255))

    # Action Buttons Row
    add_box("Run Pipeline Button", 590, 210, 775, 256, (37, 99, 235), (29, 78, 216), "Run Pipeline", (255, 255, 255))
    add_box("Save Settings Button", 800, 210, 990, 256, (79, 70, 229), (67, 56, 202), "Save Settings", (255, 255, 255))

    # Data Table Preview Area (visual context)
    draw.rounded_rectangle([54, 286, 1066, 610], radius=10, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
    draw.text((74, 304), "Live Telemetry Rows: 12,000 | Active Warehouse: retail_warehouse.db", fill=(71, 85, 105), font=f_small)

    if screen_preset == "Confirm Deploy Modal":
        # Modal Dialog Overlay
        draw.rounded_rectangle([320, 320, 800, 560], radius=14, fill=(255, 255, 255), outline=(30, 41, 59), width=3)
        draw.text((350, 348), "Confirm Production Deployment?", fill=(15, 23, 42), font=f_title)
        draw.text((350, 390), "This will push INT8 quantized weights to prod.", fill=(71, 85, 105), font=f_body)
        add_box("Modal Cancel Button", 370, 480, 520, 526, (226, 232, 240), (148, 163, 184), "Cancel", (30, 41, 59))
        add_box("Modal Confirm Button", 560, 480, 750, 526, (220, 38, 38), (185, 28, 28), "Confirm Deploy", (255, 255, 255))

    return img, gt_elements


def detect_som_regions(
    pil_img: Image.Image,
    min_area: int = 1200,
    max_area: int = 90000,
) -> tuple[Image.Image, pd.DataFrame]:
    """
    Automated Set-of-Mark (SoM) Visual Region Detector using OpenCV Canny + findContours.
    Filters UI-sized rectangles, suppresses nested duplicates, draws crisp numbered [1], [2], ... boxes,
    and returns (annotated_pil_image, lookup_df).
    """
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Also include RETR_TREE to catch buttons inside cards
    contours_tree, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = gray.shape
    raw_boxes: list[tuple[int, int, int, int]] = []
    for cnt in list(contours) + list(contours_tree):
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < min_area or area > max_area:
            continue
        if w < 36 or h < 20 or w > img_w * 0.7 or h > img_h * 0.45:
            continue
        aspect = w / float(h)
        if aspect < 0.4 or aspect > 15.0:
            continue
        raw_boxes.append((x, y, x + w, y + h))

    # Deduplicate overlapping boxes (IoU > 0.55)
    raw_boxes.sort(key=lambda b: (b[1] // 20, b[0]))
    kept: list[tuple[int, int, int, int]] = []
    for box in raw_boxes:
        x1, y1, x2, y2 = box
        area_a = (x2 - x1) * (y2 - y1)
        duplicate = False
        for kx1, ky1, kx2, ky2 in kept:
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_b = (kx2 - kx1) * (ky2 - ky1)
                iou = inter / float(area_a + area_b - inter)
                if iou > 0.55:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(box)

    # Sort top-to-bottom, left-to-right and cap at 30 marks for clean grounding
    kept.sort(key=lambda b: (b[1] // 25, b[0]))
    kept = kept[:30]

    annotated = rgb.copy()
    records: list[dict[str, Any]] = []
    for idx, (x1, y1, x2, y2) in enumerate(kept, start=1):
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        w, h = x2 - x1, y2 - y1
        # Crisp blue/orange box + numbered badge [i]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (37, 99, 235), 2)
        badge = f"[{idx}]"
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        by1 = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, by1), (x1 + tw + 8, by1 + th + 8), (234, 88, 12), -1)
        cv2.putText(
            annotated,
            badge,
            (x1 + 4, by1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        records.append(
            {
                "Box ID": idx,
                "Center X": cx,
                "Center Y": cy,
                "Width x Height": f"{w} x {h}",
                "BBox": f"({x1}, {y1}, {x2}, {y2})",
            }
        )

    return Image.fromarray(annotated), pd.DataFrame(records)


def draw_target_crosshair(pil_img: Image.Image, steps: list[ActionStep]) -> Image.Image:
    """Draw a crisp red target crosshair at each predicted (X, Y) click location."""
    arr = np.array(pil_img.convert("RGB")).copy()
    for i, step in enumerate(steps, start=1):
        cx, cy = int(step.x), int(step.y)
        cv2.circle(arr, (cx, cy), 18, (220, 38, 38), 3)
        cv2.circle(arr, (cx, cy), 5, (220, 38, 38), -1)
        cv2.line(arr, (cx - 26, cy), (cx + 26, cy), (220, 38, 38), 2)
        cv2.line(arr, (cx, cy - 26), (cx, cy + 26), (220, 38, 38), 2)
        cv2.putText(
            arr,
            f"STEP {i} ({cx},{cy})",
            (cx + 20, max(20, cy - 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 38, 38),
            2,
            cv2.LINE_AA,
        )
    return Image.fromarray(arr)


def plan_actions_with_gemini(
    api_key: str,
    annotated_img: Image.Image,
    lookup_df: pd.DataFrame,
    task: str,
    preferred_model: str = "gemini-2.5-flash",
) -> tuple[ActionPlan, str]:
    """Send Set-of-Mark annotated image + coordinate lookup table to Gemini with 503/429 fallback."""
    buf = io.BytesIO()
    annotated_img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    table_text = lookup_df.to_string(index=False)
    prompt = (
        f"USER TASK: {task}\n\n"
        f"DETECTED SET-OF-MARK BOUNDING BOXES:\n{table_text}\n\n"
        "Inspect the numbered [1], [2], ... boxes in the attached UI screenshot, pick the exact Box ID(s) "
        "and their Center X, Center Y coordinates from the table, and return the structured ActionPlan."
    )

    client = genai.Client(api_key=api_key)
    chain = [preferred_model] + [m for m in MODEL_FALLBACK_CHAIN if m != preferred_model]
    last_err: Exception | None = None

    for model_name in chain:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "You are a Computer-Use Visual Grounding Agent. "
                            "Match the user's requested UI controls to the exact numbered Set-of-Mark [Box ID] in the image "
                            "and return exact Center X, Center Y coordinates from the provided lookup table."
                        ),
                        response_mime_type="application/json",
                        response_schema=ActionPlan,
                        temperature=0.1,
                    ),
                )
                return ActionPlan.model_validate_json(resp.text), model_name
            except Exception as exc:
                last_err = exc
                if any(code in str(exc) for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                raise
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def simulate_grounded_plan(
    task: str,
    lookup_df: pd.DataFrame,
    gt_elements: list[dict[str, Any]] | None = None,
) -> ActionPlan:
    """Offline fallback planner matching task keywords to detected SoM boxes when no API key is provided."""
    steps: list[ActionStep] = []
    if lookup_df.empty:
        return ActionPlan(task_summary="No UI boxes detected.", steps=[])

    task_l = task.lower()
    matched_boxes: list[tuple[int, int, int, str]] = []

    if gt_elements:
        for el in gt_elements:
            name_l = el["name"].lower()
            keywords = [w for w in name_l.replace(":", "").split() if len(w) > 2]
            if any(k in task_l for k in keywords):
                # Find closest SoM box to ground truth center
                dists = ((lookup_df["Center X"] - el["cx"]) ** 2 + (lookup_df["Center Y"] - el["cy"]) ** 2)
                best_row = lookup_df.loc[dists.idxmin()]
                matched_boxes.append(
                    (int(best_row["Box ID"]), int(best_row["Center X"]), int(best_row["Center Y"]), el["name"])
                )

    if not matched_boxes:
        first = lookup_df.iloc[0]
        matched_boxes.append((int(first["Box ID"]), int(first["Center X"]), int(first["Center Y"]), "Primary UI Control"))

    for box_id, cx, cy, label in matched_boxes:
        is_type = "search" in label.lower() or "type" in task_l and "input" in label.lower()
        steps.append(
            ActionStep(
                action_type="TYPE" if is_type else "CLICK",
                target_box_id=box_id,
                x=cx,
                y=cy,
                text_to_type="revenue_report" if is_type else None,
                reasoning=f"Grounded '{label}' to Set-of-Mark Box [{box_id}] at ({cx}, {cy}).",
            )
        )

    return ActionPlan(
        task_summary=f"Simulated grounding plan for: {task}",
        steps=steps,
    )
