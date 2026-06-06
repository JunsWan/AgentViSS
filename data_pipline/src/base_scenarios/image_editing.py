# Auto-merged image editing utilities for base scenario generation.



# ---- Group image editing ----

# -*- coding: utf-8 -*-
import argparse
import json
import os
import shutil
from pathlib import Path

from src.models.openai_client import GptImage
from src.models.prompts import PromptGenerator
from src.config.api import API_CONFIG

Prompt = PromptGenerator(templates_dir="../prompt_templates")
GptImage = GptImage(API_CONFIG)


def run_group_edit(scenario_dir):
    """
    Responsibilities:
        1. Read JSON
        2. Generate prompt
        3. Call gpt-image-1 to generate the edited group image
        4. Save it to edit/group.png
    """

    # ---------------------------
    # Read JSON
    # ---------------------------
    scenario_dir = Path(scenario_dir)
    json_path = scenario_dir / "meta.json"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    group_image = data["group_image"]

    if "baseinfo_edit" not in data:
        raise ValueError("JSON is missing baseinfo_edit; insert this field first.")

    target_appearances = data["baseinfo_edit"]

    # ---------------------------
    # Generate prompt
    # ---------------------------
    prompt = Prompt.generate_prompt(
        task="group_edit",
        data={"target_appearances": target_appearances}
    )

    # ---------------------------
    # Output paths
    # ---------------------------
    edit_dir = scenario_dir / "edit"
    edit_dir.mkdir(parents=True, exist_ok=True)

    raw_group_path = edit_dir / "group_raw.png"
    edited_group_path = edit_dir / "group.png"

    shutil.copy2(group_image, raw_group_path)
    print(f"Original group image saved: {raw_group_path}")

    # ---------------------------
    # Call gpt-image-1
    # ---------------------------
    print("\nGenerating edited group image...")
    GptImage.group_edit(group_image, prompt, str(edited_group_path))
    print(f"Group image editing complete: {edited_group_path}")

    return edited_group_path


def run_group_edit_batch(index_json):
    index_json = Path(index_json)
    if not index_json.exists():
        raise FileNotFoundError(f"index json not found: {index_json}")

    with open(index_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("index_json must be a JSON list of records")

    result_path = index_json.with_name(f"{index_json.stem}_group_edit_results.json")
    results = []
    ok = 0
    failed = 0

    for i, rec in enumerate(records):
        source_json = rec.get("source_json")
        if not source_json:
            print(f"[FAIL] idx={i} missing source_json")
            results.append({
                "idx": i,
                "source_json": None,
                "scenario_dir": None,
                "status": "failed",
                "error": "missing source_json",
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1
            continue

        scenario_dir = Path(source_json).parent
        if not scenario_dir.exists():
            print(f"[FAIL] idx={i} scenario_dir missing: {scenario_dir}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": "scenario_dir missing",
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1
            continue

        try:
            out_path = run_group_edit(scenario_dir)
            print(f"[OK] idx={i} -> {out_path}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "ok",
                "group_raw": str(scenario_dir / "edit" / "group_raw.png"),
                "group_edit": str(out_path),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            ok += 1
        except Exception as e:
            print(f"[FAIL] idx={i} scenario_dir={scenario_dir} err={e}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": str(e),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1

    print("\n===== GROUP EDIT DONE =====")
    print(f"OK: {ok}")
    print(f"FAILED: {failed}")
    print(f"RESULTS: {result_path}")


# ---- Group image postprocessing ----

# -*- coding: utf-8 -*-
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from src.config.paths import DATA_PIPELINE_ASSETS_ROOT


# ============================
# Configure YOLO model
# ============================
yolo_model = YOLO(str(DATA_PIPELINE_ASSETS_ROOT / "yolov_pt" / "yolov12n.pt"))


# ============================
# BBox area
# ============================
def bbox_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


# ============================
# BBox crop
# ============================
def crop(img, box):
    if box is None:
        return None
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    x1 = max(0, x1);  y1 = max(0, y1)
    x2 = min(w, x2);  y2 = min(h, y2)
    return img[y1:y2, x1:x2]


# ============================
# Adapt bbox coordinates to resized images
# ============================
def resize_bbox(box, old_w, old_h, new_w, new_h):
    if box is None:
        return None
    x1,y1,x2,y2 = box
    return [
        x1 * new_w / old_w,
        y1 * new_h / old_h,
        x2 * new_w / old_w,
        y2 * new_h / old_h
    ]


# ============================
# Main flow: match K people from left to right
# ============================
def run_group_postprocess(scenario_dir):
    """
    Input:
        scenario_dir = a concrete scenario directory, for example:
        "valid_scenario/scenario_001/"

    Automatically:
        - Reads JSON
        - Detects all people in the edited group image with YOLO
        - Selects the most prominent K people by largest area
        - Matches them one-to-one with original characters from left to right
        - Crops people and updates JSON
    """

    print("\n🔍 Running postprocess using LEFT→RIGHT matching ...")

    # ---------------------------------------------
    # Read JSON
    # ---------------------------------------------
    scenario_dir = Path(scenario_dir)
    json_path = scenario_dir / "meta.json"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    original_group = data["group_image"]
    edited_group_path = scenario_dir / "edit" / "group.png"

    old_boxes = {ch: info["group_body_bbox"] for ch, info in data["characters_bbox"].items()}
    characters = list(old_boxes.keys())

    K = len(characters)  # Original character count.

    # ---------------------------------------------
    # Read original and edited images
    # ---------------------------------------------
    old_img = cv2.imread(original_group)
    new_img = cv2.imread(edited_group_path)

    oh, ow = old_img.shape[:2]
    nh, nw = new_img.shape[:2]

    # Adapt to size changes.
    scaled_old_boxes = {
        ch: resize_bbox(bbox, ow, oh, nw, nh)
        for ch, bbox in old_boxes.items()
    }

    # ---------------------------------------------
    # Detect people in the edited image with YOLO.
    # ---------------------------------------------
    yolo_res = yolo_model(str(edited_group_path))[0]
    detected_boxes = [
        box.tolist()
        for box, cls in zip(yolo_res.boxes.xyxy.cpu().numpy(), yolo_res.boxes.cls.cpu().numpy())
        if int(cls) == 0
    ]

    print(f"🟦 YOLO detected {len(detected_boxes)} persons.")

    if len(detected_boxes) < K:
        print(f"Warning: not enough people detected by YOLO: {len(detected_boxes)} < original count {K}")

    # ---------------------------------------------
    # Step 1: select the K boxes with the largest area.
    # ---------------------------------------------
    detected_boxes = sorted(detected_boxes, key=lambda b: bbox_area(b), reverse=True)
    detected_boxes = detected_boxes[:K]
    if len(detected_boxes) < K:
        raise RuntimeError(f"detected persons not enough: {len(detected_boxes)} < {K}")

    # ---------------------------------------------
    # Step 2: sort detected boxes from left to right by x1.
    # ---------------------------------------------
    detected_boxes_sorted = sorted(detected_boxes, key=lambda b: b[0])

    # ---------------------------------------------
    # Step 3: sort original characters by the left-to-right order of old bboxes.
    # ---------------------------------------------
    characters_sorted = sorted(characters, key=lambda ch: scaled_old_boxes[ch][0])

    print("Left-to-right matching:")
    for i, ch in enumerate(characters_sorted):
        print(f"   {i+1}. {ch} ← box {detected_boxes_sorted[i]}")

    # Create new assignments.
    new_assignments = {
        ch: detected_boxes_sorted[i]
        for i, ch in enumerate(characters_sorted)
    }


    # ---------------------------------------------
    # Step 4: crop people.
    # ---------------------------------------------
    crops_dir = scenario_dir / "edit" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    for ch, box in new_assignments.items():
        crop_img = crop(new_img, box)
        new_name = data['baseinfo_edit'][ch]['name']
        save_path = crops_dir / f"{new_name}.jpg"
        cv2.imwrite(str(save_path), crop_img)

        data["characters_bbox"][ch]["group_body_bbox_after_edit"] = box
        data["characters_bbox"][ch]["edited_individual_image"] = str(save_path)

    # ---------------------------------------------
    # Step 5: save JSON.
    # ---------------------------------------------
    out_json_path = scenario_dir / "scene_updated.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Postprocess complete.")
    print("Person crop path:", crops_dir)
    print("👉 Updated JSON:", out_json_path)

    return out_json_path


def run_group_postprocess_batch(index_json):
    index_json = Path(index_json)
    if not index_json.exists():
        raise FileNotFoundError(f"index json not found: {index_json}")

    with open(index_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("index_json must be a JSON list of records")

    result_path = index_json.with_name(f"{index_json.stem}_group_postprocess_results.json")
    results = []
    ok = 0
    failed = 0

    for i, rec in enumerate(records):
        source_json = rec.get("source_json")
        if not source_json:
            print(f"[FAIL] idx={i} missing source_json")
            results.append({
                "idx": i,
                "source_json": None,
                "scenario_dir": None,
                "status": "failed",
                "error": "missing source_json",
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1
            continue

        scenario_dir = Path(source_json).parent
        if not scenario_dir.exists():
            print(f"[FAIL] idx={i} scenario_dir missing: {scenario_dir}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": "scenario_dir missing",
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1
            continue

        try:
            out_path = run_group_postprocess(scenario_dir)
            print(f"[OK] idx={i} -> {out_path}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "ok",
                "updated_json": str(out_path),
                "crops_dir": str(scenario_dir / "edit" / "crops"),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            ok += 1
        except Exception as e:
            print(f"[FAIL] idx={i} scenario_dir={scenario_dir} err={e}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": str(e),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1

    print("\n===== GROUP POSTPROCESS DONE =====")
    print(f"OK: {ok}")
    print(f"FAILED: {failed}")
    print(f"RESULTS: {result_path}")


# ---- Individual image editing ----

import argparse
import json
from pathlib import Path
import os
import cv2
import shutil
from insightface.app import FaceAnalysis

from src.models.openai_client import GptImage
from src.models.prompts import PromptGenerator
from src.config.api import API_CONFIG

def run_individual_pose_filter_and_edit(
    scenario_dir: Path,
    yaw_th: float = 15,
    pitch_th: float = 30,
    api_config: dict | None = None,
    ctx_id: int = 0,
):
    """
    For each single-person crop in scenario/edit/crops:
    - Frontal face: copy directly to edit/individual
    - Non-frontal face: call GPT Image for correction
    """

    scenario_dir = Path(scenario_dir)

    crop_dir = scenario_dir / "edit" / "crops"
    out_dir  = scenario_dir / "edit" / "individual"
    out_dir.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # 1. Initialize InsightFace
    # =====================================================
    app = FaceAnalysis(
        name=str(DATA_PIPELINE_ASSETS_ROOT / "insightface" / "buffalo_l"),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    # =====================================================
    # 2. Initialize GPT Image
    # =====================================================


    gpt_image = GptImage(API_CONFIG)
    prompt = PromptGenerator().generate_prompt(
        task="individual_edit",
        data={}
    )

    # =====================================================
    # 3. Main flow
    # =====================================================
    for file in os.listdir(crop_dir):
        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        crop_path = crop_dir / file
        out_path  = out_dir / file

        img = cv2.imread(str(crop_path))
        if img is None:
            print(f"[WARN] Could not read image: {file}")
            continue

        faces = app.get(img)

        # -------------------------
        # No face: copy directly.
        # -------------------------
        if len(faces) == 0:
            print(f"[NO FACE] {file} → copy")
            shutil.copy(crop_path, out_path)
            continue

        # -------------------------
        # Use the largest face.
        # -------------------------
        face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )

        yaw, pitch, roll = map(float, face.pose)

        frontal = abs(yaw) < yaw_th and abs(pitch) < pitch_th

        # -------------------------
        # Frontal face: copy directly.
        # -------------------------
        if frontal:
            print(f"[FRONTAL] {file} yaw={yaw:.1f}, pitch={pitch:.1f} → copy")
            shutil.copy(crop_path, out_path)

        # -------------------------
        # Non-frontal face: edit with GPT Image.
        # -------------------------
        else:
            print(f"[EDIT] {file} yaw={yaw:.1f}, pitch={pitch:.1f} → GPT edit")

            gpt_image.individual_edit(
                image=str(crop_path),
                prompt=prompt,
                output_path=str(out_path)
            )


def run_individual_edit_batch(index_json, yaw_th=15, pitch_th=30, ctx_id=0):
    index_json = Path(index_json)
    if not index_json.exists():
        raise FileNotFoundError(f"index json not found: {index_json}")

    with open(index_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("index_json must be a JSON list of records")

    result_path = index_json.with_name(f"{index_json.stem}_individual_edit_results.json")
    previous_results = []
    if result_path.exists():
        with open(result_path, "r", encoding="utf-8") as f:
            previous_results = json.load(f)
        if not isinstance(previous_results, list):
            raise ValueError(f"invalid result json: {result_path}")

    previous_by_idx = {
        item["idx"]: item
        for item in previous_results
        if isinstance(item, dict) and "idx" in item
    }

    results = []
    ok = 0
    failed = 0
    skipped = 0

    for i, rec in enumerate(records):
        previous = previous_by_idx.get(i)
        if previous and previous.get("status") == "ok":
            print(f"[SKIP] idx={i} already ok")
            results.append(previous)
            skipped += 1
            continue

        source_json = rec.get("source_json")
        if not source_json:
            print(f"[FAIL] idx={i} missing source_json")
            results.append({
                "idx": i,
                "source_json": None,
                "scenario_dir": None,
                "status": "failed",
                "error": "missing source_json",
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1
            continue

        scenario_dir = Path(source_json).parent
        if not scenario_dir.exists():
            print(f"[FAIL] idx={i} scenario_dir missing: {scenario_dir}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": "scenario_dir missing",
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1
            continue

        try:
            run_individual_pose_filter_and_edit(
                scenario_dir=scenario_dir,
                yaw_th=yaw_th,
                pitch_th=pitch_th,
                ctx_id=ctx_id,
            )
            print(f"[OK] idx={i} -> {scenario_dir}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "ok",
                "individual_dir": str(scenario_dir / "edit" / "individual"),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            ok += 1
        except Exception as e:
            print(f"[FAIL] idx={i} scenario_dir={scenario_dir} err={e}")
            results.append({
                "idx": i,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": str(e),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1

    print("\n===== INDIVIDUAL EDIT DONE =====")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"OK: {ok}")
    print(f"FAILED: {failed}")
    print(f"SKIPPED: {skipped}")
    print(f"RESULTS: {result_path}")



def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Edit and postprocess base scenario images.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    group = subparsers.add_parser("group", help="Run GPT group image edit")
    group.add_argument("--scenario-dir", required=True)
    group.add_argument("--index-json", default=None)

    post = subparsers.add_parser("postprocess", help="Detect/crop characters from edited group image")
    post.add_argument("--scenario-dir", default=None)
    post.add_argument("--index-json", default=None)

    individual = subparsers.add_parser("individual", help="Run individual pose filter/edit")
    individual.add_argument("--scenario-dir", default=None)
    individual.add_argument("--index-json", default=None)
    individual.add_argument("--yaw-th", type=float, default=15)
    individual.add_argument("--pitch-th", type=float, default=30)
    individual.add_argument("--ctx-id", type=int, default=0)

    args = parser.parse_args()

    if args.command == "group":
        if args.index_json:
            run_group_edit_batch(args.index_json)
        else:
            run_group_edit(args.scenario_dir)
        return

    if args.command == "postprocess":
        if args.index_json:
            run_group_postprocess_batch(args.index_json)
        elif args.scenario_dir:
            run_group_postprocess(args.scenario_dir)
        else:
            raise ValueError("postprocess requires --scenario-dir or --index-json")
        return

    if args.command == "individual":
        if args.index_json:
            run_individual_edit_batch(args.index_json, yaw_th=args.yaw_th, pitch_th=args.pitch_th, ctx_id=args.ctx_id)
        elif args.scenario_dir:
            run_individual_pose_filter_and_edit(
                scenario_dir=Path(args.scenario_dir),
                yaw_th=args.yaw_th,
                pitch_th=args.pitch_th,
                ctx_id=args.ctx_id,
            )
        else:
            raise ValueError("individual requires --scenario-dir or --index-json")


if __name__ == "__main__":
    main()
