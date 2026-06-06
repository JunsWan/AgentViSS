"""Frame selection, valid scenario construction, and quality statistics utilities."""



# ===== Frame selection =====

# -*- coding: utf-8 -*-
import os
import json
import cv2
from pathlib import Path
import numpy as np
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
import insightface
from src.config.paths import DATA_PIPELINE_ROOT

# =====================================================
# Path Config
# =====================================================
BASE_DIR = DATA_PIPELINE_ROOT
KEYFRAME_ROOT = os.getenv(
    "DATA_PIPELINE_KEYFRAME_ROOT",
    str(BASE_DIR / "scenario_keyframes" / "scenario_collection"),
)
OUTPUT_ROOT = os.getenv(
    "DATA_PIPELINE_FRAME_SELECTION_OUTPUT_ROOT",
    str(BASE_DIR / "output" / "scenario_collection"),
)
INPUT_ROOT = os.getenv(
    "DATA_PIPELINE_ALIGNMENT_ROOT",
    str(BASE_DIR / "compared_script_subtitle" / "scenario_collection"),
)

PUBLIC_REF = str(Path(KEYFRAME_ROOT) / "character_reference" / "public_character" / "public_reference.json")

# =====================================================
# Hyper Params
# =====================================================
SIM_THRESHOLD = 0.25          # face similarity
EXTRA_FACE_PENALTY = 0.8
FRONTAL_WEIGHT = 0.5
SHARPNESS_WEIGHT = 0.3

# =====================================================
# Load InsightFace
# =====================================================
print("🚀 Loading InsightFace...")
app = insightface.app.FaceAnalysis(
    name="buffalo_l",
    providers=["CUDAExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))

# =====================================================
# Utils
# =====================================================
def cosine(a, b):
    return float(np.dot(a, b) / (norm(a) * norm(b)))

def get_faces(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return []
    return app.get(img)

def face_frontal_score(face):
    """Higher scores mean yaw and pitch are closer to frontal."""
    if face.pose is None:
        return 0.0
    yaw, pitch, _ = face.pose
    return float(1.0 - min(abs(yaw), 45) / 45.0) * \
           float(1.0 - min(abs(pitch), 45) / 45.0)

def face_sharpness(face):
    x1, y1, x2, y2 = map(int, face.bbox)
    return float((x2 - x1) * (y2 - y1))

# =====================================================
# Load Reference Embeddings
# =====================================================
def load_reference_embeddings(episode):
    refs = {}

    def load_ref(json_path):
        if not os.path.exists(json_path):
            return
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            for name, img in item.items():
                faces = get_faces(img)
                if faces:
                    faces.sort(
                        key=lambda f: face_sharpness(f),
                        reverse=True
                    )
                    refs[name] = faces[0].embedding

    load_ref(PUBLIC_REF)
    load_ref(f"{KEYFRAME_ROOT}/character_reference/{episode}/{episode}_reference.json")

    return refs

# =====================================================
# Group Frame Selection (Two-Stage)
# =====================================================
def select_best_group_frame(folder, characters, ref_map):
    images = list(Path(folder).glob("*.jpg"))
    if not images:
        return None, {}

    records = []

    for img in images:
        faces = get_faces(str(img))
        if not faces:
            continue

        face_embs = [f.embedding for f in faces]

        sim_matrix = []
        valid_chars = []

        for ch in characters:
            if ch not in ref_map:
                continue
            sims = [cosine(ref_map[ch], fe) for fe in face_embs]
            sim_matrix.append(sims)
            valid_chars.append(ch)

        if not sim_matrix:
            continue

        sim_matrix = np.array(sim_matrix)

        if sim_matrix.shape[0] > sim_matrix.shape[1]:
            idx = np.argsort(sim_matrix.sum(axis=1))[-sim_matrix.shape[1]:]
            sim_matrix = sim_matrix[idx]
            valid_chars = [valid_chars[i] for i in idx]

        row_ind, col_ind = linear_sum_assignment(-sim_matrix)

        matched = {}
        score_sum = 0
        frontal_sum = 0
        sharp_sum = 0
        matched_count = 0

        for r, c in zip(row_ind, col_ind):
            if sim_matrix[r, c] >= SIM_THRESHOLD:
                matched_count += 1
                matched[valid_chars[r]] = {
                    "bbox": faces[c].bbox.tolist(),
                    "similarity": float(sim_matrix[r, c])
                }
                score_sum += sim_matrix[r, c]
                frontal_sum += face_frontal_score(faces[c])
                sharp_sum += face_sharpness(faces[c])

        extra_faces = len(faces) - matched_count

        records.append({
            "img": str(img),
            "matched_count": matched_count,
            "matched": matched,
            "score_sum": score_sum,
            "extra_faces": extra_faces,
            "frontal": frontal_sum,
            "sharp": sharp_sum
        })

    if not records:
        return None, {}

    # ===== Stage 1: maximize character coverage =====
    max_cover = max(r["matched_count"] for r in records)
    candidates = [r for r in records if r["matched_count"] == max_cover]

    # ===== Stage 2: soft ranking =====
    def soft_score(r):
        return (
            r["score_sum"]
            - EXTRA_FACE_PENALTY * r["extra_faces"]
            + FRONTAL_WEIGHT * r["frontal"]
            + SHARPNESS_WEIGHT * r["sharp"]
        )

    best = max(candidates, key=soft_score)
    return best["img"], best["matched"]

# =====================================================
# Individual Frame Selection
# =====================================================
def select_individual_frames(folder, character, ref_emb):
    images = list(Path(folder).glob("*.jpg"))
    best = None
    best_score = -1

    for img in images:
        faces = get_faces(str(img))
        for f in faces:
            sim = cosine(ref_emb, f.embedding)
            if sim < SIM_THRESHOLD:
                continue

            extra_faces = len(faces) - 1
            score = (
                sim
                - EXTRA_FACE_PENALTY * extra_faces
                + FRONTAL_WEIGHT * face_frontal_score(f)
                + SHARPNESS_WEIGHT * face_sharpness(f)
            )

            if score > best_score:
                best_score = score
                best = {
                    "image": str(img),
                    "bbox": f.bbox.tolist(),
                    "similarity": float(sim)
                }

    return best

# =====================================================
# Main Pipeline
# =====================================================
def process_episode(episode):
    infile = f"{INPUT_ROOT}/match_new/{episode}_match_with_merge.json"
    outfile = f"{OUTPUT_ROOT}/{episode}/{episode}_final.json"

    if not os.path.exists(infile):
        print(f"❌ Missing {infile}")
        return

    with open(infile, "r", encoding="utf-8") as f:
        data = json.load(f)

    ref_map = load_reference_embeddings(episode)
    results = []

    for item in data:
        scene = item["scene"]
        scenario = item["scenario"]
        characters = item.get("characters", [])

        folder = f"{KEYFRAME_ROOT}/episode_{episode}/scene{scene:02d}_scenario{scenario:02d}"

        group_img, group_chars = select_best_group_frame(folder, characters, ref_map)

        individuals = {}
        for ch in characters:
            if ch in ref_map:
                individuals[ch] = select_individual_frames(
                    folder, ch, ref_map[ch]
                )

        item["group_frame"] = {
            "image": group_img,
            "characters": group_chars
        }
        item["individual_frames"] = individuals

        results.append(item)


    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"✅ Episode {episode} done → {outfile}")

# =====================================================
# Run
# =====================================================


# ===== Valid scenario construction =====

# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
from src.config.paths import DATA_PIPELINE_ROOT

# ===============================
# Path configuration
# ===============================
BASE_DIR = DATA_PIPELINE_ROOT
OUTPUT_ROOT = str(BASE_DIR / "output" / "scenario_collection")
VALID_ROOT = f"{BASE_DIR}/valid_scenario"

GROUP_JSON_NAME = "_final.json"

EPISODES = [
    '101', '102', '103', '104', '105', '106', '107',
    '110', '111', '112', '113', '114', '115', '116',
    '119', '120', '121', '123', '124'
]

# YOLO person detector
yolo_model = YOLO(str(DATA_PIPELINE_ROOT / "src/yolov_pt/yolov12n.pt"))

# similarity threshold (for earlier steps)
THRESHOLD = 0.35


# ===============================
# Helper functions
# ===============================
def head_inside_person(head_box, person_box):
    """Return whether head_box is fully inside person_box."""
    hx1, hy1, hx2, hy2 = head_box
    px1, py1, px2, py2 = person_box
    return hx1 >= px1 and hy1 >= py1 and hx2 <= px2 and hy2 <= py2


def find_person_body(img_path, head_bbox):
    """
    Find the corresponding person body bbox for a head_bbox in an image.
    If the head falls inside multiple person boxes, choose the one where the head is highest.
    """
    results = yolo_model(img_path)[0]

    candidate_boxes = []
    hx1, hy1, hx2, hy2 = head_bbox
    head_center_y = (hy1 + hy2) / 2

    for box, cls in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy()):
        if int(cls) != 0:
            continue

        x1, y1, x2, y2 = box
        # Check whether the head is inside this body box.
        if head_inside_person(head_bbox, box):
            body_h = y2 - y1
            vertical_ratio = (head_center_y - y1) / (body_h + 1e-6)

            candidate_boxes.append((vertical_ratio, box))

    # If no matching person box was detected.
    if not candidate_boxes:
        return None

    # Prefer boxes where the head is closer to the top.
    candidate_boxes.sort(key=lambda x: x[0])

    best_box = candidate_boxes[0][1].tolist()
    return best_box



def crop_image(img, box):
    """Crop the image region corresponding to box."""
    x1, y1, x2, y2 = map(int, box)
    h, w = img.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w, x2); y2 = min(h, y2)
    return img[y1:y2, x1:x2]


def draw_box(img, box, label):
    """Draw a bounding box on the image."""
    if box is None:
        return
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
    cv2.putText(img, label, (x1+5, y1+20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)


def assign_bodies_global(img_path, head_bboxes):
    """
    Use Hungarian matching for global head-to-body assignment.
    head_bboxes: dict { character: head_bbox }
    return: dict { character: assigned_body_bbox }
    """
    results = yolo_model(img_path)[0]

    # All detected body boxes.
    body_boxes = []
    for box, cls in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.cls.cpu().numpy()):
        if int(cls) == 0:  # person
            body_boxes.append(box.tolist())

    num_heads = len(head_bboxes)
    num_bodies = len(body_boxes)

    if num_bodies == 0:
        return {ch: None for ch in head_bboxes}

    # cost matrix (heads × bodies)
    cost_matrix = np.zeros((num_heads, num_bodies))

    characters = list(head_bboxes.keys())

    for i, ch in enumerate(characters):
        hx1, hy1, hx2, hy2 = head_bboxes[ch]
        head_center = np.array([(hx1+hx2)/2, (hy1+hy2)/2])

        for j, body in enumerate(body_boxes):
            bx1, by1, bx2, by2 = body
            body_center = np.array([(bx1+bx2)/2, (by1+by2)/2])
            body_h = by2 - by1

            # Vertical penalty: the head should be close to the top of the body.
            vert = abs((hy1+hy2)/2 - by1) / body_h

            # horizontal distance
            horiz = abs(head_center[0] - body_center[0]) / (bx2 - bx1)

            # if head not inside body, big penalty
            inside = 0 if (hx1>=bx1 and hy1>=by1 and hx2<=bx2 and hy2<=by2) else 5

            cost_matrix[i,j] = vert * 1.0 + horiz * 1.0 + inside

    # Hungarian
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    assignments = {}
    for r, c in zip(row_ind, col_ind):
        ch = characters[r]
        assignments[ch] = body_boxes[c]

    return assignments

# ===============================
# Main flow: generate body boxes and save images
# ===============================
def refine_scenarios(episodes):
    for ep in episodes:
        print(f"\n==============================")
        print(f"📌 Refining Episode {ep}")
        print("==============================")

        group_json_file = f"{OUTPUT_ROOT}/{ep}/{ep}{GROUP_JSON_NAME}"
        if not os.path.exists(group_json_file):
            print(f"❌ Missing group JSON: {group_json_file}")
            continue

        with open(group_json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for item in data:

            scene = item.get("scene")
            scenario = item.get("scenario")
            characters = item.get("characters", [])

            group_info = item.get("group_frame", {})
            group_img_path = group_info.get("image")
            char_head_locs = group_info.get("characters", {})  # {ch: {bbox, similarity}}

            if not group_img_path or not os.path.exists(group_img_path):
                print(f"⚠ Missing group image for scene {scene}, scenario {scenario}")
                continue

            # Output directory
            out_dir = f"{VALID_ROOT}/{ep}/scene{scene:02d}_scenario{scenario:02d}"
            os.makedirs(out_dir, exist_ok=True)

            # Read group image
            group_img = cv2.imread(group_img_path)

            # Initialize final_json structure
            final_json = {
                "episode": ep,
                "scene": scene,
                "scenario": scenario,
                "characters": characters,
                "scenario_dialog": item.get("scenario_dialog", []),
                "group_image": f"{out_dir}/group.jpg",
                "characters_bbox": {}
            }

            # ======================================================
            # A. Global head-to-body matching on the group image with Hungarian matching
            # ======================================================

            # Collect all valid head bboxes.
            head_bboxes_dict = {
                ch: info["bbox"]
                for ch, info in char_head_locs.items()
                if isinstance(info, dict) and info.get("bbox") is not None
            }

            if len(head_bboxes_dict) == 0:
                print(f"⚠ No valid head bboxes for scene {scene}, scenario {scenario}")
                continue

            # Global matching.
            body_assignments = assign_bodies_global(group_img_path, head_bboxes_dict)
            # Result format: {ch: body_bbox}

            # Draw head boxes on the group image.
            for ch, head_box in head_bboxes_dict.items():
                if head_box is not None:
                    draw_box(group_img, head_box, ch)

            # Save group image.
            cv2.imwrite(f"{out_dir}/group.jpg", group_img)

            # ======================================================
            # B. Process body boxes for individual images
            # ======================================================

            image_check = item.get("image_check", {})

            for ch in characters:

                group_head_bbox = head_bboxes_dict.get(ch)
                group_body_bbox = body_assignments.get(ch)

                char_info = image_check.get(ch, {})
                match = char_info.get("match", False)

                # Base template
                base_result = {
                    "group_head_bbox": group_head_bbox,
                    "group_body_bbox": group_body_bbox,
                    "individual_head_bbox": None,
                    "individual_body_bbox": None,
                    "individual_image": None
                }

                # If there is no individual-image match.
                if not match:
                    final_json["characters_bbox"][ch] = base_result
                    continue

                indiv_img_path = char_info.get("image")
                indiv_head_bbox = char_info.get("bbox")

                # Missing individual-image data.
                if not indiv_img_path or not os.path.exists(indiv_img_path):
                    final_json["characters_bbox"][ch] = base_result
                    continue

                # Missing individual head bbox; skip find_person_body.
                if indiv_head_bbox is None:
                    base_result["individual_image"] = indiv_img_path
                    final_json["characters_bbox"][ch] = base_result
                    continue

                # Load individual image.
                indiv_img = cv2.imread(indiv_img_path)

                # Find body_bbox in the individual image.
                indiv_body_bbox = find_person_body(indiv_img_path, indiv_head_bbox)

                # Draw boxes.
                draw_box(indiv_img, indiv_head_bbox, ch)

                # Save individual image.
                indiv_save_path = f"{out_dir}/{ch}.jpg"
                cv2.imwrite(indiv_save_path, indiv_img)

                # Write result.
                final_json["characters_bbox"][ch] = {
                    "group_head_bbox": group_head_bbox,
                    "group_body_bbox": group_body_bbox,
                    "individual_head_bbox": indiv_head_bbox,
                    "individual_body_bbox": indiv_body_bbox,
                    "individual_image": indiv_save_path
                }

            # ======================================================
            # C. Save JSON
            # ======================================================
            save_json_path = f"{out_dir}/scene{scene:02d}_scenario{scenario:02d}.json"
            with open(save_json_path, "w", encoding="utf-8") as f:
                json.dump(final_json, f, ensure_ascii=False, indent=2)

        print(f"✔ Episode {ep} refinement DONE\n")


# ===============================
# Run
# ===============================


# ===== Scenario quality statistics =====

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from src.config.paths import DATA_PIPELINE_ROOT, DEFAULT_EPISODES


def find_json_in_folder(folder: Path) -> Path | None:
    json_path = folder / f"{folder.name}.json"
    return json_path if json_path.exists() else None


def _load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_high_quality(json_path: Path | None) -> bool:
    if json_path is None or not json_path.exists():
        return False
    data = _load_json(json_path)
    for info in data.get("characters_bbox", {}).values():
        if info.get("group_body_bbox") in [None, [], {}]:
            return False
    return True


def is_people_over_half(json_path: Path | None) -> bool:
    if json_path is None or not json_path.exists():
        return False
    data = _load_json(json_path)
    characters = data.get("characters", [])
    if not characters:
        return False
    detected_count = sum(
        1
        for info in data.get("characters_bbox", {}).values()
        if info.get("group_body_bbox") not in [None, [], {}]
    )
    return detected_count >= len(characters) / 2


def parse_scene_scenario(folder_name: str) -> Tuple[int | None, int | None]:
    try:
        scene_part, scenario_part = folder_name.split("_")
        return int(scene_part.replace("scene", "")), int(scenario_part.replace("scenario", ""))
    except Exception:
        return None, None


def stats_episode(valid_root: Path, episode: str, high_quality_indices: List[Dict]) -> Tuple[int, int, int, int]:
    episode_dir = valid_root / episode
    if not episode_dir.exists():
        print(f"[WARN] Episode folder missing: {episode_dir}")
        return 0, 0, 0, 0

    total = high_quality = over_half = single_or_empty = 0
    scenario_dirs = sorted(p for p in episode_dir.iterdir() if p.is_dir())

    for scenario_dir in scenario_dirs:
        total += 1
        json_path = find_json_in_folder(scenario_dir)
        if json_path is None:
            continue

        data = _load_json(json_path)
        if len(data.get("characters", [])) <= 1:
            single_or_empty += 1

        if is_high_quality(json_path):
            high_quality += 1
            scene, scenario = parse_scene_scenario(scenario_dir.name)
            high_quality_indices.append({
                "episode": episode,
                "scene": scene,
                "scenario": scenario,
                "folder": scenario_dir.name,
                "json_path": str(json_path),
            })

        if is_people_over_half(json_path):
            over_half += 1

    return total, high_quality, over_half, single_or_empty


def run_quality_stats(valid_root: Path, output_json: Path, episodes=DEFAULT_EPISODES) -> List[Dict]:
    grand_total = grand_high = grand_over_half = grand_single_or_empty = 0
    high_quality_indices: List[Dict] = []

    for episode in episodes:
        total, high, over_half, single_or_empty = stats_episode(valid_root, episode, high_quality_indices)
        grand_total += total
        grand_high += high
        grand_over_half += over_half
        grand_single_or_empty += single_or_empty
        print(
            f"{episode}: total={total}, high_quality={high}, "
            f"people_over_half={over_half}, characters<=1={single_or_empty}"
        )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(high_quality_indices, f, ensure_ascii=False, indent=2)

    print("overall:")
    print(f"  total={grand_total}")
    print(f"  high_quality={grand_high}")
    print(f"  people_over_half={grand_over_half}")
    print(f"  characters<=1={grand_single_or_empty}")
    print(f"[OK] high-quality index saved to {output_json}")
    return high_quality_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute valid_scenario quality statistics.")
    parser.add_argument("--valid-root", default=str(DATA_PIPELINE_ROOT / "valid_scenario"))
    parser.add_argument(
        "--output-json",
        default=str(DATA_PIPELINE_ROOT / "valid_scenario/high_quality_scenarios_index.json"),
    )
    parser.add_argument("--episodes", nargs="*", default=DEFAULT_EPISODES)
    args = parser.parse_args()

    run_quality_stats(
        valid_root=Path(args.valid_root),
        output_json=Path(args.output_json),
        episodes=args.episodes,
    )
