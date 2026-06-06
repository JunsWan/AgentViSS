import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from src.config.paths import DATA_PIPELINE_ASSETS_ROOT

try:
    from ultralytics import YOLO
    _HAS_YOLO = True
except Exception:
    _HAS_YOLO = False


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    na = np.linalg.norm(a) + 1e-9
    nb = np.linalg.norm(b) + 1e-9
    return float(np.dot(a, b) / (na * nb))


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return float(inter / union)


def build_name_mapping(baseinfo_edit: dict) -> dict:
    return {
        old_name: info["name"]
        for old_name, info in baseinfo_edit.items()
        if isinstance(info, dict) and "name" in info
    }


def replace_character_names(text: str, name_map: dict) -> str:
    if not text or not name_map:
        return text

    sorted_names = sorted(name_map.keys(), key=len, reverse=True)
    for old in sorted_names:
        pattern = r"\b{}\b".format(re.escape(old))
        text = re.sub(pattern, name_map[old], text)
    return text


def to_base_scenarios_path(path: Path) -> str:
    parts = path.parts
    if "base_scenarios" in parts:
        idx = parts.index("base_scenarios")
        return Path(*parts[idx:]).as_posix()
    return str(path)


class GroupLabeler:
    def __init__(
        self,
        face_model_name: str = str(DATA_PIPELINE_ASSETS_ROOT / "insightface" / "buffalo_l"),
        face_det_size: Tuple[int, int] = (640, 640),
        ctx_id: int = 0,
        prefer_gpu: bool = True,
        use_yolo: bool = True,
        yolo_model: str = str(DATA_PIPELINE_ASSETS_ROOT / "yolov_pt" / "yolov12n.pt"),
    ):
        providers = ["CPUExecutionProvider"]
        if prefer_gpu:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.face_app = FaceAnalysis(name=face_model_name, providers=providers)
        self.face_app.prepare(ctx_id=ctx_id, det_size=face_det_size)

        self.use_yolo = bool(use_yolo and _HAS_YOLO)
        self.yolo = YOLO(yolo_model) if self.use_yolo else None

    def _load_json(self, path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_json(self, path: Path, obj: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    def _get_largest_face(self, img_bgr: np.ndarray):
        faces = self.face_app.get(img_bgr)
        if not faces:
            return None
        return max(faces, key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))

    def _get_face_embedding_from_path(self, img_path: Path) -> Optional[np.ndarray]:
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        face = self._get_largest_face(img)
        if face is None:
            return None
        return face.embedding

    def _get_all_faces_in_group(self, group_bgr: np.ndarray):
        return self.face_app.get(group_bgr) or []

    def _detect_person_bboxes_yolo(self, group_bgr: np.ndarray) -> List[np.ndarray]:
        if not self.use_yolo or self.yolo is None:
            return []
        result = self.yolo(group_bgr)[0]
        bboxes = []
        for box, cls in zip(result.boxes.xyxy, result.boxes.cls):
            if int(cls) == 0:
                bboxes.append(box.detach().cpu().numpy().astype(np.float32))
        return bboxes

    def _expand_face_to_body(
        self,
        face_bbox: np.ndarray,
        img_h: int,
        img_w: int,
        y_down: float = 3.5,
        x_expand: float = 1.2,
    ) -> np.ndarray:
        x1, y1, x2, y2 = face_bbox.astype(np.float32)
        face_h = max(1.0, y2 - y1)
        return np.array(
            [
                max(0.0, x1 - face_h * x_expand),
                max(0.0, y1 - face_h * 0.2),
                min(float(img_w), x2 + face_h * x_expand),
                min(float(img_h), y2 + face_h * y_down),
            ],
            dtype=np.float32,
        )

    def _assign_body_bbox(
        self,
        face_bbox: np.ndarray,
        person_bboxes: List[np.ndarray],
        img_h: int,
        img_w: int,
    ) -> np.ndarray:
        expanded = self._expand_face_to_body(face_bbox, img_h, img_w)
        if not person_bboxes:
            return expanded

        best_iou = -1.0
        best_box = None
        for person_bbox in person_bboxes:
            score = iou_xyxy(expanded, person_bbox)
            if score > best_iou:
                best_iou = score
                best_box = person_bbox

        if best_box is None or best_iou < 0.05:
            return expanded
        return best_box.astype(np.float32)

    def _match_identities_unique(
        self,
        name2emb: Dict[str, Optional[np.ndarray]],
        group_faces: List,
    ) -> Dict[str, Optional[int]]:
        names = list(name2emb.keys())
        if not group_faces:
            return {name: None for name in names}

        pairs = []
        for name in names:
            emb = name2emb[name]
            if emb is None:
                continue
            for idx, face in enumerate(group_faces):
                pairs.append((cosine_sim(emb, face.embedding), name, idx))

        pairs.sort(key=lambda item: item[0], reverse=True)
        assigned_names = set()
        assigned_faces = set()
        name2idx = {name: None for name in names}
        for _, name, idx in pairs:
            if name in assigned_names or idx in assigned_faces:
                continue
            name2idx[name] = idx
            assigned_names.add(name)
            assigned_faces.add(idx)
        return name2idx

    def _resolve_crop_path(self, crops_dir: Path, new_name: str) -> Optional[Path]:
        for ext in (".jpg", ".png", ".jpeg"):
            path = crops_dir / f"{new_name}{ext}"
            if path.exists():
                return path
        return None

    def _resolve_individual_path(self, scenario_dir: Path, new_name: str) -> Path:
        individual_dir = scenario_dir / "edit" / "individual"
        for ext in (".jpg", ".png", ".jpeg"):
            path = individual_dir / f"{new_name}{ext}"
            if path.exists():
                return path
        crop_path = self._resolve_crop_path(scenario_dir / "edit" / "crops", new_name)
        if crop_path is not None:
            return crop_path
        return individual_dir / f"{new_name}.jpg"

    def save_labeled_group_image(
        self,
        group_image_path: Path,
        characters_bbox: Dict[str, dict],
        out_path: Path,
        font_scale: float = 0.9,
        thickness: int = 2,
    ) -> Path:
        img = cv2.imread(str(group_image_path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {group_image_path}")

        h, w = img.shape[:2]

        def clamp_box(box):
            x1, y1, x2, y2 = [float(v) for v in box]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            return int(x1), int(y1), int(x2), int(y2)

        for name, info in characters_bbox.items():
            head_box = info.get("group_head_bbox")
            body_box = info.get("group_body_bbox")
            anchor_box = head_box or body_box
            if anchor_box is None:
                continue

            x1, y1, x2, y2 = clamp_box(anchor_box)
            tx = x1
            ty = max(20, y1 - 8)
            cv2.putText(
                img,
                name,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 255, 0),
                thickness,
                cv2.LINE_AA,
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
        return out_path

    def build_base_json(self, scene_json_path: Path, save_as: str = "base.json") -> Path:
        scene_json_path = Path(scene_json_path)
        scenario_dir = scene_json_path.parent
        scene_data = self._load_json(scene_json_path)

        group_img_path = scenario_dir / "edit" / "group.png"
        crops_dir = scenario_dir / "edit" / "crops"
        verify_img_path = scenario_dir / "edit" / "group_labeled.png"

        if not group_img_path.exists():
            raise FileNotFoundError(f"group.png not found: {group_img_path}")
        if not crops_dir.exists():
            raise FileNotFoundError(f"crops dir not found: {crops_dir}")

        baseinfo_edit = scene_data.get("baseinfo_edit", {})
        if not baseinfo_edit:
            raise ValueError(f"baseinfo_edit missing in {scene_json_path}")

        old_chars = scene_data.get("characters", [])
        old2new = {
            old_name: baseinfo_edit[old_name]["name"]
            for old_name in old_chars
            if old_name in baseinfo_edit and "name" in baseinfo_edit[old_name]
        }
        new_names = [old2new[old_name] for old_name in old_chars if old_name in old2new]

        group_bgr = cv2.imread(str(group_img_path))
        if group_bgr is None:
            raise RuntimeError(f"failed to read group image: {group_img_path}")
        img_h, img_w = group_bgr.shape[:2]

        name2emb: Dict[str, Optional[np.ndarray]] = {}
        for old_name in old_chars:
            if old_name not in old2new:
                continue
            new_name = old2new[old_name]
            crop_path = self._resolve_crop_path(crops_dir, new_name)
            name2emb[new_name] = self._get_face_embedding_from_path(crop_path) if crop_path else None

        group_faces = self._get_all_faces_in_group(group_bgr)
        name2face_idx = self._match_identities_unique(name2emb, group_faces)
        person_bboxes = self._detect_person_bboxes_yolo(group_bgr)

        scene_bboxes = scene_data.get("characters_bbox", {}) or {}
        characters_bbox = {}
        for old_name in old_chars:
            if old_name not in old2new:
                continue

            new_name = old2new[old_name]
            face_idx = name2face_idx.get(new_name)

            if face_idx is not None:
                face = group_faces[face_idx]
                head_bbox = face.bbox.astype(np.float32)
                body_bbox = self._assign_body_bbox(head_bbox, person_bboxes, img_h, img_w)
                characters_bbox[new_name] = {
                    "group_head_bbox": head_bbox.tolist(),
                    "group_body_bbox": body_bbox.tolist(),
                }
                continue

            old_bbox_info = scene_bboxes.get(old_name, {}) or {}
            fallback_body = old_bbox_info.get("group_body_bbox_after_edit") or old_bbox_info.get("group_body_bbox")
            characters_bbox[new_name] = {
                "group_head_bbox": None,
                "group_body_bbox": fallback_body,
            }

        self.save_labeled_group_image(group_img_path, characters_bbox, verify_img_path)

        old_roles = scene_data.get("character_roles", {}) or {}
        new_roles = {}
        for old_name, role in old_roles.items():
            if old_name in old2new:
                new_roles[old2new[old_name]] = role

        individual_infos = {}
        individual_images = {}
        for old_name in old_chars:
            if old_name not in old2new:
                continue
            new_name = old2new[old_name]
            info = baseinfo_edit[old_name]
            individual_infos[new_name] = {
                "gender": info.get("gender", ""),
                "age": info.get("age", ""),
                "occupation": info.get("occupation", ""),
            }
            individual_images[new_name] = to_base_scenarios_path(
                self._resolve_individual_path(scenario_dir, new_name)
            )

        name_map = build_name_mapping(baseinfo_edit)
        final_obj = {
            "episode": scene_data.get("episode"),
            "scene": scene_data.get("scene"),
            "scenario": scene_data.get("scenario"),
            "character_original": old_chars,
            "character": new_names,
            "dialog_type": scene_data.get("dialogue_type"),
            "character_roles": new_roles,
            "individual_informations": individual_infos,
            "background": replace_character_names(scene_data.get("background", ""), name_map),
            "description": replace_character_names(scene_data.get("description", ""), name_map),
            "dialog": scene_data.get("scenario_dialog", []),
            "group_image": to_base_scenarios_path(group_img_path),
            "group_image_labeled": to_base_scenarios_path(verify_img_path),
            "individual_images": individual_images,
            "characters_bbox": characters_bbox,
        }

        out_path = scenario_dir / save_as
        self._save_json(out_path, final_obj)
        return out_path


def run_batch(index_json: Path, labeler: GroupLabeler, save_as: str = "base.json"):
    index_json = Path(index_json)
    with open(index_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError("index_json must be a JSON list of records")

    result_path = index_json.with_name(f"{index_json.stem}_group_label_results.json")
    results = []
    ok = 0
    failed = 0

    for idx, rec in enumerate(records):
        source_json = rec.get("source_json")
        if not source_json:
            results.append({
                "idx": idx,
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
        scene_json_path = scenario_dir / "scene_updated.json"
        try:
            out_path = labeler.build_base_json(scene_json_path, save_as=save_as)
            results.append({
                "idx": idx,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "ok",
                "base_json": str(out_path),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            ok += 1
        except Exception as e:
            results.append({
                "idx": idx,
                "source_json": str(source_json),
                "scenario_dir": str(scenario_dir),
                "status": "failed",
                "error": str(e),
            })
            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            failed += 1

    print("\n===== GROUP LABEL DONE =====")
    print(f"OK: {ok}")
    print(f"FAILED: {failed}")
    print(f"RESULTS: {result_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_json", type=str, default=None, help="Path to scene_updated.json")
    ap.add_argument("--scenario_dir", type=str, default=None, help="Scenario dir containing scene_updated.json")
    ap.add_argument("--index_json", type=str, default=None, help="Batch json file with source_json")
    ap.add_argument("--save_as", type=str, default="base.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no_yolo", action="store_true")
    args = ap.parse_args()

    labeler = GroupLabeler(
        ctx_id=-1 if args.cpu else 0,
        prefer_gpu=not args.cpu,
        use_yolo=not args.no_yolo,
    )

    if args.scene_json:
        out_path = labeler.build_base_json(Path(args.scene_json), save_as=args.save_as)
        print(out_path)
        return

    if args.scenario_dir:
        out_path = labeler.build_base_json(Path(args.scenario_dir) / "scene_updated.json", save_as=args.save_as)
        print(out_path)
        return

    if args.index_json:
        run_batch(Path(args.index_json), labeler, save_as=args.save_as)
        return

    raise ValueError("You must provide --scene_json, --scenario_dir, or --index_json")


if __name__ == "__main__":
    main()
