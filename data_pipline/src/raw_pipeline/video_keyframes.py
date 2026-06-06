"""Video segmentation, scenario-video alignment, and keyframe extraction utilities."""



# ===== Video scene segmentation =====

import os
import cv2
import json
import torch
import numpy as np
import ruptures as rpt
import time
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel


# ======================================================
# Step 1. Frame sampling with a progress bar
# ======================================================
def sample_frames(video_path, fps=1):
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(video_fps / fps))

    frames, timestamps = [], []
    print(f"\nSampling frames from video: {os.path.basename(video_path)}")
    print(f"   Original FPS: {video_fps:.2f}, total frames: {total_frames}, sampling every {frame_interval} frames")

    pbar = tqdm(total=total_frames, desc="Sampling frames", ncols=80)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            timestamps.append(frame_idx / video_fps)
        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    print(f"Sampled {len(frames)} frames\n")
    return frames, timestamps


# ======================================================
# Step 2. Extract CLIP features with multi-GPU support and tqdm
# ======================================================
def extract_clip_features(frames, model_path, device="cuda", batch_size=64):
    print(f"Loading local CLIP model: {model_path}")
    model = CLIPModel.from_pretrained(model_path).to(device)
    processor = CLIPProcessor.from_pretrained(model_path)
    model.eval()

    gpu_count = torch.cuda.device_count()
    if gpu_count > 1:
        print(f"Detected {gpu_count} GPUs; enabling DataParallel inference")
        model = torch.nn.DataParallel(model)

    all_features = []
    total_batches = int(np.ceil(len(frames) / batch_size))
    pbar = tqdm(range(total_batches), desc="Extracting features", ncols=80)

    start_time = time.time()
    with torch.no_grad():
        for i in pbar:
            batch = frames[i * batch_size:(i + 1) * batch_size]
            inputs = processor(images=batch, return_tensors="pt", padding=True).to(device)

            # Extract image features only.
            if isinstance(model, torch.nn.DataParallel):
                image_features = model.module.get_image_features(**inputs)
            else:
                image_features = model.get_image_features(**inputs)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            all_features.append(image_features.cpu().numpy())

            pbar.set_postfix({
                "Batch": f"{i+1}/{total_batches}",
                "Frames": len(batch)
            })

    total_time = time.time() - start_time
    features = np.concatenate(all_features, axis=0)
    print(f"Feature extraction complete, shape={features.shape}, elapsed {total_time:.2f}s\n")
    return features


# ======================================================
# Step 3. Detect scene changes with timing
# ======================================================
def detect_scene_changes(features, timestamps, penalty=5):
    print("Detecting scene change points ...")
    start_time = time.time()
    model = rpt.Pelt(model="rbf").fit(features)
    breakpoints = model.predict(pen=penalty)
    elapsed = time.time() - start_time

    print(f"Detected {len(breakpoints)} potential scene boundaries, elapsed {elapsed:.2f}s\n")
    scene_segments = []
    start = 0
    for bp in breakpoints:
        if bp >= len(timestamps):
            bp = len(timestamps) - 1
        end = bp
        scene_segments.append({
            "start": float(timestamps[start]),
            "end": float(timestamps[end])
        })
        start = bp
    return scene_segments


# ======================================================
# Step 4. Main flow
# ======================================================
def clip_scene_segment(video_path,
                       output_json,
                       model_path,
                       fps=1,
                       batch_size=64,
                       device="cuda",
                       penalty=5):
    total_start = time.time()
    frames, timestamps = sample_frames(video_path, fps=fps)
    features = extract_clip_features(frames, model_path=model_path, device=device, batch_size=batch_size)
    segments = detect_scene_changes(features, timestamps, penalty=penalty)

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)

    total_time = time.time() - total_start
    print(f"Scene detection complete: {len(segments)} segments")
    print(f"Results saved to: {output_json}")
    print(f"Total elapsed time: {total_time/60:.2f} minutes\n")

# ======================================================
# Batch processing function
# ======================================================
def batch_clip_scene_segment(
    input_dir,
    output_dir,
    model_path,
    fps=1,
    batch_size=64,
    penalty=3,
    device=None
):
    """
    Batch segment videos in a directory:
    input_dir/101.mkv -> output_dir/101.json
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(output_dir, exist_ok=True)

    # Only process .mkv files; add .mp4 here if needed later.
    video_files = sorted([
        f for f in os.listdir(input_dir)
        if f.lower().endswith(".mkv")
    ])

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Model path: {model_path}")
    print(f"Videos to process: {len(video_files)}\n")

    for fname in video_files:
        video_path = os.path.join(input_dir, fname)
        basename, _ = os.path.splitext(fname)
        output_json = os.path.join(output_dir, f"{basename}.json")

        # Skip files that already have results.
        if os.path.exists(output_json):
            print(f"Already exists, skipping: {output_json}")
            continue

        print(f"\n==============================")
        print(f"Processing video: {video_path}")
        print(f"Output JSON: {output_json}")
        print(f"==============================\n")

        clip_scene_segment(
            video_path=video_path,
            output_json=output_json,
            model_path=model_path,
            fps=fps,
            batch_size=batch_size,
            device=device,
            penalty=penalty,
        )


# ===== Scenario-video segment alignment =====

import json
import os

def match_and_merge_segments(
    match_json_path,
    scene_segments_path,
    output_path,
    overlap_threshold=0.5,
    min_cover_ratio=0.5    
):
    """
    Match each scenario to one or more video scene segments.
    Candidate segments are defined by the overlap ratio relative to each video segment.

    Args:
        match_json_path (str): Path to LLM match results.
        scene_segments_path (str): Path to CLIP segmentation results.
        output_path (str): Output path.
        overlap_threshold (float): Minimum per-segment overlap ratio; defaults to 0.5.
        min_cover_ratio (float): Minimum total scenario coverage by candidate segments; defaults to 0.5.
    """

    with open(match_json_path, "r", encoding="utf-8") as f:
        match_data = json.load(f)
    with open(scene_segments_path, "r", encoding="utf-8") as f:
        scene_segments = json.load(f)

    for item in match_data:
        llm_check = item.get("llm_check", {})
        content = llm_check.get("content", {})
        if not content.get("is_matched"):
            continue

        s_start = content.get("start_time")
        s_end = content.get("end_time")
        if s_start is None or s_end is None:
            continue

        scenario_len = s_end - s_start
        overlaps = []

        # 1) Find all segments whose overlap ratio is high enough.
        for seg in scene_segments:
            seg_start, seg_end = seg["start"], seg["end"]
            seg_len = seg_end - seg_start
            overlap = max(0, min(s_end, seg_end) - max(s_start, seg_start))
            if overlap <= 0:
                continue
            overlap_ratio = overlap / seg_len
            if overlap_ratio >= overlap_threshold:
                overlaps.append(seg)
            elif overlap/(s_end - s_start) > 0.6:
                overlaps.append(seg)

        # 2) Skip if no segment qualifies.
        if not overlaps:
            item["video_segment"] = None
            continue

        # 3) Merge segments when cumulative coverage is sufficient.
        covered = sum(max(0, min(s_end, seg["end"]) - max(s_start, seg["start"])) for seg in overlaps)
        cover_ratio = covered / scenario_len
        if cover_ratio >= min_cover_ratio:
            merged_start = min(seg["start"] for seg in overlaps)
            merged_end = max(seg["end"] for seg in overlaps)
            item["video_segment"] = {"start": merged_start, "end": merged_end}
            item["matched_segments"] = overlaps
        else:
            best_seg = max(overlaps, key=lambda seg: max(0, min(s_end, seg["end"]) - max(s_start, seg["start"])))
            item["video_segment"] = {"start": best_seg["start"], "end": best_seg["end"]}
            item["matched_segments"] = [best_seg]

    # Save results.
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(match_data, f, ensure_ascii=False, indent=2)

    print(f"Matching complete; processed {len(match_data)} scenarios")
    print(f"Output file: {output_path}")

def batch_match_segments(
        match_json_dir,
        scene_segments_dir,
        output_dir,
        overlap_threshold=0.5,
        min_cover_ratio=0.6
):
    episodes = ['101','102','103','104','105','106','107','110','111','112','113','114','115','116','119','120','121','123','124']
    for episode in episodes:
        match_json_path = os.path.join(match_json_dir, f"{episode}_match_llm_checked.json")
        scene_segments_path = os.path.join(scene_segments_dir, f"{episode}.json")
        output_path = os.path.join(output_dir, f"{episode}_match_with_merge.json")
        match_and_merge_segments(match_json_path, scene_segments_path, output_path, overlap_threshold, min_cover_ratio)


# ===== Keyframe extraction =====

import os
import json
import torch
import cv2
import numpy as np
from tqdm import tqdm
from moviepy.editor import VideoFileClip
from src.raw_pipeline.TransNetV2.inference_pytorch.transnetv2_pytorch import TransNetV2

def extract_scenario_keyframes(
    match_json: str,
    full_video_path: str,
    output_clip_dir: str,
    output_keyframe_dir: str,
    weights_path: str,
    threshold: float = 0.5,
    gpu_id: int = 0,
    expand_seconds: int = 5,
):
    """
    Cut scenario video clips from the full movie according to match JSON,
    then extract keyframes with TransNetV2.
    Prefer the field "video_segment": {"start": ..., "end": ...}.
    """

    os.makedirs(output_clip_dir, exist_ok=True)
    os.makedirs(output_keyframe_dir, exist_ok=True)

    # ------------------------------------------------------------
    # Initialize device and model.
    # ------------------------------------------------------------
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    model = TransNetV2().to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print("TransNetV2 model loaded.")

    # ------------------------------------------------------------
    # Define keyframe extraction helper.
    # ------------------------------------------------------------
    def extract_keyframes(model, device, video_path, output_dir, threshold=0.3):
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if len(frames) == 0:
            print(f"[WARN] No frames were read from video {os.path.basename(video_path)}.")
            return

        processed_frames = [cv2.resize(f, (48, 27)) for f in frames]
        input_video = np.stack(processed_frames, axis=0)
        input_video = torch.tensor(input_video, dtype=torch.uint8).unsqueeze(0).to(device)

        with torch.no_grad():
            single_frame_pred, _ = model(input_video)
            single_frame_pred = torch.sigmoid(single_frame_pred).cpu().numpy()

        key_indices = np.where(single_frame_pred[0] > threshold)[0]
        os.makedirs(output_dir, exist_ok=True)

        for idx in key_indices:
            frame = frames[idx]
            save_path = os.path.join(output_dir, f"frame_{idx:05d}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        print(f"{os.path.basename(video_path)}: extracted {len(key_indices)} keyframes.")

    # ------------------------------------------------------------
    # Read match results.
    # ------------------------------------------------------------
    with open(match_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"📘 Loaded {len(data)} scenarios from match JSON.")

    video_clip = VideoFileClip(full_video_path)
    total_duration = video_clip.duration

    # ------------------------------------------------------------
    # Process scenarios one by one.
    # ------------------------------------------------------------
    for scenario in tqdm(data, desc="🎬 Processing scenarios"):
        scene_id = scenario.get("scene")
        scenario_id = scenario.get("scenario")

        # Prefer video_segment when available.
        video_seg = scenario.get("video_segment")
        if video_seg and isinstance(video_seg, dict):
            start = video_seg.get("start")
            end = video_seg.get("end")
        else:
            # Fall back to LLM-checked times.
            llm_check = scenario.get("llm_check", {})
            llm_content = llm_check.get("content", {})
            if not llm_content or not llm_content.get("is_matched"):
                continue
            start = llm_content.get("start_time")
            end = llm_content.get("end_time")

        if start is None or end is None:
            continue

        # Expand boundaries and clamp to the valid range.
        start = max(0, start - expand_seconds)
        end = min(total_duration, end + expand_seconds)

        clip_filename = f"scene{scene_id:02d}_scenario{scenario_id:02d}.mp4"
        clip_path = os.path.join(output_clip_dir, clip_filename)
        keyframe_dir = os.path.join(output_keyframe_dir, f"scene{scene_id:02d}_scenario{scenario_id:02d}")

        # Step 1: cut the video clip.
        if not os.path.exists(clip_path):
            subclip = video_clip.subclip(start, end)
            subclip.write_videofile(
                clip_path,
                codec="libx264",
                audio=False,
                verbose=False,
                logger=None
            )
            print(f"Saved clip: {clip_path} ({start:.2f} - {end:.2f}s)")
        else:
            print(f"Existing clip: {clip_path}")

        # Step 2: extract keyframes.
        extract_keyframes(model, device, clip_path, keyframe_dir, threshold=threshold)

    print("All scenario clips and keyframes have been extracted.")

def batch_extract_scenario_keyframes(
        match_dir,
        full_video_dir,
        output_clip_root,
        output_keyframe_root,
        weights_path,
        gpu_id,
        expand_seconds=0,
        threshold=0.3,
):
    episodes = [
        '101','102','103','104','105','106'
    ]

    for episode in episodes:
        match_json_path = os.path.join(match_dir, f"{episode}_match_with_merge.json")
        full_video_path = os.path.join(full_video_dir, f"{episode}.mkv")

        # Use local variables so function parameters are not overwritten.
        episode_clip_dir = os.path.join(output_clip_root, f"episode_{episode}")
        episode_keyframe_dir = os.path.join(output_keyframe_root, f"episode_{episode}")

        extract_scenario_keyframes(
            match_json=match_json_path,
            full_video_path=full_video_path,
            output_clip_dir=episode_clip_dir,
            output_keyframe_dir=episode_keyframe_dir,
            weights_path=weights_path,
            threshold=threshold,
            gpu_id=gpu_id,
            expand_seconds=expand_seconds
        )

# ==================================================
# Example call
# ==================================================


# ===== Keyframe filtering =====

# -*- coding: utf-8 -*-
import os
import shutil
import numpy as np
import torch
import cv2
from PIL import Image
from pathlib import Path
from transformers import CLIPProcessor, CLIPModel
import torch.nn.functional as F
from src.config.paths import MODELS_ROOT

# ================================
# 0. Local CLIP model path
# ================================
LOCAL_CLIP_PATH = os.getenv(
    "CLIP_MODEL_PATH",
    str(MODELS_ROOT / "clip-vit-large-patch14"),
)

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained(LOCAL_CLIP_PATH).to(device)
clip_processor = CLIPProcessor.from_pretrained(LOCAL_CLIP_PATH)

print(f"✔️ Loaded local CLIP: {LOCAL_CLIP_PATH}")


# ================================
# 1. Blur detection
# ================================
def is_blurry(img, threshold=80):
    img_gray = np.array(img.convert("L"))
    variance = cv2.Laplacian(img_gray, cv2.CV_64F).var()
    return variance < threshold


# ================================
# 2. CLIP embedding
# ================================
def compute_clip_embedding(images):
    inputs = clip_processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = clip_model.get_image_features(**inputs)
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.cpu().numpy()


# ================================
# 3. Single-scenario filtering logic
# ================================
def filter_keyframes(image_paths, blur_thresh=80, sim_thresh=0.9):
    imgs, kept_paths = [], []

    # Filter blurry frames first.
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        imgs.append(img)
        kept_paths.append(p)
        '''
        if not is_blurry(img, threshold=blur_thresh):
            imgs.append(img)
            kept_paths.append(p)'''

    if not imgs:
        return []
    # Then deduplicate by CLIP embedding.
    emb = compute_clip_embedding(imgs)

    keep_idx = [0]
    for i in range(1, len(emb)):
        sim = np.max(np.dot(emb[i], emb[keep_idx].T))
        if sim < sim_thresh:
            keep_idx.append(i)

    return [kept_paths[i] for i in keep_idx]


# ================================
# 4. Process the full keyframe directory
# ================================
def process_all_scenarios(src_root, dst_root,
                          blur_thresh=80, sim_thresh=0.9):

    src_root = Path(src_root)
    dst_root = Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    all_folders = sorted([
        p for p in src_root.iterdir()
        if p.is_dir() and ("scene" in p.name)
    ])

    print(f"\n📁 Found {len(all_folders)} scenario folders under {src_root}")

    for folder in all_folders:
        print(f"\n------------------------------------")
        print(f"🔍 Processing: {folder.name}")

        # Original images.
        image_paths = sorted([
            p for p in folder.glob("*")
            if p.suffix.lower() in [".jpg", ".png", ".jpeg"]
        ])

        print(f"   Original: {len(image_paths)} images")

        if len(image_paths) == 0:
            print("   Skipped: no images")
            continue

        # Filter keyframes.
        filtered = filter_keyframes(
            image_paths,
            blur_thresh=blur_thresh,
            sim_thresh=sim_thresh
        )

        print(f"   Kept: {len(filtered)} images")

        # Output path.
        out_dir = dst_root / folder.name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy retained images.
        for src_img in filtered:
            dst_img = out_dir / src_img.name
            shutil.copy(src_img, dst_img)

        print(f"   Saved to {out_dir}")

    print("\nAll scenario filtering complete.")


# ================================
# 5. Example run
# ================================
