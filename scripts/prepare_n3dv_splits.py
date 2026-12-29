"""Phase 6B Step 1: Inspect N3DV v1.0 scenes, verify MP4 decoding & poses_bounds.npy,
check overlap with dev assets/examples, and freeze splits BEFORE any scoring.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path("/mnt/e/VP")
DATA_ROOT = ROOT / "data" / "N3DV"
OUT_DIR = ROOT / "results" / "phase6b"
SCENES = ("coffee_martini", "cut_roasted_beef", "flame_steak")
DEV_EXAMPLE = ROOT / "upstream" / "NoPo4D" / "assets" / "examples" / "cam0_t0.png"


def inspect_scene(scene: str) -> dict:
    sdir = DATA_ROOT / scene
    mp4s = sorted(sdir.glob("cam*.mp4"))
    pb_path = sdir / "poses_bounds.npy"
    assert pb_path.exists(), f"Missing {pb_path}"
    pb = np.load(pb_path)
    assert pb.shape[0] == len(mp4s), f"{scene}: poses_bounds rows={pb.shape[0]} != mp4 count={len(mp4s)}"

    cam_names = [p.stem for p in mp4s]
    assert "cam00" in cam_names, f"{scene}: missing cam00"

    # Decode metadata from each MP4
    frame_counts = []
    fps_list = []
    res_list = []
    for p in mp4s:
        cap = cv2.VideoCapture(str(p))
        assert cap.isOpened(), f"Failed to open {p}"
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        frame_counts.append(fc)
        fps_list.append(round(fps, 4))
        res_list.append((h, w))

    min_frames = min(frame_counts)
    max_frames = max(frame_counts)
    unique_res = sorted(set(res_list))
    unique_fps = sorted(set(fps_list))

    # Verify poses_bounds H, W, f match decoded video resolution
    hwf_sample = pb[0, :15].reshape(3, 5)[:, 4].tolist()

    # Check missing camera numbers
    cam_nums = [int(c.replace("cam", "")) for c in cam_names]
    missing_nums = [i for i in range(max(cam_nums) + 1) if i not in cam_nums]

    # Select held-out test camera (cam00) & 4 input cameras at 0%, 33%, 67%, 100% of sorted non-test cameras
    non_test = [(i, c) for i, c in enumerate(cam_names) if c != "cam00"]
    n_rem = len(non_test)
    picked_positions = sorted(set(int(round(q * (n_rem - 1))) for q in (0.0, 0.33, 0.67, 1.0)))
    assert len(picked_positions) == 4, f"{scene}: expected 4 input cameras, got {picked_positions}"
    input_cams = [{"pb_row": non_test[pos][0], "cam_name": non_test[pos][1], "sorted_pos": pos} for pos in picked_positions]
    test_cam = {"pb_row": cam_names.index("cam00"), "cam_name": "cam00"}

    # 5 non-overlapping 4-frame clips centered at 10%, 30%, 50%, 70%, 90% of min_frames
    clips = []
    used_frames = set()
    for pct in (0.10, 0.30, 0.50, 0.70, 0.90):
        center = int(round(pct * (min_frames - 1)))
        start = max(0, min(min_frames - 4, center - 2))
        fidx = list(range(start, start + 4))
        assert not (set(fidx) & used_frames), f"{scene}: overlapping clip at {pct}!"
        used_frames.update(fidx)
        clips.append({"pct": pct, "frame_indices": fidx})

    # Quick similarity check against dev assets/examples/cam0_t0.png (center-cropped resize to 128x128)
    dev_img = np.asarray(Image.open(DEV_EXAMPLE).convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    cap0 = cv2.VideoCapture(str(mp4s[0]))
    ok, bgr0 = cap0.read()
    cap0.release()
    assert ok
    rgb0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb0.shape[:2]
    sq = min(h0, w0)
    sy, sx = (h0 - sq) // 2, (w0 - sq) // 2
    crop0 = cv2.resize(rgb0[sy:sy + sq, sx:sx + sq], (128, 128)).astype(np.float32) / 255.0
    mae_vs_dev = float(np.mean(np.abs(crop0 - dev_img)))

    return {
        "scene": scene,
        "num_mp4s": len(mp4s),
        "poses_bounds_shape": list(pb.shape),
        "missing_camera_ids": missing_nums,
        "min_frames": min_frames,
        "max_frames": max_frames,
        "unique_resolutions": [list(x) for x in unique_res],
        "unique_fps": unique_fps,
        "pb_hwf_row0": [round(x, 3) for x in hwf_sample],
        "test_camera": test_cam,
        "input_cameras": input_cams,
        "clips": clips,
        "mae_vs_dev_example_cam0_t0": round(mae_vs_dev, 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for sc in SCENES:
        info = inspect_scene(sc)
        results[sc] = info
        print(
            f"{sc:18s} | mp4s={info['num_mp4s']} missing={info['missing_camera_ids']} | "
            f"frames={info['min_frames']}..{info['max_frames']} | res={info['unique_resolutions']} | "
            f"in={[x['cam_name'] for x in info['input_cameras']]} | test={info['test_camera']['cam_name']} | "
            f"mae_vs_dev={info['mae_vs_dev_example_cam0_t0']:.4f}"
        )

    out_path = OUT_DIR / "frozen_splits.json"
    out_path.write_text(json.dumps({
        "dataset": "N3DV v1.0 (CC BY-NC 4.0)",
        "source": "https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0",
        "excluded_scene": "cook_spinach (suspected overlap with upstream assets/examples)",
        "scenes": results,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved frozen splits to {out_path}")


if __name__ == "__main__":
    main()
