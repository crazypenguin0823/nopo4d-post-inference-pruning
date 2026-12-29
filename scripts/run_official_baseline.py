"""Stage 1: Reproducible official NoPo4D baseline on assets/examples.

Preserves upstream NoPo4D untouched. Records exact voxelizer status,
Gaussian counts, timing, peak GPU memory, finite checks, and saves
rendered images + summary JSON + cached CPU encoder output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi
from PIL import Image
from torchvision import transforms

NOPO4D_ROOT = Path("/mnt/e/VP/upstream/NoPo4D")
sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.nopo4d import NoPo4D
from src.model.encoder.heads.gaussian.voxelization import TORCH_SCATTER_AVAILABLE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_images(image_dir: Path, device: torch.device) -> tuple[torch.Tensor, list[str]]:
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images found in {image_dir}")
    imgs = [transforms.ToTensor()(Image.open(p).convert("RGB")) for p in paths]
    return torch.stack(imgs).unsqueeze(0).to(device), [p.name for p in paths]


def save_frames(frames: torch.Tensor, out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    to_pil = transforms.ToPILImage()
    for i, frame in enumerate(frames):
        to_pil(frame.clamp(0.0, 1.0).float().cpu()).save(out_dir / f"{prefix}_{i:04d}.png")


def gaussian_bytes(gaussians) -> int:
    total = 0
    for field in (
        "means", "harmonics", "opacities", "scales", "rotations",
        "t", "cov_t", "ms3_fwd", "ms3_bwd", "omega_fwd", "omega_bwd", "opacity_sh",
    ):
        t = getattr(gaussians, field, None)
        if t is not None:
            total += t.numel() * t.element_size()
    return total


def check_finite_gaussians(gaussians) -> dict[str, bool]:
    res = {}
    for field in (
        "means", "harmonics", "opacities", "scales", "rotations",
        "t", "cov_t", "ms3_fwd", "ms3_bwd", "omega_fwd", "omega_bwd", "opacity_sh",
    ):
        t = getattr(gaussians, field, None)
        if t is not None:
            res[field] = bool(torch.isfinite(t).all().item())
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default=str(NOPO4D_ROOT / "assets/examples"))
    parser.add_argument("--num_cameras", type=int, default=4)
    parser.add_argument("--output_dir", default="/mnt/e/VP/results/stage1_official_baseline")
    parser.add_argument("--cache_path", default="/mnt/e/VP/cache/official_example_encoded.pt")
    parser.add_argument("--render_timestamps", type=int, default=None)
    parser.add_argument("--chunk_size", type=int, default=None)
    parser.add_argument("--save_cache", action="store_true")
    parser.add_argument("--tag", default="official_no_scatter")
    args = parser.parse_args()

    device = torch.device("cuda")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record HF repo revision
    hf_repo = "bralani01/nopo4d"
    try:
        hf_info = HfApi().model_info(hf_repo)
        hf_revision = hf_info.sha
    except Exception as exc:
        hf_revision = f"unknown ({exc})"

    t0 = time.perf_counter()
    model = NoPo4D.from_pretrained(hf_repo).to(device).eval()
    load_time_s = time.perf_counter() - t0

    if args.chunk_size is not None:
        model.decoder.chunk_size = args.chunk_size

    voxelizer_cfg = bool(getattr(model.encoder.gaussian_head.cfg, "use_voxelization", False))
    voxelizer_active = model.encoder.gaussian_head.voxelizer is not None
    decoder_chunk_size = int(model.decoder.chunk_size)

    images, filenames = load_images(Path(args.image_dir), device)
    B, V, C, H, W = images.shape
    assert V % args.num_cameras == 0, f"V={V} not divisible by num_cameras={args.num_cameras}"
    num_frames = V // args.num_cameras
    timestamps = torch.linspace(0, 1, num_frames, device=device).repeat(args.num_cameras).unsqueeze(0)

    # Encode
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    te0 = time.perf_counter()
    with torch.no_grad():
        encoder_output = model.forward(images, timestamps=timestamps, num_cameras=args.num_cameras)
    torch.cuda.synchronize()
    encode_time_s = time.perf_counter() - te0
    encode_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    encode_peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)

    gaussians = encoder_output.gaussians
    assert gaussians is not None, "Encoder did not return Gaussians"
    n_gauss = int(gaussians.means.shape[1])
    finite_map = check_finite_gaussians(gaussians)
    n_below_001 = int((gaussians.opacities[0] < 0.01).sum().item())
    n_above_001 = n_gauss - n_below_001

    # Save CPU cache before rendering if requested
    if args.save_cache:
        cache_path = Path(args.cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        g_cpu = {}
        for field in (
            "means", "harmonics", "opacities", "scales", "rotations",
            "t", "cov_t", "ms3_fwd", "ms3_bwd", "omega_fwd", "omega_bwd", "opacity_sh",
        ):
            val = getattr(gaussians, field, None)
            g_cpu[field] = val.detach().cpu() if val is not None else None
        payload = {
            "meta": {
                "tag": args.tag,
                "hf_repo": hf_repo,
                "hf_revision": hf_revision,
                "image_dir": str(Path(args.image_dir).resolve()),
                "filenames": filenames,
                "num_cameras": args.num_cameras,
                "num_frames": num_frames,
                "image_shape": [H, W],
                "num_gaussians": n_gauss,
                "voxelizer_cfg": voxelizer_cfg,
                "torch_scatter_available": bool(TORCH_SCATTER_AVAILABLE),
                "voxelizer_active": voxelizer_active,
                "decoder_chunk_size": decoder_chunk_size,
                "background_color": model.decoder.background_color.detach().cpu().tolist(),
            },
            "gaussians": g_cpu,
            "extrinsic_c2w": encoder_output.camera_pose["extrinsic_c2w"].detach().cpu(),
            "intrinsic": encoder_output.camera_pose["intrinsic"].detach().cpu(),
            "input_timestamps": timestamps.detach().cpu(),
        }
        torch.save(payload, cache_path)
        print(f"Saved cache to {cache_path} ({cache_path.stat().st_size / (1024**2):.1f} MB)")

    # Build render cameras/timestamps (matching official src/inference.py)
    render_frames = args.render_timestamps or num_frames
    render_timestamps = torch.linspace(0, 1, render_frames, device=device).repeat(args.num_cameras).unsqueeze(0)
    extrinsics = encoder_output.camera_pose["extrinsic_c2w"][:, ::num_frames].repeat_interleave(render_frames, dim=1)
    intrinsics = encoder_output.camera_pose["intrinsic"][:, ::num_frames].repeat_interleave(render_frames, dim=1)

    # Render
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tr0 = time.perf_counter()
    with torch.no_grad():
        render_output = model.render(
            gaussians=gaussians,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            image_shape=(H, W),
            timestamps=render_timestamps,
        )
    torch.cuda.synchronize()
    render_time_s = time.perf_counter() - tr0
    render_peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    render_peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)

    rgb = render_output.color[0]
    rgb_finite = bool(torch.isfinite(rgb).all().item())
    save_frames(rgb, out_dir / "images", "view")

    # Compute reconstruction metrics vs input frames if render_frames == num_frames
    recon_psnr = None
    if render_frames == num_frames:
        mse = ((rgb.clamp(0, 1) - images[0].clamp(0, 1)) ** 2).mean(dim=(1, 2, 3))
        psnrs = (-10.0 * torch.log10(mse.clamp(min=1e-10))).cpu().tolist()
        recon_psnr = sum(psnrs) / len(psnrs)

    summary = {
        "tag": args.tag,
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "input_image_dir": str(Path(args.image_dir).resolve()),
        "input_filenames": filenames,
        "input_shape": [B, V, C, H, W],
        "num_cameras": args.num_cameras,
        "num_frames": num_frames,
        "render_frames": render_frames,
        "timestamps": timestamps[0].cpu().tolist(),
        "voxelizer_cfg": voxelizer_cfg,
        "torch_scatter_available": bool(TORCH_SCATTER_AVAILABLE),
        "voxelizer_active": voxelizer_active,
        "decoder_chunk_size": decoder_chunk_size,
        "num_gaussians_raw": n_gauss,
        "num_gaussians_opacity_ge_001": n_above_001,
        "opacity_ge_001_ratio": n_above_001 / n_gauss,
        "gaussian_bytes": gaussian_bytes(gaussians),
        "gaussian_mb": round(gaussian_bytes(gaussians) / (1024 ** 2), 2),
        "finite_gaussians": finite_map,
        "rgb_finite": rgb_finite,
        "rgb_min": float(rgb.min().item()),
        "rgb_max": float(rgb.max().item()),
        "rgb_mean": float(rgb.mean().item()),
        "model_load_s": round(load_time_s, 3),
        "encode_s": round(encode_time_s, 4),
        "encode_peak_alloc_mb": round(encode_peak_alloc_mb, 2),
        "encode_peak_reserved_mb": round(encode_peak_res_mb, 2),
        "render_s": round(render_time_s, 4),
        "render_fps": round((args.num_cameras * render_frames) / max(render_time_s, 1e-9), 2),
        "render_peak_alloc_mb": round(render_peak_alloc_mb, 2),
        "render_peak_reserved_mb": round(render_peak_res_mb, 2),
        "recon_psnr_input_replay": round(recon_psnr, 4) if recon_psnr is not None else None,
        "opacity_quantiles": {
            q: round(float(torch.quantile(gaussians.opacities[0].float(), float(q)).item()), 6)
            for q in ("0.0", "0.1", "0.25", "0.5", "0.75", "0.9", "1.0")
        },
        "cov_t_quantiles": {
            q: round(float(torch.quantile(gaussians.cov_t[0].float(), float(q)).item()), 6)
            for q in ("0.0", "0.1", "0.25", "0.5", "0.75", "0.9", "1.0")
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
