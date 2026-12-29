"""Unified CLI for encode / prune / render / benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nopo4d_prune.io import gaussian_bytes, load_cache, move_gaussians
from nopo4d_prune.pruner import prune_gaussians
from nopo4d_prune.renderer import build_decoder, render_gaussians
from nopo4d_prune.scoring import select_keep_indices


def cmd_prune(args: argparse.Namespace) -> None:
    data = load_cache(args.cache, device="cuda")
    g = data["gaussians"]
    ext = data["extrinsic_c2w"]
    ts = data["input_timestamps"]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    idx, stats = select_keep_indices(
        g, method=args.method, prune_ratio=args.prune_ratio, seed=args.seed,
        extrinsics_c2w=ext, timestamps=ts, lam=args.lam,
        p_low=args.p_low, p_high=args.p_high, chunk_size=args.score_chunk_size,
    )
    pruned = prune_gaussians(g, idx)
    torch.cuda.synchronize()
    prune_ms = (time.perf_counter() - t0) * 1000.0
    stats["prune_ms"] = round(prune_ms, 2)
    stats["bytes_before"] = gaussian_bytes(g)
    stats["bytes_after"] = gaussian_bytes(pruned)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "meta": {**data["meta"], "prune_stats": stats, "method": args.method, "prune_ratio": args.prune_ratio, "lam": args.lam, "seed": args.seed},
            "gaussians": {k: (getattr(pruned, k).cpu() if getattr(pruned, k) is not None else None) for k in (
                "means", "harmonics", "opacities", "scales", "rotations",
                "t", "cov_t", "ms3_fwd", "ms3_bwd", "omega_fwd", "omega_bwd", "opacity_sh",
            )},
            "extrinsic_c2w": data["extrinsic_c2w"].cpu(),
            "intrinsic": data["intrinsic"].cpu(),
            "input_timestamps": data["input_timestamps"].cpu(),
        }, out_path)
    print(json.dumps(stats, indent=2))


def cmd_render(args: argparse.Namespace) -> None:
    data = load_cache(args.cache, device="cuda")
    meta = data["meta"]
    H, W = meta["image_shape"]
    num_cameras = meta["num_cameras"]
    num_frames = meta["num_frames"]
    render_frames = args.render_timestamps or num_frames

    ext = data["extrinsic_c2w"][:, ::num_frames].repeat_interleave(render_frames, dim=1)
    intr = data["intrinsic"][:, ::num_frames].repeat_interleave(render_frames, dim=1)
    rts = torch.linspace(0, 1, render_frames, device="cuda").repeat(num_cameras).unsqueeze(0)

    dec = build_decoder(meta.get("background_color", [1.0, 1.0, 1.0]), chunk_size=args.chunk_size, device="cuda")
    out = render_gaussians(dec, data["gaussians"], ext, intr, (H, W), rts)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    to_pil = transforms.ToPILImage()
    for i, frame in enumerate(out.color[0]):
        to_pil(frame.clamp(0, 1).float().cpu()).save(out_dir / f"view_{i:04d}.png")
    print(f"Rendered {out.color.shape[1]} views to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="nopo4d_prune")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prune = sub.add_parser("prune", help="Prune a cached encoder output")
    p_prune.add_argument("--cache", required=True)
    p_prune.add_argument("--method", required=True)
    p_prune.add_argument("--prune_ratio", type=float, default=0.3)
    p_prune.add_argument("--lam", type=float, default=0.5)
    p_prune.add_argument("--p_low", type=float, default=0.05)
    p_prune.add_argument("--p_high", type=float, default=0.95)
    p_prune.add_argument("--seed", type=int, default=0)
    p_prune.add_argument("--score_chunk_size", type=int, default=2)
    p_prune.add_argument("--out", default=None)
    p_prune.set_defaults(func=cmd_prune)

    p_render = sub.add_parser("render", help="Render a cached (or pruned) encoder output")
    p_render.add_argument("--cache", required=True)
    p_render.add_argument("--chunk_size", type=int, default=10)
    p_render.add_argument("--render_timestamps", type=int, default=None)
    p_render.add_argument("--out_dir", required=True)
    p_render.set_defaults(func=cmd_render)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
