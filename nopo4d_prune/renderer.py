"""Wrapper around official Decoder4DGS with fixed settings."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor

NOPO4D_ROOT = Path("/mnt/e/VP/upstream/NoPo4D")
if str(NOPO4D_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.decoder.config import Decoder4DGSCfg
from src.model.decoder.decoder_4dgs import Decoder4DGS
from src.model.decoder.types import DecoderOutput
from src.model.types import Gaussians


def build_decoder(
    background_color: list[float] | tuple[float, float, float] = (1.0, 1.0, 1.0),
    chunk_size: int = 10,
    device: torch.device | str = "cuda",
) -> Decoder4DGS:
    cfg = Decoder4DGSCfg(
        name="4dgs",
        background_color=list(background_color),
        chunk_size=chunk_size,
    )
    return Decoder4DGS(cfg).to(device).eval()


@torch.no_grad()
def render_gaussians(
    decoder: Decoder4DGS,
    gaussians: Gaussians,
    extrinsics_c2w: Tensor,
    intrinsics: Tensor,
    image_shape: tuple[int, int],
    timestamps: Tensor | None,
) -> DecoderOutput:
    return decoder(
        gaussians=gaussians,
        extrinsics=extrinsics_c2w,
        intrinsics=intrinsics,
        image_shape=image_shape,
        ts=timestamps,
    )
