import torch
from gsplat import rasterization

device = "cuda"
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("device:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
print("arch_list:", torch.cuda.get_arch_list())

N = 256
torch.manual_seed(0)
means = torch.randn(N, 3, device=device) * 0.2
means[:, 2] += 3.0
quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(N, 1)
scales = torch.full((N, 3), 0.05, device=device)
opacities = torch.full((N,), 0.8, device=device)
colors = torch.rand(N, 3, device=device)
viewmats = torch.eye(4, device=device).unsqueeze(0)
Ks = torch.tensor([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]], device=device).unsqueeze(0)

img, alpha, info = rasterization(means, quats, scales, opacities, colors, viewmats, Ks, 128, 128)
torch.cuda.synchronize()
print("gsplat rasterization OK:", tuple(img.shape), "alpha:", tuple(alpha.shape),
      "min:", round(img.min().item(), 4), "max:", round(img.max().item(), 4),
      "finite:", bool(torch.isfinite(img).all().item()))
