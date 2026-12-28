"""Sync-free, RTX-5080-optimised RGB GPU batch augmentation for the number reader.

Applies perspective/shift jitter, downscale blur, Gaussian/motion blur, uneven lighting, colour cast, linear sleeve
glare streaks, lamp glare spots, haze, noise, and BF16 8×8 DCT JPEG quantisation with zero CPU-GPU synchronisation
and per-device cached coordinate grids (compatible with torch.compile on CUDA).
"""

import functools
import math

import torch
import torch.nn.functional as F

from data import H, REGION_SIZE, W, band_in_region

_QUAD_CPU = torch.tensor(band_in_region(), dtype=torch.float32)
_OUT_CPU = torch.tensor([[0, 0], [W, 0], [W, H], [0, H]], dtype=torch.float32)
_JPEG_CPU = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_DCT_CPU = torch.tensor([[math.sqrt((1 if k == 0 else 2) / 8) * math.cos((2 * n + 1) * k * math.pi / 16)
                          for n in range(8)] for k in range(8)], dtype=torch.float32)


@functools.lru_cache(maxsize=4)
def _const(dev_key: str) -> dict[str, torch.Tensor]:
    """Per-device cached static grids and tables so every step does zero host-to-device copies."""
    dev = torch.device(dev_key)
    quad = _QUAD_CPU.to(dev)
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    pts = torch.stack([xs, ys, torch.ones_like(xs)], -1).view(1, -1, 3)
    r = torch.arange(7, device=dev, dtype=torch.float32) - 3.0
    ky, kx = torch.meshgrid(r, r, indexing="ij")
    dct = _DCT_CPU.to(dev)
    return {
        "quad": quad,
        "quad_mean": quad.mean(0),
        "quad_rel": quad - quad.mean(0),
        "bw_bh": torch.tensor([float(quad[1, 0] - quad[0, 0]), float(quad[2, 1] - quad[1, 1])], device=dev),
        "out": _OUT_CPU.to(dev),
        "pts": pts,
        "kx": kx,
        "ky": ky,
        "xs": torch.linspace(0, 1, W, device=dev)[None, None, None],
        "ys": torch.linspace(0, 1, H, device=dev)[None, None, :, None],
        "gx": torch.arange(W, device=dev, dtype=torch.float32)[None, None, None],
        "gy": torch.arange(H, device=dev, dtype=torch.float32)[None, None, :, None],
        "jpeg": _JPEG_CPU.to(dev),
        "dct": dct,
        "dct_bf16": dct.to(torch.bfloat16) if dev.type == "cuda" else dct,
    }


def _u(n: int, lo: float, hi: float, dev: torch.device) -> torch.Tensor:
    return torch.rand(n, device=dev) * (hi - lo) + lo


def _homographies(src: torch.Tensor, dst_base: torch.Tensor) -> torch.Tensor:
    """For each sample's quad in the region (B, 4, 2), the 3×3 map from a band pixel back to a region pixel."""
    b = src.shape[0]
    dst = dst_base.expand(b, 4, 2)
    x, y, u, v = dst[..., 0], dst[..., 1], src[..., 0], src[..., 1]
    zeros, ones = torch.zeros_like(x), torch.ones_like(x)
    rows_u = torch.stack([x, y, ones, zeros, zeros, zeros, -u * x, -u * y], -1)
    rows_v = torch.stack([zeros, zeros, zeros, x, y, ones, -v * x, -v * y], -1)
    a = torch.cat([rows_u, rows_v], 1)
    h = torch.linalg.solve(a, torch.cat([u, v], 1))
    return torch.cat([h, torch.ones(b, 1, device=src.device)], 1).view(b, 3, 3)


def warp(regions: torch.Tensor, quads: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
    """Cuts each quad of its RGB region (B, 3, RH, RW) out as a (B, 3, H, W) band."""
    b = regions.shape[0]
    rh, rw = REGION_SIZE
    mapped = c["pts"] @ _homographies(quads, c["out"]).transpose(1, 2)
    xy = mapped[..., :2] / mapped[..., 2:]
    grid = torch.stack([xy[..., 0] / (rw - 1) * 2 - 1, xy[..., 1] / (rh - 1) * 2 - 1], -1).view(b, H, W, 2)
    return F.grid_sample(regions, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _blur_kernels(b: int, s: float, dev: torch.device, c: dict[str, torch.Tensor]) -> torch.Tensor:
    xx, yy = c["kx"], c["ky"]
    sigma = torch.where(torch.rand(b, device=dev) < 0.5 * s,
                        _u(b, 0.3, 0.3 + 1.15 * s, dev), torch.full((b,), 0.05, device=dev))
    gauss = torch.exp(-(xx ** 2 + yy ** 2)[None] / (2 * sigma[:, None, None] ** 2))
    angle = _u(b, 0, math.pi, dev)[:, None, None]
    length = _u(b, 1.5, 3.8, dev)[:, None, None]
    along = xx[None] * torch.cos(angle) + yy[None] * torch.sin(angle)
    across = -xx[None] * torch.sin(angle) + yy[None] * torch.cos(angle)
    streak = torch.exp(-across ** 2 / 0.5) * (along.abs() <= length).float()
    shaky = (torch.rand(b, device=dev) < 0.18 * s)[:, None, None]
    kern = torch.where(shaky, streak, gauss)
    return (kern / kern.sum((1, 2), keepdim=True))[:, None]


def _jpeg_syncfree(img: torch.Tensor, quality: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
    """8×8 DCT JPEG quantisation on the whole batch using BF16 TensorCores on CUDA (zero CPU-GPU sync)."""
    b, ch, _, _ = img.shape
    scale = torch.where(quality < 50, 5000.0 / quality, 200.0 - 2.0 * quality)
    table = torch.clamp(torch.floor((c["jpeg"][None] * scale[:, None, None] + 50.0) / 100.0), min=1.0)
    d = c["dct_bf16"]
    blocks = (img.view(b, ch, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5) - 128.0).to(d.dtype)
    coeffs = d @ blocks @ d.T
    t = table[:, None, None, None].to(d.dtype)
    quant = torch.round(coeffs / t) * t
    out = (d.T @ quant @ d + 128.0).to(img.dtype)
    return out.permute(0, 1, 2, 4, 3, 5).reshape(b, ch, H, W)


def _photometric(img: torch.Tensor, s: float, c: dict[str, torch.Tensor]) -> torch.Tensor:
    """Light, colour cast, bulb glare, linear sleeve reflection bar, haze, noise, and sync-free JPEG."""
    b, dev = img.shape[0], img.device
    col = lambda lo, hi: _u(b, lo, hi, dev)[:, None, None, None]
    tint = 1.0 + (torch.rand(b, 3, 1, 1, device=dev) * 2.0 - 1.0) * (0.14 * s)
    img = ((img - 128.0) * (1.0 + col(-0.5, 0.35) * s) * tint + 128.0
           + col(-38.0, 38.0) * s + col(-40.0, 40.0) * s * c["xs"] + col(-30.0, 30.0) * s * c["ys"])
    img = 255.0 * (img.clamp(1.0, 255.0) / 255.0) ** (1.0 + col(-0.3, 0.5) * s)

    glare = (torch.rand(b, device=dev) < 0.30 * s).float()[:, None, None, None]
    r = col(15.0, 75.0)
    img = img + glare * col(50.0, 165.0) * torch.exp(
        -((c["gy"] - col(0.0, H)) ** 2 + (c["gx"] - col(0.0, W)) ** 2) / (2.0 * r * r))

    bar = (torch.rand(b, device=dev) < 0.35 * s).float()[:, None, None, None]
    ang = col(0.0, math.pi)
    dist = (c["gx"] - col(0.0, W)) * torch.cos(ang) + (c["gy"] - col(0.0, H)) * torch.sin(ang)
    bw_bar = col(6.0, 28.0)
    img = img + bar * col(40.0, 150.0) * torch.exp(-(dist ** 2) / (2.0 * bw_bar * bw_bar))

    haze = (torch.rand(b, device=dev) < 0.35 * s).float()[:, None, None, None] * col(0.05, 0.32)
    img = img * (1.0 - haze) + 255.0 * haze
    img = (img + torch.randn_like(img) * col(0.0, 9.0 * s)).clamp(0.0, 255.0)

    jpeg_mask = (torch.rand(b, device=dev) < 0.6 * s)[:, None, None, None]
    jpeg_img = _jpeg_syncfree(img, _u(b, 25.0, 90.0, dev), c).clamp(0.0, 255.0)
    return torch.where(jpeg_mask, jpeg_img, img).round()


_compiled_photo = None


@torch.no_grad()
def augment(regions: torch.Tensor, strength: float = 1.0, compile_photo: bool = False) -> torch.Tensor:
    """Damaged RGB bands (B, 3, H, W, float 0–255) from regions (B, RH, RW, 3, uint8), zero CPU-GPU syncs."""
    global _compiled_photo
    s, b, dev = float(strength), regions.shape[0], regions.device
    c = _const(str(dev))
    bw, bh = c["bw_bh"][0], c["bw_bh"][1]
    centre = c["quad_mean"] + torch.stack([_u(b, -0.07, 0.07, dev) * bw * s,
                                           _u(b, -0.22, 0.25, dev) * bh * s], -1)
    scale = 1.0 + _u(b, -0.12, 0.12, dev) * s
    stretch = torch.stack([scale * (1.0 + _u(b, -0.06, 0.06, dev) * s), scale], -1)
    quads = centre[:, None] + c["quad_rel"][None] * stretch[:, None]
    quads = quads + torch.randn(b, 4, 2, device=dev) * (0.018 * s) * c["bw_bh"]
    img = warp(regions.permute(0, 3, 1, 2).float(), quads, c)

    # Sync-free resolution loss: split batch into 4 static slices (1 crisp, 3 downscale levels) — 3× less work.
    q = b // 4
    if q > 0 and s > 0.05:
        scales = (max(0.32, 1.0 - 0.68 * s), max(0.50, 1.0 - 0.42 * s), max(0.70, 1.0 - 0.20 * s))
        parts = [img[:q]]
        for i, f in enumerate(scales):
            sl = img[(i + 1) * q:(i + 2) * q if i < 2 else b]
            sh, sw = max(8, round(H * f)), max(16, round(W * f))
            down = F.interpolate(sl, size=(sh, sw), mode="bilinear", antialias=True, align_corners=False)
            parts.append(F.interpolate(down, size=(H, W), mode="bilinear", align_corners=False))
        img = torch.cat(parts, dim=0)

    # Per-sample 7×7 Gaussian or motion-streak blur across all 3 channels (BF16 on CUDA for speed).
    k = _blur_kernels(b, s, dev, c).repeat_interleave(3, dim=0)
    if dev.type == "cuda":
        flat = F.pad(img.to(torch.bfloat16).reshape(1, 3 * b, H, W), (3, 3, 3, 3), mode="replicate")
        img = F.conv2d(flat, k.to(torch.bfloat16), groups=3 * b).reshape(b, 3, H, W).float()
    else:
        flat = F.pad(img.reshape(1, 3 * b, H, W), (3, 3, 3, 3), mode="replicate")
        img = F.conv2d(flat, k, groups=3 * b).reshape(b, 3, H, W)

    if compile_photo and dev.type == "cuda":
        if _compiled_photo is None:
            _compiled_photo = torch.compile(_photometric)
        return _compiled_photo(img, s, c)
    return _photometric(img, s, c)
