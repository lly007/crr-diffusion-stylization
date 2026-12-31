"""Constrained residual redistribution for [source, negative, positive] predictions."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def cfg_prediction(noise, guidance_scale):
    _, uncond, cond = noise.chunk(3)
    return uncond + guidance_scale * (cond - uncond)


def native_edge_weight(image_path, lat_h, lat_w, device, dtype, gamma=3.5):
    im = (
        Image.open(image_path)
        .convert("RGB")
        .resize((lat_w * 8, lat_h * 8), Image.BICUBIC)
    )
    gray = (np.asarray(im, dtype=np.float32) / 255.0).mean(axis=2)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy + 1e-8), (5, 5), 1.0)
    t_mag = F.interpolate(
        torch.from_numpy(mag)[None, None].to(device=device, dtype=torch.float32),
        size=(lat_h, lat_w),
        mode="bilinear",
        align_corners=False,
    )
    p99 = torch.quantile(t_mag.flatten(), 0.99).clamp(min=1e-6)
    e_norm = (t_mag / p99).clamp(0.0, 1.0)
    return torch.exp(-gamma * e_norm).to(dtype=dtype)


_gauss_cache = {}


def smooth_gaussian_lowpass(x, sigma=0.22):
    dtype = x.dtype
    _, _, H, W = x.shape
    key = (H, W, sigma, str(x.device))
    if key not in _gauss_cache:
        fy = torch.fft.fftfreq(H, device=x.device).view(H, 1)
        fx = torch.fft.fftfreq(W, device=x.device).view(1, W)
        _gauss_cache[key] = torch.exp(
            -((2.0 * fy) ** 2 + (2.0 * fx) ** 2) / (2.0 * sigma * sigma)
        )[None, None]
    return torch.fft.ifft2(torch.fft.fft2(x.float()) * _gauss_cache[key]).real.to(dtype)


def em_rescale(mod_t, ref_t, cap=1.5):
    r_ref = ref_t.float().square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
    r_mod = mod_t.float().square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
    s_raw = r_ref / (r_mod + 1e-8)
    hit = bool((s_raw >= cap - 1e-6).any().item())
    s = s_raw.clamp(max=cap)
    return (s.to(mod_t.dtype) * mod_t), float(s.mean().item()), hit


def energy_shares(delta_cfg, edge_mask):
    # delta_cfg: [1, 4, H, W], edge_mask: [1, 1, H, W] bool (W_s < 0.5)
    sq = delta_cfg.float().square()
    tot = float(sq.sum().item()) + 1e-12
    edge_e = float((sq * edge_mask.float()).sum().item())
    edge_share = edge_e / tot
    return edge_share, 1.0 - edge_share


def predict(base, style, ws, arm, ti, image=None, gs=7.5, *, step=None):
    """Return guided noise and step diagnostics for one image at DDIM timestep ti."""
    if base.shape != style.shape or base.shape[0] != 3:
        raise ValueError("Expected two matching triplets of noise predictions")
    if ws.shape != (1, 1, *base.shape[-2:]):
        raise ValueError("The edge weights must match the latent grid")
    edge_mask = ws < 0.5
    base_cfg = cfg_prediction(base, gs)

    # Raw pre-clamp audit on generation rows [1:]
    raw_unclamped = (style - base)[1:].float()
    clamp_frac = float((raw_unclamped.abs() > 2.0).float().mean().item())
    preclamp_max = float(raw_unclamped.abs().max().item())

    mode = arm["mode"]
    gain = float(arm.get("gain", 1.0))
    if arm.get("ramp"):
        if step is None or not 0 <= step < 100:
            raise ValueError("The ramp requires a zero-based execution step in [0, 99]")
        gain = 0.6 + 0.4 * step / 99
    cap = float(arm.get("cap", 1.5))

    d_clamped = (style - base).clamp(-2.0, 2.0)[1:]
    raw_cfg = d_clamped[0:1] + gs * (d_clamped[1:2] - d_clamped[0:1])

    s_val, cap_hit = 1.0, False

    if mode == "orig_direct":
        noise = cfg_prediction(style, gs)
        app_cfg = noise - base_cfg
    elif mode == "scalar":
        app_cfg = (gain * raw_cfg).to(base_cfg.dtype)
        noise = base_cfg + app_cfg
    elif mode == "legacy_core":
        mixed = legacy(base, style, image, ti, gain)
        noise = cfg_prediction(mixed, gs)
        app_cfg = noise - base_cfg
    elif mode == "box_global":
        mod = style_lowfreq_preserve(d_clamped, keep_ratio=0.3)
        mixed = base.clone()
        mixed[1:] = base[1:] + (gain * mod).to(base.dtype)
        noise = cfg_prediction(mixed, gs)
        app_cfg = noise - base_cfg
    elif mode == "gauss_global":
        mod = smooth_gaussian_lowpass(d_clamped, sigma=0.22)
        mixed = base.clone()
        mixed[1:] = base[1:] + (gain * mod).to(base.dtype)
        noise = cfg_prediction(mixed, gs)
        app_cfg = noise - base_cfg
    elif mode == "spatial_only":
        mod = ws * d_clamped
        mixed = base.clone()
        mixed[1:] = base[1:] + (gain * mod).to(base.dtype)
        noise = cfg_prediction(mixed, gs)
        app_cfg = noise - base_cfg
    elif mode == "scsf_noem":
        low = smooth_gaussian_lowpass(d_clamped, sigma=0.22)
        mod = ws * d_clamped + float(arm.get("lam", 1.0)) * (1.0 - ws) * low
        mixed = base.clone()
        mixed[1:] = base[1:] + (gain * mod).to(base.dtype)
        noise = cfg_prediction(mixed, gs)
        app_cfg = noise - base_cfg
    elif mode == "precfg_crr":
        lam = float(arm["lam"])
        if lam == 0.0:
            mod = ws * d_clamped
        else:
            low = smooth_gaussian_lowpass(d_clamped, sigma=0.22)
            mod = ws * d_clamped + lam * (1.0 - ws) * low
        mod_em, s_val, cap_hit = em_rescale(mod, d_clamped, cap=cap)
        mixed = base.clone()
        mixed[1:] = base[1:] + (gain * mod_em).to(base.dtype)
        noise = cfg_prediction(mixed, gs)
        app_cfg = noise - base_cfg
    elif mode == "crr":
        lam = float(arm["lam"])
        if lam == 0.0:
            mod = ws * raw_cfg
        else:
            low = smooth_gaussian_lowpass(raw_cfg, sigma=0.22)
            mod = ws * raw_cfg + lam * (1.0 - ws) * low
        if arm.get("no_rescale"):
            mod_em = mod
        else:
            mod_em, s_val, cap_hit = em_rescale(mod, raw_cfg, cap=cap)
        app_cfg = (gain * mod_em).to(base_cfg.dtype)
        noise = base_cfg + app_cfg
    else:
        raise ValueError(mode)

    raw_rms = float(raw_cfg.float().square().mean().sqrt().item())
    app_rms = float(app_cfg.float().square().mean().sqrt().item())
    target_rms = gain * raw_rms
    rel_err = abs(app_rms - target_rms) / (target_rms + 1e-12)
    eb, _ = energy_shares(raw_cfg, edge_mask)
    ea, _ = energy_shares(app_cfg, edge_mask)

    return noise, {
        "gain": gain,
        "s_t": s_val,
        "cap_hit": cap_hit,
        "step_rms_rel_err": rel_err,
        "raw_cfg_rms": raw_rms,
        "app_cfg_rms": app_rms,
        "clamp_frac": clamp_frac,
        "preclamp_max_abs": preclamp_max,
        "edge_share_before": eb,
        "edge_share_after": ea,
    }


def legacy(base, style, image, ti, gain):
    """Development control with spatial, channel and time modulation."""
    delta = (style - base).clamp(-2, 2)
    edges = F.interpolate(
        image_edge_map(image).to(delta.dtype),
        size=delta.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    edges = (edges - edges.min()) / (edges.max() - edges.min() + 1e-6)
    delta = delta * (1 - 0.8 * (1 - torch.exp(-edges * 5.0)))
    delta = delta * channel_adaptive_mask(delta).to(delta.dtype)[None, :, None, None]
    alpha = 0.8 if ti > 500 else (0.6 if ti > 200 else 0.3)
    return base + gain * alpha * delta


def style_lowfreq_preserve(x, keep_ratio=0.3):
    dtype = x.dtype
    device = x.device

    x = x.float()
    _B, _C, H, W = x.shape

    fft = torch.fft.fft2(x)
    fft = torch.fft.fftshift(fft)

    cy, cx = H // 2, W // 2
    ry, rx = int(H * keep_ratio / 2), int(W * keep_ratio / 2)

    mask = torch.zeros((H, W), device=device)
    mask[cy - ry : cy + ry, cx - rx : cx + rx] = 1.0

    fft = fft * mask[None, None]

    fft = torch.fft.ifftshift(fft)
    x = torch.fft.ifft2(fft).real

    return x.to(dtype)


def image_edge_map(img):
    gray = img.mean(dim=1, keepdim=True)

    gx = gray[:, :, :, 1:] - gray[:, :, :, :-1]
    gy = gray[:, :, 1:, :] - gray[:, :, :-1, :]

    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))

    grad = torch.sqrt(gx**2 + gy**2 + 1e-6)

    grad = F.avg_pool2d(grad, kernel_size=5, stride=1, padding=2)

    return grad


def channel_adaptive_mask(style_delta, keep_ratio=0.8):
    energy = style_delta.abs().mean(dim=(0, 2, 3))
    C = energy.shape[0]
    keep_C = int(C * keep_ratio)

    idx = torch.topk(energy, keep_C, largest=True).indices

    mask = torch.zeros(C, device=style_delta.device)
    mask[idx] = 1.0
    return mask
