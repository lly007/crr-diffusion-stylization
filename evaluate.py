"""Evaluate generated files against the verified reference list."""

import argparse
import csv
import hashlib
import json
import pathlib

import clip
import cv2
import lpips
import numpy as np
import timm
import torch
import torch.nn.functional as F
import torchvision.models._api as tvapi
import torchvision.transforms as T
from PIL import Image
from scipy import linalg
from skimage.metrics import structural_similarity as ssim_fn

from prepare import load_image
from protocol import DATA, FOLLOWUP, SUITES
from regional_edges import regional_edges

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--assets", type=pathlib.Path, default=pathlib.Path("assets"))
p.add_argument("--weights", type=pathlib.Path)
p.add_argument("--outputs", type=pathlib.Path, default=pathlib.Path("outputs"))
p.add_argument("--dedup", action="store_true")
p.add_argument(
    "--one", action="store_true", help="Only evaluate default CRR on Cartoon 002"
)
p.add_argument("--include-controls", action="store_true", help="Evaluate all 1,390 dual-branch outputs")
args = p.parse_args()
ROOT = args.assets
GEN_ROOT = args.outputs
ARCHIVE_DIR = GEN_ROOT / ("unique" if args.dedup else "main")
if args.include_controls:
    ARCHIVE_DIR = ARCHIVE_DIR / "with_controls"
if args.one:
    ARCHIVE_DIR = ARCHIVE_DIR / "one"
(ARCHIVE_DIR / "tables").mkdir(parents=True, exist_ok=True)
device = torch.device("cuda")
W_DIR = args.weights or ROOT / "weights"
SUITE_SPECS = [
    (
        s,
        ids,
        "cartoon" if i < 2 else ("oil" if i == 2 else "pastel"),
        [a["name"] for a in arms + (FOLLOWUP.get(s, []) if args.include_controls else [])],
    )
    for i, (s, ids, arms, *_) in enumerate(SUITES)
]
if args.one:
    SUITE_SPECS = [("formal_cartoon_50", ["002"], "cartoon", ["crr_lam04_g10"])]
with (DATA / "reference_inventory.csv").open(encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))
c_refs = []
seen = set()
for row in records:
    if row["included"] != "1" or (args.dedup and row["sha256"] in seen):
        continue
    path = ROOT / "data/cartoon_muti_1" / row["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Reference mismatch: {path}")
    c_refs.append(path)
    seen.add(row["sha256"])
assert len(c_refs) == (675 if args.dedup else 688)

print("=== LOADING FROZEN EVALUATION BACKBONES ===", flush=True)
# 1. Exact AlexNet LPIPS v0.1
old_hub, old_api = torch.hub.load_state_dict_from_url, tvapi.load_state_dict_from_url


def off_alex(url, *u, **kw):
    return torch.load(
        str(W_DIR / "alexnet-owt-7be5be79.pth"), map_location="cpu", weights_only=True
    )


try:
    torch.hub.load_state_dict_from_url = off_alex
    tvapi.load_state_dict_from_url = off_alex
    lpips_m = (
        lpips.LPIPS(
            net="alex",
            version="0.1",
            pretrained=False,
            pnet_rand=False,
            eval_mode=True,
            verbose=False,
        )
        .to(device)
        .eval()
    )
    lpips_m.load_state_dict(
        torch.load(
            str(W_DIR / "lpips_alex_v0.1.pth"), map_location="cpu", weights_only=True
        ),
        strict=False,
    )
finally:
    torch.hub.load_state_dict_from_url, tvapi.load_state_dict_from_url = (
        old_hub,
        old_api,
    )

# 2. Exact CLIP ViT-B/32
clip_m, clip_tf = clip.load(str(W_DIR / "ViT-B-32.pt"), device=device, jit=False)
clip_m.eval()

# 3. DINO ViT-B/8
dino = timm.create_model("vit_base_patch8_224.dino", pretrained=True).to(device).eval()
lk = {}
dino.blocks[-1].attn.qkv.register_forward_hook(
    lambda m, i, o: lk.update(
        k=o.reshape(o.shape[0], o.shape[1], 3, o.shape[2] // 3)[:, :, 1, :]
    )
)
dino_tf = T.Compose(
    [
        T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)

# 4. Inception-v3 pool3 (2048-d) for unbiased KID & exploratory FID
inc_m = (
    timm.create_model("inception_v3", pretrained=True, num_classes=0).to(device).eval()
)
inc_tf = T.Compose(
    [
        T.Resize((299, 299), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)

with torch.no_grad():
    TEXT_FEATS = {
        "cartoon": F.normalize(
            clip_m.encode_text(clip.tokenize(["cartoon style"]).to(device)).float(),
            dim=-1,
        )[0],
        "oil": F.normalize(
            clip_m.encode_text(
                clip.tokenize(["oil painting style"]).to(device)
            ).float(),
            dim=-1,
        )[0],
        "pastel": F.normalize(
            clip_m.encode_text(
                clip.tokenize(["pastel anime illustration style"]).to(device)
            ).float(),
            dim=-1,
        )[0],
    }

c_clip, c_dino, c_inc = [], [], []
cb, db, ib = [], [], []
with torch.no_grad():
    for idx, p in enumerate(c_refs):
        im = Image.open(p).convert("RGB")
        cb.append(clip_tf(im))
        db.append(dino_tf(im))
        ib.append(inc_tf(im))
        if len(cb) == 32 or idx == len(c_refs) - 1:
            c_clip.append(
                F.normalize(
                    clip_m.encode_image(torch.stack(cb).to(device)).float(), dim=-1
                ).cpu()
            )
            c_dino.append(
                F.normalize(
                    dino.forward_features(torch.stack(db).to(device))[:, 0, :], dim=-1
                ).cpu()
            )
            c_inc.append(inc_m(torch.stack(ib).to(device)).float().cpu())
            cb, db, ib = [], [], []
REF_INC_CARTOON = torch.cat(c_inc).numpy().astype(np.float64)
STYLE_CENT = {
    "cartoon": (
        F.normalize(torch.cat(c_clip).mean(0, keepdim=True), dim=-1).to(device)[0],
        F.normalize(torch.cat(c_dino).mean(0, keepdim=True), dim=-1).to(device)[0],
    ),
}
for st_key, fn in [("oil", "deer_c1.jpg"), ("pastel", "girl_c1.jpg")]:
    path = ROOT / "data" / fn
    digest = {
        "oil": "2407b10d9a7b0c02a5f4fc89a3170ae36bc372792bf61063e564fb4691069894",
        "pastel": "90b3f128491858388dc1d17cc7535628b6b38dae37b5dea7668c6f1a132d7cbe",
    }
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest[st_key]:
        raise ValueError(f"Reference mismatch: {path}")
    im = Image.open(path).convert("RGB")
    with torch.no_grad():
        cf = F.normalize(
            clip_m.encode_image(clip_tf(im).unsqueeze(0).to(device)).float(), dim=-1
        )[0]
        df = F.normalize(
            dino.forward_features(dino_tf(im).unsqueeze(0).to(device))[:, 0, :], dim=-1
        )[0]
    STYLE_CENT[st_key] = (cf, df)


@torch.no_grad()
def get_dino(im):
    f = F.normalize(
        dino.forward_features(dino_tf(im).unsqueeze(0).to(device))[:, 0, :], dim=-1
    )[0]
    k = F.normalize(lk["k"][:, 1:, :], dim=-1)
    return f, torch.bmm(k, k.transpose(1, 2))[0]


def edge_metrics(c_pil, o_pil):
    w, h = c_pil.size
    a = np.asarray(c_pil.convert("L"), dtype=np.float32)
    b = np.asarray(o_pil.resize((w, h), Image.BILINEAR).convert("L"), dtype=np.float32)
    ma = np.sqrt(
        cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) ** 2
        + 1e-8
    ).ravel()
    mb = np.sqrt(
        cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) ** 2
        + 1e-8
    ).ravel()
    ma -= ma.mean()
    mb -= mb.mean()
    corr = float(np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-8))
    ea = cv2.Canny(a.astype(np.uint8), 80, 160) > 0
    eb = cv2.Canny(b.astype(np.uint8), 80, 160) > 0
    k = np.ones((3, 3), np.uint8)
    pr = float(
        (eb & (cv2.dilate(ea.astype(np.uint8), k) > 0)).sum() / (eb.sum() + 1e-8)
    )
    rc = float(
        (ea & (cv2.dilate(eb.astype(np.uint8), k) > 0)).sum() / (ea.sum() + 1e-8)
    )
    return corr, 2 * pr * rc / (pr + rc + 1e-8)


def lpips_t(im):
    arr = (
        np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )
    return (torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0) * 2 - 1).to(
        device
    )


USED_IDS = sorted({sid for _, ids, _, _ in SUITE_SPECS for sid in ids})
C_CACHE = {}
for sid in USED_IDS:
    cim = Image.open(load_image(ROOT, sid)).convert("RGB")
    _, cssm = get_dino(cim)
    C_CACHE[sid] = (cim, lpips_t(cim), np.asarray(cim, dtype=np.uint8), cssm)


# ============================================================
# Evaluate All Suites
# ============================================================
all_rows = []
inc_feats_cartoon50 = {}

for suite_name, ids, st_key, arms in SUITE_SPECS:
    tf = TEXT_FEATS[st_key]
    ccent, dcent = STYLE_CENT[st_key]
    print(f"Evaluating {suite_name} ({len(ids)} x {len(arms)})...", flush=True)
    for arm in arms:
        inc_list = []
        with torch.no_grad():
            for sid in ids:
                od = GEN_ROOT / suite_name / sid / arm
                oim = Image.open(od / "output.png").convert("RGB")
                au = json.loads((od / "audit.json").read_text(encoding="utf-8"))
                cim, clp, carr, cssm = C_CACHE[sid]

                lp = float(lpips_m(clp, lpips_t(oim), normalize=False).item())
                oarr = np.asarray(oim, dtype=np.uint8)
                if oarr.shape != carr.shape:
                    oarr = cv2.resize(
                        oarr,
                        (carr.shape[1], carr.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                ss = float(
                    ssim_fn(
                        carr,
                        oarr,
                        data_range=255,
                        channel_axis=2,
                        win_size=7,
                        gaussian_weights=False,
                        use_sample_covariance=True,
                        K1=0.01,
                        K2=0.03,
                    )
                )
                cf = F.normalize(
                    clip_m.encode_image(clip_tf(oim).unsqueeze(0).to(device)).float(),
                    dim=-1,
                )[0]
                dcls, dssm = get_dino(oim)
                ec, ef = edge_metrics(cim, oim)

                if suite_name == "formal_cartoon_50":
                    inc_list.append(
                        inc_m(inc_tf(oim).unsqueeze(0).to(device))
                        .float()
                        .cpu()
                        .numpy()[0]
                    )

                all_rows.append(
                    {
                        "suite": suite_name,
                        "style": st_key,
                        "arm": arm,
                        "sample_id": sid,
                        "lpips": lp,
                        "ssim": ss,
                        "dino_str": float(F.mse_loss(dssm, cssm).item()),
                        "edge_corr": ec,
                        "edge_f1": ef,
                        "clip_txt": float(torch.dot(cf, tf).item()),
                        "clip_img": float(torch.dot(cf, ccent).item()),
                        "dino_sty": float(torch.dot(dcls, dcent).item()),
                        "s_t_mean": au["s_t_mean"],
                        "s_t_median": au["s_t_median"],
                        "s_t_max": au["s_t_max"],
                        "cap_hit_frac": au["cap_hit_frac"],
                        "step_rms_rel_err_mean": au["step_rms_rel_err_mean"],
                        "cum_raw_l2": au["cum_raw_l2"],
                        "cum_app_l2": au["cum_app_l2"],
                        "clamp_elem_frac_mean": au["clamp_elem_frac_mean"],
                        "raw_preclamp_max_abs": au["raw_preclamp_max_abs"],
                        "edge_share_before": au["edge_share_before_mean"],
                        "edge_share_after": au["edge_share_after_mean"],
                        "delta_edge_share": au["delta_edge_share_mean"],
                        **(regional_edges(cim, oim) if args.include_controls else {}),
                    }
                )
        if suite_name == "formal_cartoon_50":
            inc_feats_cartoon50[arm] = np.stack(inc_list, axis=0).astype(np.float64)

with open(ARCHIVE_DIR / "tables/per_image.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    w.writeheader()
    w.writerows(all_rows)


# ============================================================

if args.one:
    print(all_rows[0])
    raise SystemExit(0)


def poly_mmd2_unbiased(X, Y):
    # X: [m, d], Y: [n, d], degree-3 polynomial kernel (x^T y / d + 1)^3
    d = X.shape[1]
    m, n = X.shape[0], Y.shape[0]
    Kxx = (X @ X.T / d + 1.0) ** 3
    Kyy = (Y @ Y.T / d + 1.0) ** 3
    Kxy = (X @ Y.T / d + 1.0) ** 3
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return float(
        Kxx.sum() / (m * (m - 1)) + Kyy.sum() / (n * (n - 1)) - 2.0 * Kxy.mean()
    )


def compute_fid(X, Y):
    mu1, mu2 = X.mean(axis=0), Y.mean(axis=0)
    s1, s2 = np.cov(X, rowvar=False), np.cov(Y, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2.0 * covmean))


print(
    "\n=== PIPELINE 2: UNBIASED KID (SUBSAMPLING) & EXPLORATORY FID (CARTOON N=50) ===",
    flush=True,
)
rng_kid = np.random.default_rng(20261224)
# Preserve the random stream used before the 40-image subsampling analysis.
N_KID_BOOT = 2000
rng_kid.integers(
    0, REF_INC_CARTOON.shape[0], size=(N_KID_BOOT, REF_INC_CARTOON.shape[0])
)
rng_kid.integers(0, 50, size=(N_KID_BOOT, 50))

kid_rows = []

for arm, X in inc_feats_cartoon50.items():
    kid_pt = poly_mmd2_unbiased(X, REF_INC_CARTOON)
    # Fast two-sample independent bootstrap using precomputed Gram matrices!
    d = X.shape[1]
    Kxx_full = (X @ X.T / d + 1.0) ** 3
    Kyy_full = (REF_INC_CARTOON @ REF_INC_CARTOON.T / d + 1.0) ** 3
    Kxy_full = (X @ REF_INC_CARTOON.T / d + 1.0) ** 3
    # Exact unbiased repeated subsampling WITHOUT replacement (standard Bińkowski et al. KID protocol;
    # avoids duplicate-index inflation of off-diagonal K(x_i, x_i) terms in U-statistic bootstrap)
    m, n = X.shape[0], REF_INC_CARTOON.shape[0]
    N_SUB = 2000
    SUB_SIZE = 40
    subs = np.empty(N_SUB, dtype=np.float64)
    for b in range(N_SUB):
        gi = rng_kid.choice(m, size=SUB_SIZE, replace=False)
        ri = rng_kid.choice(n, size=SUB_SIZE, replace=False)
        kxx = Kxx_full[np.ix_(gi, gi)]
        kyy = Kyy_full[np.ix_(ri, ri)]
        kxy = Kxy_full[np.ix_(gi, ri)]
        sum_xx = kxx.sum() - np.trace(kxx)
        sum_yy = kyy.sum() - np.trace(kyy)
        subs[b] = (
            sum_xx / (SUB_SIZE * (SUB_SIZE - 1))
            + sum_yy / (SUB_SIZE * (SUB_SIZE - 1))
            - 2.0 * kxy.mean()
        )

    lo, hi = float(np.percentile(subs, 2.5)), float(np.percentile(subs, 97.5))
    fid_pt = compute_fid(X, REF_INC_CARTOON)
    kid_rows.append(
        {
            "arm": arm,
            "kid_full": kid_pt,
            "kid_sub40_mean": float(subs.mean()),
            "kid_sub40_sd": float(subs.std(ddof=1)),
            "kid_sub40_p025": lo,
            "kid_sub40_p975": hi,
            "fid_exploratory": fid_pt,
        }
    )
    print(
        f"  {arm:18s} | KID={kid_pt:.5f} (sub40 mean={subs.mean():.5f} ± {subs.std(ddof=1):.5f}, 95%=[{lo:.5f}, {hi:.5f}]) | FID(expl)={fid_pt:.2f}",
        flush=True,
    )

with open(
    ARCHIVE_DIR / "tables/cartoon50_kid_fid.csv", "w", encoding="utf-8", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=list(kid_rows[0].keys()))
    w.writeheader()
    w.writerows(kid_rows)
