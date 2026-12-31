"""Frozen splits, adapter hashes, prompts and treatments."""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
with (DATA / "coco_val2017.csv").open(encoding="utf-8-sig") as f:
    CONTENT = {r["sample_id"]: r for r in csv.DictReader(f)}


def ids(role):
    return [sid for sid, r in CONTENT.items() if r["role"] == role]


EXPLORE_10 = ids("explore_10")
CARTOON_50 = ids("formal_A_cartoon50")
OIL_30 = PASTEL_30 = ids("formal_B_cross30")
EXPECTED_LORA_SHA = {
    "lora_cartoon_muti_1.ckpt": "6f998f432588cc22dc8e58454e8e2ca948746a03f7f6e4f7fa0deac2785be3af",
    "lora_deer_c1.ckpt": "0657b8b37d3de372d9f5c7d610fdda11f872fa91b6dc143a30db6e1bfd73c070",
    "lora_girl_c1.ckpt": "e907df5e93da83ca364fd4a7e14da6188c67aa29f01628010047ab86c8d900ec",
}
CARTOON_FORMAL_ARMS = [
    {"name": "scalar_g05", "mode": "scalar", "gain": 0.5, "cap": 1.5},
    {"name": "scalar_g10", "mode": "scalar", "gain": 1.0, "cap": 1.5},
    {"name": "scalar_g20", "mode": "scalar", "gain": 2.0, "cap": 1.5},
    {"name": "legacy_core_g10", "mode": "legacy_core", "gain": 1.0, "cap": 1.5},
    {"name": "crr_lam00_g05", "mode": "crr", "lam": 0.0, "gain": 0.5, "cap": 1.5},
    {"name": "crr_lam00_g10", "mode": "crr", "lam": 0.0, "gain": 1.0, "cap": 1.5},
    {"name": "crr_lam04_g05", "mode": "crr", "lam": 0.4, "gain": 0.5, "cap": 1.5},
    {"name": "crr_lam04_g10", "mode": "crr", "lam": 0.4, "gain": 1.0, "cap": 1.5},
    {"name": "crr_lam10_g10", "mode": "crr", "lam": 1.0, "gain": 1.0, "cap": 1.5},
]

CROSS_FORMAL_ARMS = [
    {"name": "scalar_g10", "mode": "scalar", "gain": 1.0, "cap": 1.5},
    {"name": "crr_lam00_g10", "mode": "crr", "lam": 0.0, "gain": 1.0, "cap": 1.5},
    {"name": "crr_lam04_g10", "mode": "crr", "lam": 0.4, "gain": 1.0, "cap": 1.5},
    {"name": "crr_lam10_g10", "mode": "crr", "lam": 1.0, "gain": 1.0, "cap": 1.5},
]

EXPLORE10_ABLATION_ARMS = [
    {
        "name": "orig_30_25",
        "mode": "orig_direct",
        "gain": 1.0,
        "lora_conv": 30,
        "lora_attn": 25,
    },
    {"name": "orig_80_50", "mode": "orig_direct", "gain": 1.0},
    {"name": "scalar_g10", "mode": "scalar", "gain": 1.0},
    {"name": "box_global_g10", "mode": "box_global", "gain": 1.0},
    {"name": "gauss_global_g10", "mode": "gauss_global", "gain": 1.0},
    {"name": "spatial_only_g10", "mode": "spatial_only", "gain": 1.0},
    {"name": "scsf_noem_lam04", "mode": "scsf_noem", "gain": 1.0, "lam": 0.4},
    {
        "name": "precfg_crr_lam04",
        "mode": "precfg_crr",
        "gain": 1.0,
        "lam": 0.4,
        "cap": 1.5,
    },
    {"name": "crr_lam00_g10", "mode": "crr", "gain": 1.0, "lam": 0.0, "cap": 1.5},
    {"name": "crr_lam04_g10", "mode": "crr", "gain": 1.0, "lam": 0.4, "cap": 1.5},
    {"name": "crr_lam10_g10", "mode": "crr", "gain": 1.0, "lam": 1.0, "cap": 1.5},
    {"name": "latelora_only_g10", "mode": "scalar", "gain": 1.0, "late_lora": True},
]


# Separate follow-ups so the original 810-run protocol remains reproducible.
CAP_CONTROLS = [
    {"name": name, "mode": "crr", "lam": 0.4, "gain": 1.0, "cap": cap}
    for name, cap in (("cap100", 1.0), ("cap125", 1.25), ("cap200", 2.0), ("uncapped", "inf"))
]
GROUP_B_CONTROLS = [
    {"name": f"scalar_g0{i}", "mode": "scalar", "gain": i / 10}
    for i in range(5, 10)
] + [
    {"name": "ramp06_10", "mode": "scalar", "ramp": True},
    {"name": "no_rescale", "mode": "crr", "gain": 1.0, "lam": 0.4, "no_rescale": True},
    {"name": "spatial11", "mode": "crr", "gain": 1.1, "lam": 0.0},
    {"name": "spatial12", "mode": "crr", "gain": 1.2, "lam": 0.0},
]
FOLLOWUP = {
    "explore10_ablation_cap15": CAP_CONTROLS,
    "formal_oil_30": GROUP_B_CONTROLS,
    "formal_pastel_30": GROUP_B_CONTROLS,
}

SUITES = [
    (
        "formal_cartoon_50",
        CARTOON_50,
        CARTOON_FORMAL_ARMS,
        "lora_cartoon_muti_1.ckpt",
        "flat cartoon style, cel shading illustration, highly detailed",
        "flat cartoon illustration, bold outlines, cel shading, smooth color blocks",
        "photo, realistic texture, noise, blur, grain, messy background",
    ),
    (
        "explore10_ablation_cap15",
        EXPLORE_10,
        EXPLORE10_ABLATION_ARMS,
        "lora_cartoon_muti_1.ckpt",
        "flat cartoon style, cel shading illustration, highly detailed",
        "flat cartoon illustration, bold outlines, cel shading, smooth color blocks",
        "photo, realistic texture, noise, blur, grain, messy background",
    ),
    (
        "formal_oil_30",
        OIL_30,
        CROSS_FORMAL_ARMS,
        "lora_deer_c1.ckpt",
        "",
        "painting of <sss>, oil painting, textured brushstrokes",
        "ugly, blurry, black, low res, unrealistic",
    ),
    (
        "formal_pastel_30",
        PASTEL_30,
        CROSS_FORMAL_ARMS,
        "lora_girl_c1.ckpt",
        "",
        "painting of <sss>, pastel anime illustration, soft colors",
        "ugly, blurry, black, low res, unrealistic",
    ),
]
