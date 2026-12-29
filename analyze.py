"""Recompute matched comparisons and check the aggregate preference counts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

from protocol import CARTOON_50, DATA, OIL_30, SUITES


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


METRICS_INFO = [
    ("lpips", True, True),
    ("edge_f1", False, True),
    ("dino_str", True, True),
    ("clip_txt", False, True),
    ("clip_img", False, True),
    ("ssim", False, False),
    ("edge_corr", False, False),
    ("dino_sty", False, False),
]


def paired_stats(a_vals, b_vals, low_good, seed=20261224):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_d = float(diff.mean())
    rng = np.random.default_rng(seed)
    # 20,000 content-unit paired bootstrap
    idx = rng.integers(0, n, size=(20000, n))
    bmeans = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    # Two-sided Wilcoxon signed-rank test
    if np.allclose(diff, 0.0):
        w_p = 1.0
    else:
        w_p = float(
            stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue
        )
    # Two-sided paired sign-flip permutation test (20,000)
    signs = rng.choice([-1.0, 1.0], size=(20000, n))
    pmeans = (signs * diff[None, :]).mean(axis=1)
    perm_p = float((np.sum(np.abs(pmeans) >= abs(mean_d) - 1e-15) + 1) / (20000 + 1))
    wins = int(np.sum(diff < 0)) if low_good else int(np.sum(diff > 0))
    return mean_d, ci_lo, ci_hi, w_p, perm_p, wins, n


def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


COMPARISONS = [
    ("formal_cartoon_50", "Primary", "crr_lam04_g10", "scalar_g10"),
    ("formal_cartoon_50", "Secondary", "crr_lam00_g10", "scalar_g10"),
    ("formal_cartoon_50", "Secondary", "crr_lam04_g05", "scalar_g05"),
    ("formal_cartoon_50", "Secondary", "crr_lam00_g05", "scalar_g05"),
    ("formal_cartoon_50", "Param", "crr_lam10_g10", "scalar_g10"),
    ("formal_cartoon_50", "Legacy", "crr_lam04_g10", "legacy_core_g10"),
    ("formal_oil_30", "Primary", "crr_lam04_g10", "scalar_g10"),
    ("formal_oil_30", "Secondary", "crr_lam00_g10", "scalar_g10"),
    ("formal_oil_30", "Param", "crr_lam10_g10", "scalar_g10"),
    ("formal_pastel_30", "Primary", "crr_lam04_g10", "scalar_g10"),
    ("formal_pastel_30", "Secondary", "crr_lam00_g10", "scalar_g10"),
    ("formal_pastel_30", "Param", "crr_lam10_g10", "scalar_g10"),
]


def comparisons(all_rows):
    paired_rows = []
    for suite_name, priority, arm_a, arm_b in COMPARISONS:
        ids = CARTOON_50 if suite_name == "formal_cartoon_50" else OIL_30
        tmp = []
        for k, lg, is_prim in METRICS_INFO:
            va = [
                next(
                    r[k]
                    for r in all_rows
                    if r["suite"] == suite_name
                    and r["arm"] == arm_a
                    and r["sample_id"] == s
                )
                for s in ids
            ]
            vb = [
                next(
                    r[k]
                    for r in all_rows
                    if r["suite"] == suite_name
                    and r["arm"] == arm_b
                    and r["sample_id"] == s
                )
                for s in ids
            ]
            md, lo, hi, wp, pp, wins, n = paired_stats(va, vb, lg)
            tmp.append(
                {
                    "suite": suite_name,
                    "priority": priority,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "metric": k,
                    "is_primary_metric": is_prim,
                    "n": n,
                    "mean_diff": md,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "wilcoxon_p": wp,
                    "perm_p": pp,
                    "wins": wins,
                    "wilcoxon_p_holm": float("nan"),
                    "perm_p_holm": float("nan"),
                }
            )
        # Holm-Bonferroni strictly across the 5 pre-specified primary endpoints
        prim_idx = [i for i, r in enumerate(tmp) if r["is_primary_metric"]]
        w_adj = holm_bonferroni([tmp[i]["wilcoxon_p"] for i in prim_idx])
        p_adj = holm_bonferroni([tmp[i]["perm_p"] for i in prim_idx])
        for idx, wa, pa in zip(prim_idx, w_adj, p_adj):
            tmp[idx]["wilcoxon_p_holm"] = wa
            tmp[idx]["perm_p_holm"] = pa

        paired_rows.extend(tmp)
    return paired_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA / "per_image.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = read(args.input)
    expected = {
        (s, sid, a["name"]) for s, ids, arms, *_ in SUITES for sid in ids for a in arms
    }
    if (
        len(rows) != len(expected)
        or {(r["suite"], r["sample_id"], r["arm"]) for r in rows} != expected
    ):
        raise ValueError(
            "Expected exactly one row for each of the 810 protocol outputs"
        )
    for r in rows:
        for k in list(r)[4:]:
            r[k] = float(r[k])
    tests = comparisons(rows)
    if args.output:
        with args.output.open("x", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=tests[0].keys())
            w.writeheader()
            w.writerows(tests)
    if args.input == DATA / "per_image.csv":
        reference = read(DATA / "paired_stats.csv")
        assert len(tests) == len(reference) == 96
        for a, b in zip(tests, reference):
            for k, v in a.items():
                if isinstance(v, (str, bool)):
                    assert str(v) == b[k]
                else:
                    np.testing.assert_allclose(
                        v, float(b[k]), atol=1e-12, equal_nan=True
                    )
        print(
            "Verified all 96 paired results, including bootstrap intervals and adjusted tests."
        )
    ext = read(DATA / "styleid_per_image.csv")
    assert len(ext) == 60
    for suite, ids, *_ in SUITES:

        def vec(arm, key="edge_f1", suite=suite, ids=ids):
            by_id = {
                r["sample_id"]: float(r[key])
                for r in rows + ext
                if r["suite"] == suite and r["arm"] == arm
            }
            return np.array([by_id[i] for i in ids])

        c = "crr_lam04_g10"
        b = "scalar_g10"
        gain = vec(c) - vec(b)
        norm = vec(c, "cum_app_l2").mean() / vec(b, "cum_app_l2").mean() - 1
        print(
            f"{suite}  Edge-F1 {gain.mean():+.4f}  wins {(gain > 0).sum()}/{len(ids)}  norm {norm:+.1%}"
        )
        if len(ids) == 10:
            unscaled = vec("scsf_noem_lam04") - vec(b)
            idx = np.random.default_rng(20261228).integers(0, 10, (20000, 10))
            ratio = gain[idx].mean(1) / unscaled[idx].mean(1)
            print(
                "  Retained gain",
                round(gain.mean() / unscaled.mean(), 4),
                "95% interval",
                np.percentile(ratio, [2.5, 97.5]),
            )
        if len(ids) == 30:
            print(
                "  Edge-F1 vs StyleID",
                round((vec(c) - vec("styleid_cvpr2024")).mean(), 4),
            )
    votes = read(DATA / "item_votes.csv")
    for r in read(DATA / "rated_preferences.csv"):
        group = [
            x
            for x in votes
            if r["adapter"] == "All" or x["adapter"] == r["adapter"].lower()
        ]
        q = {"1": "structure", "2": "overall"}[r["question"]]
        n = sum(int(x["raters"]) for x in group)
        wins = sum(int(x[q]) for x in group)
        assert (wins, n) == (int(r["votes"]), int(r["total"]))
        if r["adapter"] == "All":
            print(f"{q}  {wins}/{n} ({wins / n:.1%})")


if __name__ == "__main__":
    main()
