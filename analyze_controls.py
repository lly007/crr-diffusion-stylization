"""Check the follow-up measurements and recompute paired estimates on CPU."""

import argparse
from pathlib import Path

import numpy as np

from analyze import read
from protocol import DATA, FOLLOWUP, SUITES


DEFAULT = "crr_lam04_g10"
BASE = "scalar_g10"
SPATIAL = ["crr_lam00_g10", "spatial11", "spatial12"]
SCALAR = [f"scalar_g{i:02d}" for i in range(5, 11)]
METRICS = ("edge_f1", "clip_img", "dino_sty", "lpips", "cum_app_l2")


def weights(n, seed):
    """Row zero holds the original sample. Each later row is one paired draw."""
    ids = np.random.default_rng(seed).integers(0, n, (20000, n))
    counts = np.zeros((len(ids) + 1, n))
    counts[0] = 1
    np.add.at(counts, (np.arange(1, len(ids) + 1)[:, None], ids), 1)
    return counts / n


def report(name, differences):
    lo, hi = np.percentile(differences[1:], [2.5, 97.5])
    print(f"  {name}: {differences[0]:+.6f} [{lo:+.6f}, {hi:+.6f}]")


def interpolate(x, y, target, sign):
    """Select the most favorable control at a crossing, without extrapolation."""
    a, b = x[:, :-1], x[:, 1:]
    t = target[:, None]
    valid = (t - a) * (t - b) <= 0
    frac = np.divide(t - a, b - a, out=np.zeros_like(a), where=b != a)
    change = np.diff(y, axis=1)
    frac[(a == b) & (sign * change > 0)] = 1
    candidates = y[:, :-1] + frac * change
    best = np.where(valid, sign * candidates, -np.inf).argmax(axis=1)
    index = np.arange(len(best)), best
    score = np.where(valid.any(axis=1), candidates[index], np.nan)
    return score, best + frac[index]


def dataset(path):
    rows = read(path) if path else read(DATA / "per_image.csv") + read(DATA / "followup.csv")
    expected = {
        (name, sid, arm["name"])
        for name, ids, arms, *_ in SUITES
        for sid in ids
        for arm in arms + FOLLOWUP.get(name, [])
    }
    actual = {(r["suite"], r["sample_id"], r["arm"]) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Expected one record per dual-branch output (1,390 total)")
    records = {(r["style"], r["sample_id"], r["arm"]): r for r in rows}
    if not path:
        # Never pair newly evaluated images with archived edge densities.
        edges = read(DATA / "edge_details.csv")
        keys = {(e["style"], e["sample_id"], e["arm"]) for e in edges}
        assert len(keys) == len(edges) == 850
        for e in edges:
            r = records[e["style"], e["sample_id"], e["arm"]]
            p, q = float(e["precision"]), float(e["recall"])
            assert abs(2 * p * q / (p + q + 1e-8) - float(r["edge_f1"])) < 1e-8
            r.update(e)
    return records


def analyze(path=None):
    records = dataset(path)
    for name, ids, arms, *_ in SUITES[1:]:
        style = "cartoon" if name.startswith("explore") else name.split("_")[1]
        print(f"\n{style} (n={len(ids)})")
        w = weights(len(ids), 20261231)

        def vec(arm, metric="edge_f1"):
            return np.array([float(records[style, i, arm][metric]) for i in ids])

        print("  Setting", *METRICS)
        for arm in arms + FOLLOWUP[name]:
            print(" ", arm["name"], *(f"{vec(arm['name'], m).mean():.6f}" for m in METRICS))
        if style == "cartoon":
            for arm in ("cap100", "cap125", DEFAULT, "cap200", "uncapped"):
                hit = vec(arm, "cap_hit_frac").mean()
                err = vec(arm, "step_rms_rel_err_mean").mean()
                print(f"  {arm}: hit {hit:.1%}, RMS error {err:.3%}")
            report("Uncapped minus scalar", w @ (vec("uncapped") - vec(BASE)))
            continue

        nr = "no_rescale"
        report("Retained Edge-F1 gain", (w @ (vec(DEFAULT) - vec(BASE))) / (w @ (vec(nr) - vec(BASE))))
        for arm in (nr, "spatial11", "spatial12", "ramp06_10"):
            for metric in METRICS:
                report(f"Default minus {arm}, {metric}", w @ (vec(DEFAULT, metric) - vec(arm, metric)))
        report("Ramp minus constant 0.8", w @ (vec("ramp06_10") - vec("scalar_g08")))
        if "low_dens" in records[style, ids[0], nr]:
            changes = {}
            for m in ("unmatched", "low", "low_dens", "high_dens", "flat_dens"):
                changes[m] = w @ (vec(DEFAULT, m) - vec(nr, m))
                report(f"Rescaling, {m}", changes[m])
            print(f"  Lower-gradient share of net increase: {changes['low'][0] / changes['unmatched'][0]:.1%}")

        for group, controls, start, seed in (("scalar", SCALAR, 0.5, 20261230),
                                             ("spatial", SPATIAL, 1.0, 20261231)):
            boot = weights(len(ids), seed)
            curves = {m: boot @ np.column_stack([vec(a, m) for a in controls + [DEFAULT]])
                      for m in METRICS}
            for ref in ("clip_img", "dino_sty"):
                x = curves[ref]
                for outcome, sign in (("edge_f1", 1), ("lpips", -1)):
                    y = curves[outcome]
                    score, pos = interpolate(x[:, :-1], y[:, :-1], x[:, -1], sign)
                    ok = np.isfinite(score)
                    rate = ok[1:].mean()
                    label = f"{group}, {ref}, {outcome}, coverage {rate:.2%}"
                    if ok[0] and rate >= 0.95:
                        report(f"{label}, g={start + pos[0]/10:.4f}", y[ok, -1] - score[ok])
                    else:
                        print(f"  {label}, interpolation withheld")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Fresh combined per_image.csv (1,390 rows)")
    analyze(parser.parse_args().input)
