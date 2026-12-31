"""CPU-only checks for the constrained residual operator."""

import unittest

import torch

from crr import cfg_prediction, em_rescale, predict
from protocol import FOLLOWUP, SUITES


class TestCRR(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.base = torch.randn(3, 4, 9, 13)
        self.style = torch.randn_like(self.base)
        self.ws = torch.rand(1, 1, 9, 13)

    def test_flat_mask(self):
        scalar, _ = predict(self.base, self.style, self.ws, {"mode": "scalar"}, 991)
        for lam in (0, 0.4, 1):
            out, _ = predict(
                self.base,
                self.style,
                torch.ones_like(self.ws),
                {"mode": "crr", "lam": lam},
                991,
            )
            torch.testing.assert_close(out, scalar)

    def test_zero_residual(self):
        noise, _ = predict(
            self.base, self.base, self.ws, {"mode": "crr", "lam": 0.4}, 991
        )
        torch.testing.assert_close(noise, cfg_prediction(self.base, 7.5))

    def test_cap(self):
        mod, scale, hit = em_rescale(0.1 * self.base, self.base)
        self.assertTrue(hit)
        self.assertEqual(scale, 1.5)
        torch.testing.assert_close(mod, self.base * 0.15)

    def test_followup(self):
        self.assertEqual(sum(len(ids) * len(FOLLOWUP.get(s, [])) for s, ids, *_ in SUITES), 580)
        for arms in FOLLOWUP.values():
            for arm in arms:
                y, a = predict(self.base, self.style, self.ws, arm, 491, step=50)
                self.assertTrue(torch.isfinite(y).all())
                if arm.get("no_rescale"):
                    self.assertEqual(a["s_t"], 1.0)
                    self.assertFalse(a["cap_hit"])
                    self.assertLess(a["app_cfg_rms"], a["raw_cfg_rms"])
                if arm["name"] == "uncapped":
                    self.assertFalse(a["cap_hit"])
                    self.assertAlmostEqual(a["raw_cfg_rms"], a["app_cfg_rms"], places=5)
                if arm["name"].startswith("cap"):
                    self.assertLessEqual(a["s_t"], arm["cap"])

    def test_ramp(self):
        arm = {"mode": "scalar", "ramp": True}
        gains = []
        for k in range(100):
            y, audit = predict(self.base, self.style, self.ws, arm, 991 - 10*k, step=k)
            g = 0.6 + 0.4*k/99
            ref, _ = predict(self.base, self.style, self.ws, {"mode": "scalar", "gain": g}, 991 - 10*k)
            torch.testing.assert_close(y, ref)
            gains.append(audit["gain"])
        self.assertEqual((gains[0], gains[-1]), (0.6, 1.0))
        self.assertAlmostEqual(sum(gains)/100, 0.8)

    def test_all_arms(self):
        for _, _, arms, *_ in SUITES:
            for arm in arms:
                noise, audit = predict(
                    self.base, self.style, self.ws, arm, 491, torch.rand(1, 3, 72, 104)
                )
                self.assertEqual(noise.shape, (1, 4, 9, 13))
                self.assertTrue(torch.isfinite(noise).all())
                self.assertLessEqual(audit["s_t"], 1.5)


if __name__ == "__main__":
    unittest.main()
