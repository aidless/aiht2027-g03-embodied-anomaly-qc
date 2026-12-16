"""最小质检基线单元测试（标准库 unittest + numpy）。

跑法（仓库根目录）：python3 -m unittest discover -s tests -v
阈值类断言取宽松下界/上限，口径与 scripts/run_demo.py 同条件（同种子、默认阈值）。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from qc_baseline import (ANOMALY_TYPES, detect_anomalies, evaluate_samples,  # noqa: E402
                         generate_normal_trajectory, inject_spike, make_sample,
                         threshold_sweep)

# 每类异常在默认阈值下的检出率下界（实测约 0.72–1.0，留宽松余量）
MIN_DETECTION = {
    "dropout_repeat": 0.8,
    "spike": 0.8,
    "freeze": 0.8,
    "noise": 0.5,
    "drift": 0.5,
}
MAX_NORMAL_FPR = 0.02  # 实测正常样本纯步误删率远低于此


class TestGeneration(unittest.TestCase):
    def test_deterministic_per_seed(self) -> None:
        a = generate_normal_trajectory(42)
        b = generate_normal_trajectory(42)
        self.assertEqual(a.shape, (200, 6))
        self.assertTrue(np.array_equal(a, b))

    def test_different_seed_differs(self) -> None:
        a = generate_normal_trajectory(42)
        b = generate_normal_trajectory(43)
        self.assertFalse(np.allclose(a, b))

    def test_spike_injection_does_not_mutate_input(self) -> None:
        x = generate_normal_trajectory(1)
        before = x.copy()
        _y, labels = inject_spike(x, 100, 5.0, channel=0)
        self.assertTrue(np.array_equal(x, before))
        self.assertEqual(labels, {100})


class TestDetection(unittest.TestCase):
    def test_each_anomaly_type_detectable(self) -> None:
        for kind in ANOMALY_TYPES:
            with self.subTest(anomaly_type=kind):
                sample = make_sample(42, kind)
                flagged = detect_anomalies(sample["trajectory"])
                labels = sample["labels"]
                self.assertTrue(labels)
                rate = len(labels & flagged) / len(labels)
                self.assertGreaterEqual(rate, MIN_DETECTION[kind],
                                        f"{kind}: detection {rate:.3f} < {MIN_DETECTION[kind]}")

    def test_normal_fpr_below_cap(self) -> None:
        samples = [make_sample(1000 + i) for i in range(20)]
        result = evaluate_samples(samples)
        self.assertEqual(result["detection_rate"], 0.0)  # 无标注步
        self.assertLess(result["false_positive_rate"], MAX_NORMAL_FPR,
                        f"normal FPR {result['false_positive_rate']:.4f} >= {MAX_NORMAL_FPR}")

    def test_threshold_monotonicity(self) -> None:
        samples = [make_sample(1000 + i) for i in range(10)]
        samples += [make_sample(2000 + i, "noise") for i in range(5)]
        samples += [make_sample(2100 + i, "drift") for i in range(5)]
        sweep = threshold_sweep(samples, [0.08, 0.12, 0.18, 0.25, 0.35, 0.5])
        fprs = [row["false_positive_rate"] for row in sweep]
        for lo, hi in zip(fprs, fprs[1:]):
            self.assertGreaterEqual(lo, hi, f"FPR not non-increasing as threshold grows: {fprs}")


if __name__ == "__main__":
    unittest.main()
