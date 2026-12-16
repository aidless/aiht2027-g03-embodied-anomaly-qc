"""G03 最小质检基线 demo：固定种子合成样本 → 规则基线 → 阈值扫 → results/demo.json。

跑法（仓库根目录）：python3 scripts/run_demo.py

明确标注：合成异常 ≠ 真实异常分布。本 demo 只验证「生成—注入—检测—评测」
管线与检出/误删口径在小样本上可复算，不外推到真实机器人轨迹；
真实轨迹数据与仿真环境未确认（不得默认 Isaac 等特定仿真器）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from qc_baseline import (ANOMALY_TYPES, DEFAULT_THRESHOLD, detect_anomalies,  # noqa: E402
                         evaluate_samples, make_sample, pooled_rates,
                         threshold_sweep)

N_NORMAL = 20
N_PER_TYPE = 10
THRESHOLDS = [0.08, 0.12, 0.18, 0.25, 0.35, 0.5]
DISCLAIMER = "合成异常≠真实异常分布：本 demo 为合成 6 维正弦+噪声轨迹与规则注入异常，仅验证管线与口径，不代表真实机器人异常检出水平。"


def build_samples() -> list[dict]:
    samples = [make_sample(1000 + i) for i in range(N_NORMAL)]
    for k, kind in enumerate(ANOMALY_TYPES):
        samples += [make_sample(2000 + k * 100 + i, kind) for i in range(N_PER_TYPE)]
    return samples


def main() -> None:
    samples = build_samples()
    normals = [s for s in samples if s["anomaly_type"] is None]
    result_default = evaluate_samples(samples, threshold=DEFAULT_THRESHOLD)
    normal_flagged = sum(len(detect_anomalies(s["trajectory"])) for s in normals)
    normal_steps = sum(s["trajectory"].shape[0] for s in normals)
    sweep = threshold_sweep(samples, THRESHOLDS)
    report = {
        "disclaimer": DISCLAIMER,
        "data": "synthetic (6-dim smooth sine + gaussian noise, T=200)",
        "config": {
            "n_normal": N_NORMAL,
            "n_per_anomaly_type": N_PER_TYPE,
            "anomaly_types": list(ANOMALY_TYPES),
            "default_threshold": DEFAULT_THRESHOLD,
            "seeds": "normal 1000..1019; anomaly 2000+k*100+i (k=type index)",
        },
        "at_default_threshold": {
            "detection_rate": result_default["detection_rate"],
            "fpr_scope_note": "false_positive_rate pools unlabeled steps of all samples",
            "false_positive_rate": result_default["false_positive_rate"],
            "false_positive_rate_on_normal_only": normal_flagged / normal_steps,
            "per_type": {
                kind: {"n_samples": slot["n_samples"],
                       "labeled_steps": slot["labeled_steps"],
                       "detection_rate": slot["detection_rate"]}
                for kind, slot in result_default["per_type"].items()
                if kind != "normal"
            },
        },
        "threshold_sweep": sweep,
    }
    out = REPO_ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(DISCLAIMER)
    print(f"default threshold={DEFAULT_THRESHOLD}: "
          f"detection={result_default['detection_rate']:.3f} "
          f"fpr={result_default['false_positive_rate']:.4f} "
          f"fpr_on_normal_only={normal_flagged / normal_steps:.4f}")
    for kind, slot in report["at_default_threshold"]["per_type"].items():
        print(f"  {kind}: detection={slot['detection_rate']:.3f} "
              f"(n={slot['n_samples']}, labeled_steps={slot['labeled_steps']})")
    print("threshold sweep (threshold, detection_rate, false_positive_rate):")
    for row in sweep:
        print(f"  {row['threshold']:.2f}  {row['detection_rate']:.3f}  {row['false_positive_rate']:.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
