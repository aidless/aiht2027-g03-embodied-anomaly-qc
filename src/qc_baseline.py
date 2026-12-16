"""课题 G03 最小质检基线：正常轨迹合成 + 异常注入 + 规则检测器 + 评测。

数据形态：``(T, D)`` 二维数组，T=200 步、D=6 维关节角序列（量纲任意，
只是合成数）。正常轨迹 = 每通道平滑正弦（基频+二次谐波，参数由种子派生）
+ 高斯小噪声。异常在正常轨迹上按段注入并给出步级标注集合。

检测器纯规则（无训练）：一阶差分跳变、二阶差分噪声、滑动均值差分漂移、
零差分连段（冻结/丢帧重复）四条规则，阈值由单个参数 ``threshold`` 缩放，
其余阈值是其固定倍数（见 ``detect_anomalies``），故阈值越大标记越少、
误删率单调不增。

注意：本模块的合成异常不是真实机器人异常分布，只用于管线冒烟与
检出/误删口径验证，结论不得外推到真实轨迹。
"""

from __future__ import annotations

import numpy as np

DEFAULT_THRESHOLD = 0.18
ANOMALY_TYPES = ("dropout_repeat", "spike", "freeze", "noise", "drift")


# --------------------------------------------------------------------------- #
# 正常轨迹生成
# --------------------------------------------------------------------------- #
def _generate_normal(rng: np.random.Generator, t_steps: int, n_dim: int,
                     noise_std: float) -> np.ndarray:
    t = np.arange(t_steps, dtype=float)
    x = np.empty((t_steps, n_dim), dtype=float)
    for c in range(n_dim):
        cycles = rng.uniform(1.0, 2.0)          # 每条轨迹的基频（周期数）
        amp = rng.uniform(0.6, 1.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        amp2 = rng.uniform(0.05, 0.2)
        cycles2 = cycles * rng.uniform(2.0, 3.0)
        phase2 = rng.uniform(0.0, 2.0 * np.pi)
        offset = rng.uniform(-0.5, 0.5)
        x[:, c] = (offset
                   + amp * np.sin(2.0 * np.pi * cycles * t / t_steps + phase)
                   + amp2 * np.sin(2.0 * np.pi * cycles2 * t / t_steps + phase2))
    if noise_std > 0:
        x += rng.normal(0.0, noise_std, size=x.shape)
    return x


def generate_normal_trajectory(seed: int, t_steps: int = 200, n_dim: int = 6,
                               noise_std: float = 0.02) -> np.ndarray:
    """确定性种子生成一条正常轨迹；同种子必然逐值相同。"""
    rng = np.random.default_rng(seed)
    return _generate_normal(rng, t_steps, n_dim, noise_std)


# --------------------------------------------------------------------------- #
# 异常注入器：每个返回 (注入后轨迹副本, 标注步集合)，不修改入参
# --------------------------------------------------------------------------- #
def _check_segment(start: int, length: int, t_steps: int) -> None:
    if start < 0 or length <= 0 or start + length > t_steps:
        raise ValueError(f"segment [{start},{start+length}) out of range for T={t_steps}")


def _channels(channels, n_dim: int) -> list[int]:
    if channels is None:
        return list(range(n_dim))
    cols = [int(c) for c in channels]
    if not cols or min(cols) < 0 or max(cols) >= n_dim:
        raise ValueError(f"bad channels {channels} for D={n_dim}")
    return cols


def inject_dropout_repeat(x, start, length, channels=None):
    """丢帧重复：[start, start+length) 全部通道重复前一帧的值。"""
    y = np.array(x, dtype=float, copy=True)
    _check_segment(start, length, y.shape[0])
    if start == 0:
        raise ValueError("dropout_repeat needs a previous frame at start=0 not allowed")
    cols = _channels(channels, y.shape[1])
    y[start:start + length, cols] = y[start - 1, cols]
    return y, set(range(start, start + length))


def inject_spike(x, start, amplitude, channel=0):
    """跳变尖峰：仅 start 一步、单个通道加 ``amplitude``（可正可负）。"""
    y = np.array(x, dtype=float, copy=True)
    _check_segment(start, 1, y.shape[0])
    cols = _channels([channel], y.shape[1])
    y[start, cols[0]] += float(amplitude)
    return y, {int(start)}


def inject_freeze(x, start, length, channels=None):
    """冻结段：选定通道在段内保持 start 时刻的值不变（全通道时形似丢帧）。"""
    y = np.array(x, dtype=float, copy=True)
    _check_segment(start, length, y.shape[0])
    cols = _channels(channels, y.shape[1])
    y[start:start + length, cols] = y[start, cols]
    return y, set(range(start, start + length))


def inject_noise(x, rng: np.random.Generator, start, length, sigma,
                 channels=None):
    """噪声注入：选定通道段内加 N(0, sigma) 高斯噪声。"""
    y = np.array(x, dtype=float, copy=True)
    _check_segment(start, length, y.shape[0])
    cols = _channels(channels, y.shape[1])
    y[np.ix_(range(start, start + length), cols)] += rng.normal(
        0.0, float(sigma), size=(length, len(cols)))
    return y, set(range(start, start + length))


def inject_drift(x, start, length, slope, channels=None):
    """漂移：选定通道自 start 起每步累加 ``slope``（标量或逐通道序列），
    段内为斜坡、段后保持最终偏移。标注仅覆盖斜坡段。"""
    y = np.array(x, dtype=float, copy=True)
    _check_segment(start, length, y.shape[0])
    cols = _channels(channels, y.shape[1])
    slopes = np.broadcast_to(np.asarray(slope, dtype=float), (len(cols),))
    ramp = np.minimum(np.arange(y.shape[0] - start, dtype=float) + 1.0, float(length))
    y[np.ix_(range(start, y.shape[0]), cols)] += ramp[:, None] * slopes[None, :]
    return y, set(range(start, start + length))


INJECTORS = {
    "dropout_repeat": inject_dropout_repeat,
    "spike": inject_spike,
    "freeze": inject_freeze,
    "noise": inject_noise,
    "drift": inject_drift,
}


def _random_injection(rng, x, anomaly_type):
    """在给定正常轨迹上按类型随机参数注入（start/长度/通道由 rng 决定）。"""
    t_steps, n_dim = x.shape
    if anomaly_type == "dropout_repeat":
        length = int(rng.integers(6, 15))
        start = int(rng.integers(20, t_steps - length - 20))
        return inject_dropout_repeat(x, start, length)
    if anomaly_type == "spike":
        start = int(rng.integers(20, t_steps - 20))
        amp = float(rng.uniform(0.8, 1.5) * rng.choice([-1.0, 1.0]))
        return inject_spike(x, start, amp, channel=int(rng.integers(0, n_dim)))
    if anomaly_type == "freeze":
        length = int(rng.integers(10, 26))
        start = int(rng.integers(20, t_steps - length - 20))
        cols = sorted(rng.choice(n_dim, size=2, replace=False).tolist())
        return inject_freeze(x, start, length, channels=cols)
    if anomaly_type == "noise":
        length = int(rng.integers(20, 41))
        start = int(rng.integers(20, t_steps - length - 20))
        cols = sorted(rng.choice(n_dim, size=2, replace=False).tolist())
        return inject_noise(x, rng, start, length,
                            float(rng.uniform(0.10, 0.18)), channels=cols)
    if anomaly_type == "drift":
        length = int(rng.integers(30, 61))
        start = int(rng.integers(20, t_steps - length - 20))
        cols = sorted(rng.choice(n_dim, size=2, replace=False).tolist())
        slopes = rng.uniform(0.09, 0.16, size=len(cols)) * rng.choice(
            [-1.0, 1.0], size=len(cols))
        return inject_drift(x, start, length, slopes, channels=cols)
    raise ValueError(f"unknown anomaly_type: {anomaly_type!r}")


def make_sample(seed: int, anomaly_type: str | None = None,
                t_steps: int = 200, n_dim: int = 6,
                noise_std: float = 0.02) -> dict:
    """一条带标注样本：正常轨迹（种子决定参数）+ 可选单类异常注入。

    返回 ``{"trajectory", "labels": set[int], "anomaly_type": str|None}``；
    ``anomaly_type=None`` 时为纯正常样本（labels 为空集）。
    """
    rng = np.random.default_rng(seed)
    x = _generate_normal(rng, t_steps, n_dim, noise_std)
    if anomaly_type is None:
        return {"trajectory": x, "labels": set(), "anomaly_type": None}
    y, labels = _random_injection(rng, x, anomaly_type)
    return {"trajectory": y, "labels": labels, "anomaly_type": anomaly_type}


# --------------------------------------------------------------------------- #
# 规则基线检测器
# --------------------------------------------------------------------------- #
def detect_anomalies(x, threshold: float = DEFAULT_THRESHOLD, window: int = 15,
                     noise_factor: float = 1.2, drift_factor: float = 0.5,
                     freeze_min_run: int = 3, zero_eps: float = 1e-9) -> set[int]:
    """逐通道规则检测，返回被标记的步下标集合。

    规则（阈值均由 ``threshold`` 缩放，越大越严、标记越少）：
    - 跳变：|一阶差分| > threshold
    - 噪声：|二阶差分| > noise_factor * threshold（平滑正弦二阶差分近于 0，
      高频噪声会显著抬高）
    - 漂移：窗口内有符号一阶差分均值绝对值 > drift_factor * threshold
    - 冻结/丢帧：|一阶差分| < zero_eps 的连续段长度 >= freeze_min_run
      （与 threshold 无关；正常轨迹带连续噪声差分恒不为 0）
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 3:
        raise ValueError(f"expected (T,D) with T>=3, got shape {arr.shape}")
    t_steps = arr.shape[0]
    flagged: set[int] = set()
    d1 = np.diff(arr, axis=0)                       # d1[i] 对应步 i+1
    # 跳变
    hit = np.where(np.max(np.abs(d1), axis=1) > threshold)[0]
    flagged.update((hit + 1).tolist())
    # 噪声（二阶差分 d2[j] 对应步 j+2）
    d2 = np.diff(arr, n=2, axis=0)
    hit = np.where(np.max(np.abs(d2), axis=1) > noise_factor * threshold)[0]
    flagged.update((hit + 2).tolist())
    # 漂移（滑动有符号均值差分，只用满窗位置）
    if window >= 2 and len(d1) >= window:
        csum = np.vstack([np.zeros((1, d1.shape[1])), np.cumsum(d1, axis=0)])
        means = (csum[window:] - csum[:-window]) / window   # means[i] 结束于 d1[i+window-1]
        hit = np.where(np.max(np.abs(means), axis=1) > drift_factor * threshold)[0]
        flagged.update((hit + window).tolist())     # 步 = d1 下标(window-1)+1 + hit
    # 冻结/丢帧（零差分连段，逐通道；连段达长后回填整段已出现的步）
    zero = np.abs(d1) < zero_eps
    for c in range(arr.shape[1]):
        col = zero[:, c]
        run_start = None
        for i, is_zero in enumerate(col):
            if is_zero:
                if run_start is None:
                    run_start = i
                if i - run_start + 1 >= freeze_min_run:
                    flagged.update(range(run_start + 1, i + 2))
            else:
                run_start = None
    return {int(s) for s in flagged if 0 <= s < t_steps}


# --------------------------------------------------------------------------- #
# 评测：检出率 / 误删率 / 阈值扫
# --------------------------------------------------------------------------- #
def pooled_rates(samples_with_flags) -> tuple[float, float]:
    """samples_with_flags：[(labels, flagged, T), ...]，池化算检出率与误删率。

    检出率 = 标注异常步中被标记占比；误删率 = 未标注步中被标记占比
    （含正常样本全部步与异常样本的干净步）。无标注步时检出率记 0.0。
    """
    lab_hit = lab_total = neg_hit = neg_total = 0
    for labels, flagged, t_steps in samples_with_flags:
        lab_hit += len(set(labels) & set(flagged))
        lab_total += len(labels)
        neg_hit += len(set(flagged) - set(labels))
        neg_total += t_steps - len(labels)
    det = lab_hit / lab_total if lab_total else 0.0
    fpr = neg_hit / neg_total if neg_total else 0.0
    return det, fpr


def _run_detection(samples, detector_kwargs):
    return [(s["labels"], detect_anomalies(s["trajectory"], **detector_kwargs),
             s["trajectory"].shape[0]) for s in samples]


def evaluate_samples(samples, **detector_kwargs) -> dict:
    """对带标注样本集算整体与分类型检出率、整体误删率（池化）。"""
    runs = _run_detection(samples, detector_kwargs)
    det, fpr = pooled_rates(runs)
    per_type: dict[str, dict] = {}
    for s, (labels, flagged, _t) in zip(samples, runs):
        kind = s["anomaly_type"] or "normal"
        slot = per_type.setdefault(kind, {"n_samples": 0, "labeled_steps": 0,
                                          "detected_steps": 0})
        slot["n_samples"] += 1
        slot["labeled_steps"] += len(labels)
        slot["detected_steps"] += len(set(labels) & set(flagged))
    for slot in per_type.values():
        slot["detection_rate"] = (slot["detected_steps"] / slot["labeled_steps"]
                                  if slot["labeled_steps"] else None)
    return {"n_samples": len(samples), "detection_rate": det,
            "false_positive_rate": fpr, "per_type": per_type}


def threshold_sweep(samples, thresholds, **detector_kwargs) -> list[dict]:
    """阈值扫：每阈值报检出率与误删率（ROC 取舍点表）。"""
    rows = []
    for thr in thresholds:
        kw = dict(detector_kwargs)
        kw["threshold"] = float(thr)
        det, fpr = pooled_rates(_run_detection(samples, kw))
        rows.append({"threshold": float(thr), "detection_rate": det,
                     "false_positive_rate": fpr})
    return rows
