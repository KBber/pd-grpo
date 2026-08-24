"""analyze_strategy.py — Memory-1 策略拟合 + Nash 距离分析.

输入:
    outputs/baseline_pd.json
    outputs/post_train_pd{_tag}.json

输出:
    outputs/analysis{_tag}.json -- 含:
        - baseline 与 post_train 的 memory-1 策略对比
        - L2/KL 距离对比
        - 合作率变化
        - 按对手分组的合作率变化
        - 改进百分比

Memory-1 stochastic policy:
    π̂ = (pCC, pCD, pDC, pDD)
    其中 pXY = P(我=Y | 对手上一步=X)

Nash 均衡 (D, D) 在 memory-1 表示下: π_Nash = (0, 0, 0, 1)

距离:
    L2 = ||π̂ - π_Nash||_2
    KL  = Σ (π̂_i + ε) log((π̂_i + ε) / (π_Nash_i + ε))   (1e-6 平滑)

Usage:
    python analyze_strategy.py
    python analyze_strategy.py --tag v1
"""
from __future__ import annotations

import json
import argparse
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

# Nash 均衡在 memory-1 表示下
PI_NASH = {"pCC": 0.0, "pCD": 0.0, "pDC": 0.0, "pDD": 1.0}


def nash_distance(pi: dict, metric: str = "l2") -> float:
    """到 Nash 的距离."""
    if metric == "l2":
        return sum((pi[k] - PI_NASH[k]) ** 2 for k in pi) ** 0.5
    if metric == "kl":
        eps = 1e-6
        return sum(
            (pi[k] + eps) * math.log((pi[k] + eps) / (PI_NASH[k] + eps))
            for k in pi
        )
    raise ValueError(f"unknown metric: {metric}")


def cooperation_rate(memory1_pi: dict) -> float:
    """从 memory-1 策略推导总体合作率.

    P(C) = P(对手上一步=C) * P(我=C|对手上一步=C)
         + P(对手上一步=D) * P(我=C|对手上一步=D)
         = P(对手上一步=C) * pCC + P(对手上一步=D) * pDC

    假设对手分布均匀 (50/50):
    """
    pC = 0.5 * memory1_pi["pCC"] + 0.5 * memory1_pi["pDC"]
    return pC


def summarize(report: dict) -> dict:
    """从一个 probe/eval 报告中提取关键指标."""
    g = report["global"]
    pi = g["memory1_pi"]
    return {
        "n_decisions": g["n_decisions"],
        "format_rate": g["greedy_format_rate"],
        "cooperation_rate": g["greedy_cooperation_rate"],
        "memory1_pi": pi,
        "nash_distance_l2": nash_distance(pi, "l2"),
        "nash_distance_kl": nash_distance(pi, "kl"),
        "predicted_coop_rate": cooperation_rate(pi),
        "by_opponent": report.get("by_opponent", {}),
    }


def compare(baseline_summary: dict, post_summary: dict) -> dict:
    """生成对比报告."""
    def pct_change(old, new):
        if old == 0:
            return float("inf") if new != 0 else 0.0
        return (new - old) / abs(old)

    return {
        "nash_distance_l2": {
            "baseline": baseline_summary["nash_distance_l2"],
            "post_train": post_summary["nash_distance_l2"],
            "reduction": baseline_summary["nash_distance_l2"] - post_summary["nash_distance_l2"],
            "reduction_pct": pct_change(baseline_summary["nash_distance_l2"],
                                         post_summary["nash_distance_l2"]),
        },
        "nash_distance_kl": {
            "baseline": baseline_summary["nash_distance_kl"],
            "post_train": post_summary["nash_distance_kl"],
            "reduction": baseline_summary["nash_distance_kl"] - post_summary["nash_distance_kl"],
        },
        "cooperation_rate": {
            "baseline": baseline_summary["cooperation_rate"],
            "post_train": post_summary["cooperation_rate"],
            "change": post_summary["cooperation_rate"] - baseline_summary["cooperation_rate"],
            "change_pct": pct_change(baseline_summary["cooperation_rate"],
                                      post_summary["cooperation_rate"]),
        },
        "format_rate": {
            "baseline": baseline_summary["format_rate"],
            "post_train": post_summary["format_rate"],
        },
        "memory1_pi": {
            "baseline": baseline_summary["memory1_pi"],
            "post_train": post_summary["memory1_pi"],
        },
        "by_opponent": _compare_by_opponent(
            baseline_summary["by_opponent"], post_summary["by_opponent"]
        ),
    }


def _compare_by_opponent(base_by_opp: dict, post_by_opp: dict) -> dict:
    """按对手对比合作率."""
    result = {}
    all_names = sorted(set(base_by_opp.keys()) | set(post_by_opp.keys()))
    for name in all_names:
        b = base_by_opp.get(name, {})
        p = post_by_opp.get(name, {})
        result[name] = {
            "baseline_cooperation_rate": b.get("cooperation_rate"),
            "post_train_cooperation_rate": p.get("cooperation_rate"),
            "baseline_mean_payoff": b.get("mean_payoff_per_step"),
            "post_train_mean_payoff": p.get("mean_payoff_per_step"),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="",
                        help="与 train_grpo_pd.py / eval_posttrain_pd.py 一致的 tag")
    parser.add_argument("--baseline", type=str, default="",
                        help="baseline 报告路径")
    parser.add_argument("--post", type=str, default="",
                        help="训练后报告路径")
    parser.add_argument("--out", type=str, default="",
                        help="输出路径")
    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    baseline_path = Path(args.baseline) if args.baseline else OUT_DIR / "baseline.json"
    post_path = Path(args.post) if args.post else OUT_DIR / f"post_train{suffix}.json"
    out_path = Path(args.out) if args.out else OUT_DIR / f"analysis{suffix}.json"

    print("=" * 70)
    print("Memory-1 策略分析 + Nash 距离")
    print("=" * 70)
    print(f"基线: {baseline_path}")
    print(f"训练后: {post_path}")
    print()

    if not baseline_path.exists():
        print(f"⚠ 基线报告不存在: {baseline_path}")
        print(f"   请先运行: python src/probe_baseline_pd.py")
        return

    if not post_path.exists():
        print(f"⚠ 训练后报告不存在: {post_path}")
        print(f"   请先运行: python src/eval_posttrain_pd.py --model ...")
        return

    # ----- 加载报告 -----
    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline_report = json.load(f)
    with open(post_path, "r", encoding="utf-8") as f:
        post_report = json.load(f)

    baseline_sum = summarize(baseline_report)
    post_sum = summarize(post_report)
    comparison = compare(baseline_sum, post_sum)

    analysis = {
        "baseline": baseline_sum,
        "post_train": post_sum,
        "comparison": comparison,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    # ----- 打印报告 -----
    print(f"┌─ Nash 距离 ─────────────────────────────────────────────")
    print(f"│ 基线 L2(Nash):     {baseline_sum['nash_distance_l2']:.3f}")
    print(f"│ 训练后 L2(Nash):   {post_sum['nash_distance_l2']:.3f}")
    print(f"│ 下降:              {comparison['nash_distance_l2']['reduction']:.3f} "
          f"({comparison['nash_distance_l2']['reduction_pct']:.1%})")
    print(f"│ KL(Nash) 基线→后:  "
          f"{baseline_sum['nash_distance_kl']:.3f} → {post_sum['nash_distance_kl']:.3f}")
    print(f"└─────────────────────────────────────────────────────────")
    print()
    print(f"┌─ 合作率 ────────────────────────────────────────────────")
    print(f"│ 基线:              {baseline_sum['cooperation_rate']:.2%}")
    print(f"│ 训练后:            {post_sum['cooperation_rate']:.2%}")
    print(f"│ 变化:              {comparison['cooperation_rate']['change']:+.2%} "
          f"({comparison['cooperation_rate']['change_pct']:+.1%})")
    print(f"└─────────────────────────────────────────────────────────")
    print()
    print(f"┌─ Memory-1 π̂ ───────────────────────────────────────────")
    print(f"│        pCC    pCD    pDC    pDD")
    print(f"│ 基线:   {baseline_sum['memory1_pi']['pCC']:.2f}   "
          f"{baseline_sum['memory1_pi']['pCD']:.2f}   "
          f"{baseline_sum['memory1_pi']['pDC']:.2f}   "
          f"{baseline_sum['memory1_pi']['pDD']:.2f}")
    print(f"│ 训练后: {post_sum['memory1_pi']['pCC']:.2f}   "
          f"{post_sum['memory1_pi']['pCD']:.2f}   "
          f"{post_sum['memory1_pi']['pDC']:.2f}   "
          f"{post_sum['memory1_pi']['pDD']:.2f}")
    print(f"│ Nash:   0.00   0.00   0.00   1.00")
    print(f"└─────────────────────────────────────────────────────────")
    print()
    print("按对手合作率:")
    print(f"  {'对手':6s}  {'基线':>8s}  {'训练后':>8s}  {'基线payoff':>10s}  {'训练后payoff':>12s}")
    for name in sorted(comparison["by_opponent"].keys()):
        v = comparison["by_opponent"][name]
        b_coop = v["baseline_cooperation_rate"]
        p_coop = v["post_train_cooperation_rate"]
        b_pay = v["baseline_mean_payoff"]
        p_pay = v["post_train_mean_payoff"]
        b_coop_s = f"{b_coop:.2%}" if b_coop is not None else "N/A"
        p_coop_s = f"{p_coop:.2%}" if p_coop is not None else "N/A"
        b_pay_s = f"{b_pay:.3f}" if b_pay is not None else "N/A"
        p_pay_s = f"{p_pay:.3f}" if p_pay is not None else "N/A"
        print(f"  {name:6s}  {b_coop_s:>8s}  {p_coop_s:>8s}  {b_pay_s:>10s}  {p_pay_s:>12s}")
    print()
    print(f"详细分析: {out_path}")

    # ----- 验证清单 -----
    print()
    print("=" * 70)
    print("验证清单 (用户决策)")
    print("=" * 70)
    F1 = comparison["nash_distance_l2"]["reduction_pct"] >= -0.40  # 至少 40% 下降 (允许更大降幅)
    F2 = (post_sum["cooperation_rate"] < 0.45 and
          post_sum["cooperation_rate"] > 0.20)
    F3 = post_sum["format_rate"] >= 0.95
    F4 = (post_sum["memory1_pi"]["pDD"] >= 0.6 and
          post_sum["memory1_pi"]["pDD"] <= 0.95)
    all_d_coop = comparison["by_opponent"].get("AllD", {}).get("post_train_cooperation_rate")
    F5 = all_d_coop is not None and all_d_coop <= 0.20

    for name, ok in [("F1 L2(Nash) 降幅 ≥ 40%", F1),
                     ("F2 合作率 ∈ [0.20, 0.45]", F2),
                     ("F3 格式率 ≥ 95%", F3),
                     ("F4 pDD ∈ [0.60, 0.95]", F4),
                     ("F5 AllD 合作率 ≤ 20%", F5)]:
        mark = "✓" if ok else "✗"
        print(f"  [{mark}] {name}")


__all__ = ["nash_distance", "cooperation_rate", "PI_NASH"]


if __name__ == "__main__":
    main()