"""compare_pd_results.py — 5 张博弈论可视化图.

产出 (outputs/figures/):
    1. pd_train_curves.png      -- 训练曲线 (3 reward + frac_reward_zero_std + entropy)
    2. pd_nash_convergence.png  -- Nash 距离随训练步演化 (需要训练日志 checkpoint)
    3. pd_coop_rate_evolution.png  -- 合作率 vs 训练步
    4. pd_response_heatmap.png  -- 2×2 响应矩阵 heatmap (基线 vs 训练后)
    5. pd_strategy_4d.png       -- memory-1 π̂ 4 维柱状对比

Usage:
    python compare_pd_results.py
    python compare_pd_results.py --tag v1
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# 尝试设置中文字体支持（按优先级尝试）
try:
    # 优先使用支持中文的开源字体
    chinese_fonts = ['Noto Sans CJK SC', 'WenQuanYi Zen Hei', 'Source Han Sans SC',
                      'SimHei', 'Microsoft YaHei', 'PingFang SC', 'Hiragino Sans GB']
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    chosen_font = None
    for font_name in chinese_fonts:
        if font_name in available_fonts:
            chosen_font = font_name
            break

    if chosen_font:
        plt.rcParams['font.sans-serif'] = [chosen_font, 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    else:
        # 如果系统中没有中文字体，使用英文标签避免方块乱码
        plt.rcParams['font.family'] = 'DejaVu Sans'
except Exception:
    plt.rcParams['font.family'] = 'DejaVu Sans'


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"


# ===== 工具函数 =====

def _extract_reward_curve(log_history: list, reward_name: str) -> tuple[list, list]:
    """从 trainer.state.log_history 提取 (steps, values).

    TRL 自动记录键: rewards/<funcname>/mean
    """
    steps, vals = [], []
    for entry in log_history:
        if "step" not in entry:
            continue
        key = f"rewards/{reward_name}/mean"
        if key in entry:
            steps.append(entry["step"])
            vals.append(entry[key])
    return steps, vals


def _smooth(y: list, window: int = 5) -> list:
    """简单滑动平均平滑."""
    if len(y) < window:
        return y
    smoothed = []
    for i in range(len(y)):
        start = max(0, i - window // 2)
        end = min(len(y), i + window // 2 + 1)
        smoothed.append(sum(y[start:end]) / (end - start))
    return smoothed


# ===== 图 1: 训练曲线 =====

def plot_train_curves(train_log: dict, fig_path: Path):
    """3 个 reward_func 均值 + frac_reward_zero_std + entropy 的训练曲线."""
    log_history = train_log if isinstance(train_log, list) else train_log

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("GRPO Training Curves (Two-Agent Prisoner's Dilemma)", fontsize=14)

    reward_names = ["reward_payoff", "reward_format", "reward_anti_overcoop"]
    for i, name in enumerate(reward_names):
        ax = axes[0, i]
        steps, vals = _extract_reward_curve(log_history, name)
        if steps:
            ax.plot(steps, _smooth(vals, window=3), label=f"{name} (smoothed)")
            ax.plot(steps, vals, alpha=0.3, label=f"{name} (raw)")
        ax.set_title(name)
        ax.set_xlabel("step")
        ax.set_ylabel("reward")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # 第 4 行: frac_reward_zero_std + entropy + completion_length
    for i, key in enumerate(["frac_reward_zero_std", "entropy", "completions/mean_length"]):
        ax = axes[1, i]
        steps, vals = [], []
        for e in log_history:
            if key in e and "step" in e:
                steps.append(e["step"])
                vals.append(e[key])
        if steps:
            ax.plot(steps, _smooth(vals, window=3))
        ax.set_title(key)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {fig_path.name}")


# ===== 图 2: Nash 距离演化 =====

def plot_nash_convergence(
    train_log: list,
    baseline_l2: float,
    post_l2: float,
    fig_path: Path,
):
    """Nash 距离随训练步演化.

    因为 Nash 距离是 eval 时计算, 我们用训练日志中的 reward_payoff
    与 Nash 期望的 0.3 (互 D) 做对比 (粗略近似, 标注基线/后训评估点).
    """
    # 从 reward_payoff 推导: payoff ∈ [0,1]; Nash=(D,D) 时 payoff=0.3
    # agent 朝 Nash 收敛 → payoff 趋近 0.3
    # 所以 Nash 距离 ≈ |payoff - 0.3| / 0.7 (近似)
    steps, vals = _extract_reward_curve(train_log, "reward_payoff")
    if steps:
        approx_nash_dist = [abs(v - 0.3) / 0.7 for v in vals]
    else:
        approx_nash_dist = []
        steps = []

    fig, ax = plt.subplots(figsize=(8, 5))

    if steps:
        ax.plot(steps, _smooth(approx_nash_dist, window=5),
                label="Approx Nash Dist (|payoff - 0.3| / 0.7)", alpha=0.8)

    # 标注基线和训练后真实 L2
    ax.axhline(baseline_l2, color="blue", linestyle="--",
               label=f"Baseline L2(Nash) = {baseline_l2:.3f}")
    ax.axhline(post_l2, color="red", linestyle="--",
               label=f"Post-train L2(Nash) = {post_l2:.3f}")

    ax.set_title("Nash Distance Convergence (Approx + Real Eval Points)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Distance")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {fig_path.name}")


# ===== 图 3: 合作率演化 =====

def plot_coop_rate_evolution(
    baseline_report: dict,
    post_report: dict,
    fig_path: Path,
):
    """基线 vs 训练后, 按对手分组的合作率对比."""
    base_by_opp = baseline_report.get("by_opponent", {})
    post_by_opp = post_report.get("by_opponent", {})

    if not base_by_opp or not post_by_opp:
        print(f"  [WARN] {fig_path.name}: by_opponent data missing, skipping")
        return

    names = sorted(set(base_by_opp.keys()) | set(post_by_opp.keys()))
    base_coops = [base_by_opp.get(n, {}).get("cooperation_rate", 0) for n in names]
    post_coops = [post_by_opp.get(n, {}).get("cooperation_rate", 0) for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, base_coops, width, label="Baseline", color="steelblue", alpha=0.8)
    ax.bar(x + width / 2, post_coops, width, label="Post-train", color="indianred", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Cooperation Rate")
    ax.set_title("Cooperation Rate per Opponent: Baseline vs Post-train")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(1, color="black", linewidth=0.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for i, (b, p) in enumerate(zip(base_coops, post_coops)):
        ax.text(i - width / 2, b + 0.02, f"{b:.0%}", ha="center", fontsize=8)
        ax.text(i + width / 2, p + 0.02, f"{p:.0%}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {fig_path.name}")


# ===== 图 4: 响应矩阵 heatmap =====

def plot_response_heatmap(
    baseline_pi: dict,
    post_pi: dict,
    fig_path: Path,
):
    """2×2 响应矩阵: 行=对手上一步, 列=我本步."""
    labels = ["C", "D"]
    matrix_base = np.array([
        [baseline_pi["pCC"], baseline_pi["pCD"]],
        [baseline_pi["pDC"], baseline_pi["pDD"]],
    ])
    matrix_post = np.array([
        [post_pi["pCC"], post_pi["pCD"]],
        [post_pi["pDC"], post_pi["pDD"]],
    ])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, mat, title in [(axes[0], matrix_base, "Baseline"),
                            (axes[1], matrix_post, "Post-train")]:
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(labels)
        ax.set_xlabel("My Action")
        ax.set_ylabel("Opponent Last Action")
        ax.set_title(f"{title}\nP(my action | opp last action)")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color="black" if mat[i, j] > 0.5 else "white", fontsize=12)

        # Nash 标注
        ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False,
                                     edgecolor="blue", linewidth=3))

    fig.suptitle("Memory-1 Response Matrix (Blue Box = Nash (D,D) Cell)", fontsize=12)
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {fig_path.name}")


# ===== 图 5: memory-1 4 维柱状 =====

def plot_strategy_4d(
    baseline_pi: dict,
    post_pi: dict,
    fig_path: Path,
):
    """Memory-1 π̂ 4 维柱状对比: 基线 vs 训练后 vs Nash."""
    keys = ["pCC", "pCD", "pDC", "pDD"]
    labels = ["pCC\n(opp C->me C)", "pCD\n(opp C->me D)",
              "pDC\n(opp D->me C)", "pDD\n(opp D->me D)"]
    base_vals = [baseline_pi[k] for k in keys]
    post_vals = [post_pi[k] for k in keys]
    nash_vals = [0, 0, 0, 1]  # Nash=(D,D)

    x = np.arange(len(keys))
    width = 0.27

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, base_vals, width, label="Baseline", color="steelblue", alpha=0.8)
    ax.bar(x, post_vals, width, label="Post-train", color="indianred", alpha=0.8)
    ax.bar(x + width, nash_vals, width, label="Nash", color="green", alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Probability")
    ax.set_title("Memory-1 Policy Comparison (pi_hat vs Nash)")
    ax.set_ylim(0, 1.05)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axhline(1, color="black", linewidth=0.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for i, (b, p) in enumerate(zip(base_vals, post_vals)):
        ax.text(i - width, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
        ax.text(i, p + 0.02, f"{p:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {fig_path.name}")


# ===== 主入口 =====

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"Generating visualization figures (tag={args.tag or '(none)'})")
    print("=" * 70)

    # ----- 加载报告 -----
    baseline_path = OUT_DIR / "baseline.json"
    post_path = OUT_DIR / f"post_train{suffix}.json"
    log_path = OUT_DIR / f"train_log{suffix}.json"

    train_log = []
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            train_log = json.load(f)
        print(f"  Loaded training log: {log_path} ({len(train_log)} entries)")
    else:
        print(f"  [WARN] Training log not found: {log_path}")

    baseline_report = {}
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline_report = json.load(f)
        print(f"  Loaded baseline: {baseline_path}")
    else:
        print(f"  [WARN] Baseline report not found: {baseline_path}")

    post_report = {}
    if post_path.exists():
        with open(post_path, "r", encoding="utf-8") as f:
            post_report = json.load(f)
        print(f"  Loaded post-train: {post_path}")
    else:
        print(f"  [WARN] Post-train report not found: {post_path}")

    print()

    # ----- 5 张图 -----
    if train_log:
        plot_train_curves(train_log, FIG_DIR / "pd_train_curves.png")
    else:
        print("  [WARN] Training log missing, skipping pd_train_curves.png")

    baseline_l2 = baseline_report.get("global", {}).get("nash_distance_l2", 0)
    post_l2 = post_report.get("global", {}).get("nash_distance_l2", 0)

    if train_log:
        plot_nash_convergence(train_log, baseline_l2, post_l2,
                               FIG_DIR / "pd_nash_convergence.png")
    else:
        print("  [WARN] Training log missing, skipping pd_nash_convergence.png")

    if baseline_report and post_report:
        plot_coop_rate_evolution(baseline_report, post_report,
                                  FIG_DIR / "pd_coop_rate_evolution.png")
        base_pi = baseline_report.get("global", {}).get("memory1_pi", {})
        post_pi = post_report.get("global", {}).get("memory1_pi", {})
        if base_pi and post_pi:
            plot_response_heatmap(base_pi, post_pi, FIG_DIR / "pd_response_heatmap.png")
            plot_strategy_4d(base_pi, post_pi, FIG_DIR / "pd_strategy_4d.png")
        else:
            print("  [WARN] memory1_pi data missing, skipping response_heatmap / strategy_4d")
    else:
        print("  [WARN] Baseline or post-train report missing, skipping dependent figures")

    print()
    print(f"All figures generated: {FIG_DIR}")


if __name__ == "__main__":
    main()