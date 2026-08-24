"""pd_env.py — 囚徒困境博弈规则与 payoff 矩阵.

经典 Axelrod payoff (T=5, R=3, P=1, S=0) 归一化到 [0, 1]:
    T = 1.0  (我 D 对手 C)
    R = 0.7  (互 C)
    P = 0.3  (互 D)
    S = 0.0  (我 C 对手 D)
满足 2R > T+S = 1.0 ✓ (保证合作有意义的 IPD 设定).

历史表示: List[Tuple[str, str]] -- 每步 (me, opp).
"""
from __future__ import annotations

from typing import List, Tuple

# ----- Payoff 矩阵 (Axelrod 归一化) -----
PAYOFF_MATRIX: dict[tuple[str, str], tuple[float, float]] = {
    ("C", "C"): (0.7, 0.7),  # 互合作 → (R, R)
    ("D", "D"): (0.3, 0.3),  # 互背叛 → (P, P)
    ("C", "D"): (0.0, 1.0),  # 我 C 对手 D → (S, T) 我是冤大头
    ("D", "C"): (1.0, 0.0),  # 我 D 对手 C → (T, S) 我占便宜
}

# ----- 常量 -----
ACTIONS = ("C", "D")  # C=cooperate, D=defect

# 课程式 episode 长度混合（用户决策：5/20/50 混合）
EPISODE_MIX: list[tuple[int, float]] = [
    (5, 0.20),    # 短局：训练早期观测，agent 学习快速识别对手
    (20, 0.60),   # 中局：标准 Axelrod 设定
    (50, 0.20),   # 长局：观察策略稳定性
]


def payoff(me: str, opp: str) -> tuple[float, float]:
    """返回 (my_payoff, opp_payoff)."""
    if (me, opp) not in PAYOFF_MATRIX:
        raise ValueError(f"非法动作组合: ({me!r}, {opp!r})")
    return PAYOFF_MATRIX[(me, opp)]


def my_payoff(me: str, opp: str) -> float:
    """只取我方 payoff."""
    return PAYOFF_MATRIX[(me, opp)][0]


class PDGame:
    """一局多轮 PD 对局.

    history:  List[Tuple[str, str]]  按时间顺序追加 (me, opp).
    """

    def __init__(self, opponent, episode_length: int = 20):
        self.opponent = opponent
        self.L = episode_length
        self.history: list[tuple[str, str]] = []

    def reset(self) -> None:
        self.history = []

    def step(self, my_action: str) -> tuple[str, float, bool]:
        """推进一步.

        Returns:
            opp_action: 对手本步动作
            my_payoff:  我方本步 payoff
            done:       是否到达 episode 末
        """
        if my_action not in ACTIONS:
            raise ValueError(f"非法动作: {my_action!r}")
        opp_action = self.opponent.act(self.history, my_id=1)
        self.history.append((my_action, opp_action))
        me_pay, _ = payoff(my_action, opp_action)
        return opp_action, me_pay, len(self.history) >= self.L

    @property
    def my_actions(self) -> list[str]:
        """我方历史动作序列."""
        return [m for m, _ in self.history]

    @property
    def opp_actions(self) -> list[str]:
        """对手历史动作序列."""
        return [o for _, o in self.history]

    @property
    def last_opp(self) -> str | None:
        """对手上一步动作（第一步为 None）."""
        return self.history[-1][1] if self.history else None


__all__ = [
    "PAYOFF_MATRIX",
    "ACTIONS",
    "EPISODE_MIX",
    "payoff",
    "my_payoff",
    "PDGame",
]