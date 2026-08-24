"""pd_opponents.py — 经典 PD 对手策略池.

所有策略类实现统一接口:
    act(history: List[Tuple[str, str]], my_id: int) -> str

history 中元素是 (player0_action, player1_action) 元组.
my_id 表示"我在 history 里是 0 还是 1"，但因为 PD 对称，可忽略.

关键正确性: 同 episode 必须复用同一对手实例 (GrimTrigger 有状态).
奖励函数 (pd_reward.py) 通过 opp_seed 重建同种子实例.
"""
from __future__ import annotations

import random
from typing import Optional

from pd_env import ACTIONS


class PDOpponent:
    """所有对手的基类. 子类实现 act()."""

    name: str = "Base"

    def act(self, history: list[tuple[str, str]], my_id: int) -> str:
        raise NotImplementedError

    def reset(self) -> None:
        """重置对手内部状态. 默认无状态."""
        pass


# ----- 简单无状态对手 -----

class AllC(PDOpponent):
    """永远合作. 命名: Always Cooperate."""

    name = "AllC"

    def act(self, history, my_id):
        return "C"


class AllD(PDOpponent):
    """永远背叛. 命名: Always Defect."""

    name = "AllD"

    def act(self, history, my_id):
        return "D"


class TitForTat(PDOpponent):
    """第一步合作, 之后模仿对手上一步. Axelrod 锦标赛冠军."""

    name = "TFT"

    def act(self, history, my_id):
        if not history:
            return "C"
        # 模仿对手上一步; my_id=1 时对手是 player0, 反之亦然
        opp_prev = history[-1][1 - my_id]
        return opp_prev


class RandomOp(PDOpponent):
    """以概率 p_c 选 C, 否则 D."""

    name = "Random"

    def __init__(self, p_c: float = 0.5, seed: int = 0):
        self.p_c = p_c
        self.rng = random.Random(seed)

    def act(self, history, my_id):
        return "C" if self.rng.random() < self.p_c else "D"


# ----- 有状态对手 -----

class GrimTrigger(PDOpponent):
    """一旦对手(我)背叛过, 永远 D. 命名: 触发即终结."""

    name = "Grim"

    def __init__(self):
        self._triggered = False

    def act(self, history, my_id):
        if self._triggered:
            return "D"
        # 检查历史里对手是否背叛过
        # history[i] = (player_0_action, player_1_action)
        # my_id 表示"我是 player_0 还是 player_1"
        # 对手的动作 = history[i][1 - my_id]
        for step in history:
            opp_action = step[1 - my_id]
            if opp_action == "D":
                self._triggered = True
                return "D"
        return "C"

    def reset(self):
        self._triggered = False


class Pavlov(PDOpponent):
    """Win-Stay-Lose-Shift. 上一步互 C 或互 D → 重复; 上一步吃亏 → 切换."""

    name = "Pavlov"

    def __init__(self):
        self._last_my: Optional[str] = None
        self._last_opp: Optional[str] = None

    def act(self, history, my_id):
        if not history:
            return "C"
        # history[-1] = (player_0, player_1); my_id 表示我方是哪个
        my_prev = history[-1][my_id]
        opp_prev = history[-1][1 - my_id]
        # win-stay: 互 C 或 互 D (我方拿到了 R 或 P, 不亏)
        # lose-shift: 我方拿到 S (我C他D) → 切换; 我D他C (T) 也算 shift (因为我暴露了)
        # 经典 Pavlov 定义: 拿到 T 或 R (win) → stay; 拿到 S 或 P (lose) → shift
        if (my_prev, opp_prev) in [("C", "C"), ("D", "C")]:
            # 互 C → stay; 我 D 他 C (T) → stay (双赢)
            return my_prev
        return "D" if my_prev == "C" else "C"  # shift

    def reset(self):
        self._last_my = None
        self._last_opp = None


# ----- 对手池与配比 -----

OPPONENT_REGISTRY: dict[str, type[PDOpponent]] = {
    "AllC": AllC,
    "AllD": AllD,
    "TFT": TitForTat,
    "Random": RandomOp,
    "Grim": GrimTrigger,
    "Pavlov": Pavlov,
}

# 训练对手混合（用户决策：50% AllD 防过度合作，25% TFT 博弈论标杆）
OPPONENT_MIX: list[tuple[str, float]] = [
    ("AllD", 0.50),    # 主力：防止 LLM 默认过度合作
    ("TFT",  0.25),    # 博弈论标杆
    ("AllC", 0.15),    # 防止"无条件 D"的极端反社会
    ("Grim", 0.08),    # 严厉对手，教会合作有累积价值
    ("Random", 0.02),  # 噪声注入，防 overfit
]


def make_opponent(name: str, seed: int) -> PDOpponent:
    """工厂函数: 按名字和种子创建对手实例."""
    cls = OPPONENT_REGISTRY[name]
    if cls is RandomOp:
        return cls(p_c=0.5, seed=seed)
    if cls is GrimTrigger:
        return cls()
    if cls is Pavlov:
        return cls()
    # AllC, AllD, TFT 无状态
    return cls()


def sample_opponent(rng: random.Random) -> tuple[PDOpponent, int, str]:
    """按 OPPONENT_MIX 比例采样一个对手.

    Returns:
        (opponent_instance, seed, name)
    """
    r = rng.random()
    acc = 0.0
    for name, p in OPPONENT_MIX:
        acc += p
        if r <= acc:
            seed = rng.randint(0, 2**30 - 1)
            return make_opponent(name, seed), seed, name
    # fallback (浮点累加边界)
    seed = rng.randint(0, 2**30 - 1)
    return make_opponent("AllD", seed), seed, "AllD"


__all__ = [
    "PDOpponent",
    "AllC", "AllD", "TitForTat", "RandomOp", "GrimTrigger", "Pavlov",
    "OPPONENT_REGISTRY", "OPPONENT_MIX",
    "make_opponent", "sample_opponent",
]