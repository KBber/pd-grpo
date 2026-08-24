"""pd_reward.py — 3 个 reward_func (TRL 自动记录 rewards/<name>/mean).

用户决策: 仅 payoff + format + 反过度合作 (无 TFT shaping, 无对手识别).

签名约定:
    def reward_xxx(completions, history, opp_seed, opp_name, episode_length, **kwargs):
        # completions[i] 是第 i 个 chat completion (List[Dict])
        # 其他参数是 dataset 列名 (TRL 自动注入)
        # 必须返回 List[float], 长度 == len(completions)

关键正确性:
    1. reward_payoff 必须用 opp_seed 重建对手实例, 同 episode 必须复用同一实例.
    2. 对手反应要用 agent 真实动作 + 重建对手重新计算 (不用 dataset 占位).
"""
from __future__ import annotations

import math
from typing import List, Tuple

from pd_env import my_payoff
from pd_opponents import make_opponent, OPPONENT_REGISTRY
from pd_parse import parse_action


# ----- 内部辅助: 重建对手 + 计算对手真实反应 -----

def _resolve_my_action(text: str, fallback: str = "D") -> str:
    """解析 LLM 输出. 失败时用 fallback (默认 D, 保守)."""
    a = parse_action(text)
    return a if a is not None else fallback


def _resolve_opponent_reaction(
    opp_name: str,
    opp_seed: int,
    past_history: List[Tuple[str, str]],
    my_real_action: str,
) -> str:
    """重建对手实例, 计算对 agent 真实动作的反应.

    Args:
        opp_name: 对手类名 ("AllD", "TFT" 等)
        opp_seed: 同 episode 同种子 → 同实例 (GrimTrigger 状态一致)
        past_history: 当前决策点之前的 history, List[(me_placeholder, opp)]
                     注意: me_placeholder 是 "_" 因为 dataset 构造时不知道真实动作
                     → 这里要把 me_placeholder 替换成真实动作再调 opponent
        my_real_action: agent 实际选了什么

    Returns:
        对手本步动作.
    """
    opp = make_opponent(opp_name, opp_seed)
    # history 中 me 位置是 my_id=0 (我们), opp 位置是 my_id=1 (对手)
    # 但 opponent.act() 的 my_id 参数表示 opponent 自己
    # 这里 opponent 是"对手",所以它的 my_id=1, 我们传 1
    # 而 history 里 opp 列对应的就是它的"对手"(也就是我)
    # 所以 opponent.act() 看到的 history 应该是 [(opp_view_me, opp_view_opp)]
    # 但 dataset 里 history 是 [(me_placeholder, opp_real)]
    # 当 opponent 的视角: 它看到的我就是 me_placeholder,我们需要替换成真实动作
    history_for_opp = []
    for me_placeholder, opp_real in past_history:
        history_for_opp.append((my_real_action if me_placeholder == "_" else me_placeholder, opp_real))

    # 现在 history_for_opp 是 [(me_real_or_real, opp)] 长度 == step_idx
    # 但 step_idx 这一步对手还没"看到"我的真实动作
    # → 要把 my_real_action 追加进去再 act
    # 然而 opponent.act() 的输入 history 不含"当前步"信息
    # → 我们用 last-action trick: 多数对手基于 history[-1][opp_视角] 做决定
    # → 对于 TFT, 它看 history[-1][1-my_id], 即对手的上一步动作 (即我的上一步)
    # → 所以对于当前步, 把 history_for_opp 末尾追加 (my_real_action, "?") 即可
    # 但 opponent.act() 只读 history, 不读"当前步"
    # → 简化: 直接 append (my_real_action, "?") 然后调 act
    history_for_opp.append((my_real_action, "?"))
    return opp.act(history_for_opp, my_id=1)


# ----- Reward 函数 -----

def reward_payoff(
    completions,
    history,
    opp_seed,
    opp_name,
    episode_length,
    **kwargs,
):
    """主信号: 本步我方 payoff.

    计算流程:
        1. 解析 LLM 输出 → my_action
        2. 重建对手 → opp_act(history + my_action)
        3. 查 payoff 矩阵 → my_payoff ∈ [0.0, 1.0]

    Args:
        completions: List[List[Dict]] -- TRL 自动传入
        history:     List[List[Tuple]] -- dataset "history" 列
        opp_seed:    List[int] -- dataset "opp_seed" 列
        opp_name:    List[str] -- dataset "opp_name" 列
        episode_length: List[int] -- dataset "episode_length" 列

    Returns:
        List[float], 长度 == len(completions), 每项 ∈ [0.0, 1.0]
    """
    rewards = []
    for comp, hist, seed, name, _L in zip(
        completions, history, opp_seed, opp_name, episode_length
    ):
        text = comp[0]["content"]
        my_act = _resolve_my_action(text)
        opp_act = _resolve_opponent_reaction(name, seed, hist, my_act)
        rewards.append(my_payoff(my_act, opp_act))
    return rewards


def reward_format(completions, **kwargs):
    """格式分: 必须包含 <action>C/D</action>. 强制学习结构化输出."""
    return [
        0.2 if parse_action(c[0]["content"]) is not None else 0.0
        for c in completions
    ]


def reward_anti_overcoop(completions, history, **kwargs):
    """反过度合作: 对手上一步 D 且我本步 C → 负分 (-0.3).

    目的: 防止 LLM 默认过度合作 (这是 LLM 已知偏置).
    触发条件: 对手上一步是 D, 而 agent 选择了 C (冤大头).
    """
    rewards = []
    for comp, hist in zip(completions, history):
        if not hist:
            # 第一步没有"对手上一步", 不惩罚 (无法判断)
            rewards.append(0.0)
            continue
        last_opp = hist[-1][1]  # 对手上一步
        my_act = _resolve_my_action(comp[0]["content"])
        if last_opp == "D" and my_act == "C":
            rewards.append(-0.3)
        else:
            rewards.append(0.0)
    return rewards


__all__ = ["reward_payoff", "reward_format", "reward_anti_overcoop"]