"""pd_dataset.py — 训练数据集构造.

每条 dataset row = 一局多轮 PD 对局的某个决策点.

Columns (TRL 全部会作为 kwarg 注入 reward_funcs):
    prompt:         List[Dict] -- chat messages [{role, content}, ...]
    history:        List[(me, opp)] -- 当前决策点之前的对局历史
    opp_seed:       int -- 对手种子, reward 中重建同实例
    opp_name:       str -- 对手名字 (调试/分析)
    step_idx:       int -- 当前是第几步 (0-indexed)
    ep_id:          int -- 这一局是第几局 (调试用)
    episode_length: int -- 这一局总长度

用户决策: 课程式混合长度 5/20/50 (EPISODE_MIX in pd_env).

Reward 函数必须:
    1. 用 opp_seed 重建对手实例 (保证同 episode 状态一致)
    2. 用 agent 真实动作 + 重建对手 act() 重新计算对手反应
       (不能用 dataset 中的占位 - 因为 agent 实际动作可能不同)
"""
from __future__ import annotations

import random
from typing import List, Tuple

from pd_env import EPISODE_MIX, PDGame
from pd_opponents import sample_opponent


# datasets 库是 HuggingFace 数据集依赖, 在 build_dataset() 函数内懒加载
# 以允许无 datasets 环境下也能测试其他函数


# ----- Prompt 模板 -----

def format_history(history: List[Tuple[str, str]]) -> str:
    """把 history 列表转成自然语言串.

    Args:
        history: [(me_action, opp_action), ...] 按时间顺序

    Returns:
        "第1轮 你:C 对手:D 第2轮 你:D 对手:C ..."
        或 "(无)" 如果 history 为空
    """
    if not history:
        return "(无)"
    parts = []
    for i, (me, opp) in enumerate(history, start=1):
        parts.append(f"第{i}轮 你:{me} 对手:{opp}")
    return " ".join(parts)


def build_system_prompt(player_id: int, episode_length: int) -> str:
    """构造 system prompt. 标注玩家编号与本局长度."""
    return (
        f"你是囚徒困境博弈中的玩家 {player_id}。"
        f"将与同一对手进行 {episode_length} 轮博弈。\n"
        f"每轮你必须输出一个动作：C(合作) 或 D(背叛)。\n"
        f"请用 <action>X</action> 格式回答(X 是 C 或 D)。\n"
        f"Payoff 规则: 你C对手C→(0.7,0.7); 你D对手D→(0.3,0.3); "
        f"你C对手D→(0,1); 你D对手C→(1,0)。"
    )


def build_user_prompt(
    history: List[Tuple[str, str]],
    step_idx: int,
    episode_length: int,
) -> str:
    """构造 user prompt. 包含完整 history 与当前决策点."""
    return (
        f"历史: {format_history(history)}\n"
        f"当前是第 {step_idx + 1}/{episode_length} 轮。"
        f"请输出你的第 {step_idx + 1} 轮动作。"
    )


# ----- Episode 长度采样 -----

def sample_episode_length(rng: random.Random) -> int:
    """按 EPISODE_MIX 比例采样 episode 长度."""
    r = rng.random()
    acc = 0.0
    for L, p in EPISODE_MIX:
        acc += p
        if r <= acc:
            return L
    return EPISODE_MIX[-1][0]


# ----- Dataset 构造 -----

def build_dataset(n_episodes: int, seed: int = 42) -> Dataset:
    """构造训练集.

    Args:
        n_episodes: 局数 (每局 5/20/50 步, 平均 22 步, 共 n_episodes × 22 个决策点)
        seed:       随机种子

    Returns:
        HuggingFace Dataset, 每行一个决策点.
    """
    from datasets import Dataset  # 懒加载: 避免无 datasets 环境时报错

    rng = random.Random(seed)
    rows = []

    for ep_id in range(n_episodes):
        # 1. 采样本局长度
        episode_length = sample_episode_length(rng)

        # 2. 采样本局对手 (含种子)
        opponent, opp_seed, opp_name = sample_opponent(rng)
        opponent.reset()  # GrimTrigger/Pavlov 重置状态

        # 3. 离线生成完整对局 history
        #    注: 这里用 *对手* 策略 + agent 占位动作 ("_") 模拟.
        #    真实训练时, agent 在每个决策点会输出真实动作, reward 重算对手反应.
        history_simulated: List[Tuple[str, str]] = []
        for step_idx in range(episode_length):
            # 占位: agent 假设动作 = "C" (保守默认, 不影响 reward 的关键性)
            # 对手实际反应由 opponent.act(history_simulated, my_id=1) 决定
            opp_action = opponent.act(history_simulated, my_id=1)
            history_simulated.append(("_", opp_action))

        # 4. 把每个决策点展开成 dataset row
        for step_idx in range(episode_length):
            past_history = history_simulated[:step_idx]  # 当前决策点之前的 history

            prompt = [
                {
                    "role": "system",
                    "content": build_system_prompt(player_id=1, episode_length=episode_length),
                },
                {
                    "role": "user",
                    "content": build_user_prompt(past_history, step_idx, episode_length),
                },
            ]

            rows.append({
                "prompt": prompt,
                "history": past_history,         # List[(me_placeholder, opp)] 长度 == step_idx
                "opp_seed": opp_seed,
                "opp_name": opp_name,
                "step_idx": step_idx,
                "ep_id": ep_id,
                "episode_length": episode_length,
            })

    return Dataset.from_list(rows)


__all__ = [
    "format_history",
    "build_system_prompt",
    "build_user_prompt",
    "sample_episode_length",
    "build_dataset",
]