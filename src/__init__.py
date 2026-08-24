"""grpo_prisoner_dilemma: 双 Agent 囚徒困境 + GRPO 自博弈实验.

包入口。子模块按职责拆分:
    - pd_env:       PD 规则与 payoff 矩阵
    - pd_opponents: 经典策略池（AllC/AllD/TFT/Random/GrimTrigger）
    - pd_parse:     从 LLM 输出提取 <action>
    - pd_dataset:   dataset 构造（混合 episode 长度课程式）
    - pd_reward:    3 个 reward_func（payoff / format / anti_overcoop）
"""