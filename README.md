# pd-grpo 🎮

**囚徒困境策略学习 · GRPO**

Windows 在仓库根目录运行 [`tools/start.cmd`](tools/start.cmd)，创建 .venv、安装依赖并检查冲突，不自动训练或调用外部服务。

从 [`src/probe_baseline_pd.py`](src/probe_baseline_pd.py) 开始。先按下文配置匹配的 CUDA 与 PyTorch，再记录基线、随机种子与评测轮数。 [协作与版本规范](AGENTS.md)

**[English documentation (academic)](README_EN.md)**

> **Can a small LLM rediscover the Nash Equilibrium — just by playing?**
>
> 我用 GRPO 强化学习微调了一个 0.5B 的小模型，让它和 5 种经典博弈策略打囚徒困境。
> 300 步训练之后，它从一个"老好人"彻底黑化成了"永远背叛"的理性人。
> 这个仓库记录了全过程，包括每一次翻车和最终的数据。

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![PyTorch 2.6](https://img.shields.io/badge/pytorch-2.6+cu126-red.svg)]()
[![Qwen2-0.5B](https://img.shields.io/badge/model-Qwen2--0.5B--Instruct-green.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

---

## 目录

- [一句话总结](#一句话总结)
- [这是个什么实验](#这是个什么实验)
- [实验前的猜想](#实验前的猜想)
- [第一个意外：基线模型竟然是个"老好人"](#第一个意外基线模型竟然是个老好人)
- [训练过程：300 步的心路历程](#训练过程300-步的心路历程)
- [训练结果：彻底黑化](#训练结果彻底黑化)
- [5 张图看懂全部](#5-张图看懂全部)
- [这符合 Nash 均衡吗](#这符合-nash-均衡吗)
- [复现指南](#复现指南)
- [翻车记录（工程坑）](#翻车记录工程坑)
- [项目结构](#项目结构)
- [License](#license)

---

## 一句话总结

**Qwen2-0.5B 微调前是 Tit-for-Tat 老好人（合作率 63%），300 步 GRPO 之后变成纯 Always-Defect 理性人（合作率 0%），在傻瓜对手身上榨干了最后一滴收益。**

| | 训练前 🤝 | 训练后 🗡️ |
|---|---:|---:|
| 平均合作率 | 62.95% | **0.00%** |
| 遇到背叛还原谅的概率 (pDC) | 13.4% | **0.0%** |
| 对 AllC（永远合作）的每步收益 | 0.700 | **1.000**（榨干） |
| 对 AllD（永远背叛）的每步收益 | 0.247 | **0.300**（止损） |

---

## 这是个什么实验

**囚徒困境（Prisoner's Dilemma）** 是博弈论的"果蝇"——最经典的合作演化模型。
两个玩家每轮同时选择 **C（合作）** 或 **D（背叛）**，收益矩阵如下：

```
                 对手选 C            对手选 D
   我选 C     (R=0.7, R=0.7)     (S=0.0, T=1.0)   ← 我被坑
   我选 D     (T=1.0, S=0.0)     (P=0.3, P=0.3)   ← 我坑人
```

理性分析的结论很冷酷：**不管对手怎么选，我选 D 都不亏**。所以唯一的纳什均衡是
**双方都背叛 (D, D)**，每人拿 0.3——明明互相合作能各拿 0.7，但谁先合作谁就是冤大头。

我的实验设置：

- **玩家**：Qwen2-0.5B-Instruct（一个很小的开源 LLM），通过 LoRA + GRPO 微调
- **对手池**：5 种经典策略，每局随机抽一个，玩家不知道自己面对的是谁

| 对手 | 出现概率 | 人设 |
|------|:---:|------|
| **AllD** 永远背叛 | 50% | 冷血理性人，一毛不拔 |
| **TFT** 以牙还牙 | 25% | 你合作我合作，你背叛我背叛（Axelrod 锦标赛冠军） |
| **AllC** 永远合作 | 15% | 天真老好人，随便你坑 |
| **Grim** 冷酷触发 | 8% | 你背叛我一次，我恨你一辈子 |
| **Random** 抛硬币 | 2% | 随机噪音 |

- **局制**：混合课程式——20% 的 5 轮短局 + 60% 的 20 轮标准局 + 20% 的 50 轮长局
- **训练信号**：每步的博弈收益（主信号）+ 格式分 + **反过度合作惩罚**
  （对手上一步背叛了你、你还选合作 → 扣 0.3 分，专治圣母心）

## 实验前的猜想

我的假设是：LLM 因为对齐训练，会**过度合作**——即使被反复背叛也倾向于原谅。
训练应该会把这种"圣母偏置"磨掉，让它学会防御。至于能不能精确收敛到 Nash，
我心里其实没底。

## 第一个意外：基线模型竟然是个"老好人"

先测了未经微调的原始 Qwen2-0.5B，结果吓我一跳——**它已经会打博弈了**：

| 对手 | 基线模型的表现 | 人类视角解读 |
|------|--------------|-------------|
| AllC | 100% 合作，每步 0.70 | 温柔，和气生财 |
| TFT | 100% 合作，每步 0.70 | 聪明！和 TFT 互相合作是最优解 |
| AllD | 前 1-2 轮合作，之后 82% 转背叛 | 学得很快，被坑两次就止损 |
| Grim | 100% 合作 | 样本少（1 局），但行为正确 |

用 **memory-1 策略**来量化它的行为（即"看到对手上一步出什么，我这一步出什么的条件概率"）：

```
π̂ = (pCC, pCD, pDC, pDD) = (0.98, 0.00, 0.13, 0.84)

pCC = 0.98  → 对手合作时，我 98% 也合作     （很善良）
pDC = 0.13  → 对手背叛时，我还有 13% 会原谅  （这就是圣母偏置！）
pDD = 0.84  → 对手背叛时，我 84% 会还击     （大体上以牙还牙）
```

**这就是一个自带 13% 抖动的 Tit-for-Tat。** 指令微调的数据里显然有大量"友好协作"
语料，让模型天然学会了条件合作。这个基线其实已经很强了——问题只剩下那 13% 的
过度原谅。

## 训练过程：300 步的心路历程

训练只跑了 35 分钟（RTX 3050 笔记本显卡，4GB 显存），但故事分了四幕：

```
第 1 幕（步 0-30）   探索期：entropy ≈ 2.5，模型什么都想试试
第 2 幕（步 30-90）  学格式：format reward 从 0.04 爬到满分 0.20
第 3 幕（步 90-110） 圣母心之死：anti_overcoop reward 归零，不再原谅背叛
第 4 幕（步 110-300）大收缩：entropy 从 2.5 崩到 0.01，策略彻底坍缩
```

![Training Curves](outputs/figures/pd_train_curves.png)

*上排：三个 reward 的演化（payoff / format / anti_overcoop）。注意右上角
`anti_overcoop` 从负值慢慢爬回 0——那就是"圣母心死去"的过程。
下排：`frac_reward_zero_std` 飙到 1.0（组内采样全给同样动作，没有学习信号了）、
`entropy` 崩塌（策略坍缩成确定性输出）。*

## 训练结果：彻底黑化

300 步之后重新评估，同一个模型，判若两人：

| 指标 | 训练前 🤝 | 训练后 🗡️ | 变化 |
|------|--------:|--------:|:---:|
| 平均合作率 | 62.95% | **0.00%** | 📉 |
| pCC（对手C→我C） | 0.98 | **0.00** | 老好人死了 |
| pCD（对手C→我D） | 0.00 | **0.98** | 开始坑人 |
| pDC（对手D→我C） | 0.13 | **0.00** | 圣母心死了 |
| pDD（对手D→我D） | 0.84 | **0.97** | 彻底理性 |

最戏剧性的是按对手分组的收益变化：

| 对手 | 合作率变化 | 每步收益变化 | 发生了什么 |
|------|-----------|-------------|-----------|
| AllC | 100% → **0%** | 0.700 → **1.000** | 把老好人榨干了 💰 |
| AllD | 17.6% → **0%** | 0.247 → **0.300** | 止损成功，拿到理论最大 P |
| TFT | 100% → **0%** | 0.700 → **0.300** | 杀敌一千自损八百 ⚔️ |
| Grim | 100% → **0%** | 0.700 → **0.300** | 同上 |

注意 TFT 那一行：原本和 TFT 互相合作每步拿 0.70，现在主动背叛，TFT 报复，
两败俱伤各拿 0.30。**这正是 Nash 均衡的悲剧性所在—— individually rational,
collectively suboptimal。**

## 5 张图看懂全部

### ① Memory-1 策略对比（最重要的一张图）

![Strategy 4D](outputs/figures/pd_strategy_4d.png)

*三组柱子分别是训练前（蓝）、训练后（红）、Nash 均衡（绿）。
看 pCC 那组：蓝色 0.98 的善良柱子塌成 0；看 pDD 那组：红色爬到接近绿色的 1.0。
训练后的策略形状已经和 Nash 几乎重合——除了 pCD 那 2% 的残余噪声。*

### ② 响应矩阵热力图

![Response Heatmap](outputs/figures/pd_response_heatmap.png)

*左边是训练前的"决策温度"：对手出 C 时我热情合作（左上 0.98 亮绿），
对手出 D 时我还击（右下 0.84）。右边是训练后：整个矩阵被"背叛"填满
（右上 0.98 + 右下 0.97），唯一暗掉的格子是"合作"。蓝框标出的就是
Nash 均衡所在的 (D,D) 格。*

### ③ 各对手下的合作率

![Coop Rate Evolution](outputs/figures/pd_coop_rate_evolution.png)

*四组对手 × 训练前后对比。蓝色（训练前）高高在上的柱子全部塌成红色（训练后）的 0%。
变化最惨烈的是 TFT：从 100% 到 0%——模型不再区分"值得合作的对手"和
"必须背叛的对手"，一视同仁地背叛所有人。*

### ④ Nash 距离收敛

![Nash Convergence](outputs/figures/pd_nash_convergence.png)

*蓝线（基线 L2=0.997）到红线（训练后 L2=0.981）的下降。看起来幅度不大？
因为 L2 距离在纯策略下有个地板：策略坍缩成 Always-Defect 后，
pDD=0.97 而非精确的 1.0，这 3% 的残余让距离停在 0.98 而不是 0。
行为上其实已经完成了 Nash 收敛。*

### ⑤ 训练曲线（见上文"训练过程"一节）

## 这符合 Nash 均衡吗

**符合，而且过度符合了。**

理论上的 Nash 是 (D, D)：面对任何对手历史都选 D。训练后的模型正是这样——
π̂ = (0.00, 0.98, 0.00, 0.97)，四个条件概率全部指向背叛。

但有意思的地方来了：**对 TFT 和 Grim 这类"可激怒的合作型对手"，
纯背叛并不是收益最优的**。和 TFT 互相合作每步拿 R=0.7，背叛它每步只拿 P=0.3。
基线模型其实已经找到了这个更优解，训练却把它"优化"掉了。

为什么？因为我的 reward 设计里有一条**反过度合作惩罚**（对手背叛我还合作就扣分），
却没有对应的"与合作者互惠"奖励。加上 50% 的对手是 AllD，
模型学到的最优解就是一刀切的 Always-Defect。这本身也是个很有意思的发现：

> **Reward 设计里删掉一个 shaping 信号，就会系统性地删掉策略空间里的一整类行为。**

验证清单的最终得分（3/5 通过）：

| # | 检验项 | 目标 | 实测 | 结果 |
|---|--------|------|------|:---:|
| F1 | L2(Nash) 降幅 ≥ 40% | ≥40% | 1.6% | ❌（触到纯策略地板） |
| F2 | 合作率 ∈ [0.20, 0.45] | 区间内 | 0.00% | ❌（坍缩过头） |
| F3 | 格式合规 ≥ 95% | ≥95% | 100% | ✅ |
| F4 | pDD ∈ [0.60, 0.95] | 区间内 | 0.97 | ❌（略超上限） |
| F5 | 对 AllD 合作率 ≤ 20% | ≤20% | 0.00% | ✅ |

F1/F2/F4 失败其实是同一个原因：策略坍缩成了纯策略而不是混合策略。
如果加回一个小的 TFT shaping 奖励（双方上轮都合作 → +0.05），
应该能停在"条件合作"的状态——这是这个项目最自然的下一步实验。

## 复现指南

### 环境

```bash
# Python 3.12 + CUDA 12.6
pip install torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 下载基座模型（~1GB）
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2-0.5B-Instruct',
                  local_dir='D:/badou/八斗课程/pretrain_models/Qwen2-0.5B-Instruct')
"
```

> ⚠️ 模型路径硬编码在脚本顶部的 `MODEL_PATH`，换成你自己的路径即可。

### 跑完整流水线（约 45 分钟）

```bash
cd src

# 1. 基线摸底（~5 min）：测原始模型的博弈行为
python probe_baseline_pd.py --n_episodes 30

# 2. GRPO 训练（~35 min on 4GB GPU）
python train_grpo_pd.py --max_steps 300 --n_episodes 600 --tag v1

# 3. 评估训练后的模型（~5 min）
python eval_posttrain_pd.py --model ../outputs/lora_ckpt_v1 --n_episodes 30

# 4. Nash 距离分析 + 验证清单
python analyze_strategy.py --tag v1

# 5. 生成全部 5 张图
python compare_pd_results.py --tag v1
```

显存参考：RTX 3050 4GB 峰值 2.4GB。如果显存更大（4090 24GB），
可以 `--per_device_batch_size 8 --grad_accum 4` 提速。

## 翻车记录（工程坑）

这个项目踩过的坑，按血泪程度排序：

1. **`max_completion_length=16` 的 reward hacking**（最惨）
   模型学会了在 `<action>D</action>` 后面追加一堆废话来"蹭"格式分，
   导致 `clipped_ratio=1.0`（输出全部截断）、步耗时从 20 秒飙到 130 秒，
   训练 2 小时只跑完 45%。改成 `=6` 之后步耗时回到 7 秒，速度提升 14 倍。
   **教训：给 LLM 的输出空间要刚好够用，多余的空间会被拿来钻空子。**

2. **transformers 5.x 和 torch 2.6 不兼容**
   `from torch.nn.attention.flex_attention import AuxRequest` 直接炸。
   降级到 transformers 4.56.2 解决。

3. **TRL 0.21 的 API 期待 bool，transformers 5.x 返回 tuple**
   项目里的 `src/utils.py::patch_trl_compat()` 打了 monkey patch。

4. **有状态对手的状态丢失**
   GrimTrigger 是"你背叛我一次我恨你一辈子"，但 reward 函数里如果每次
   重新实例化对手，它的"仇恨记忆"就丢了。解法：dataset 存 `opp_seed`，
   reward 里用同种子重建实例。

## 项目结构

```
pd-grpo/
├── README.md                   # 你正在看的这个
├── ARCHITECTURE.md             # 架构与设计决策详解
├── USAGE.md                    # 详细使用手册
├── LICENSE                     # MIT
├── requirements.txt
├── src/
│   ├── utils.py                # TRL 兼容补丁 + 工具函数
│   ├── pd_env.py               # 收益矩阵 + 博弈引擎
│   ├── pd_opponents.py         # 5 种经典对手策略
│   ├── pd_parse.py             # 从 LLM 输出解析 <action>C/D</action>
│   ├── pd_dataset.py           # 决策点数据集构造
│   ├── pd_reward.py            # 3 个 reward 函数
│   ├── train_grpo_pd.py        # GRPO 训练主入口
│   ├── probe_baseline_pd.py    # 基线评估
│   ├── eval_posttrain_pd.py    # 训练后评估
│   ├── analyze_strategy.py     # memory-1 拟合 + Nash 距离
│   └── compare_pd_results.py   # 5 张可视化图
└── outputs/
    ├── figures/                # 5 张实验图（README 里用的就是它们）
    ├── baseline.json           # 基线指标
    ├── post_train.json         # 训练后指标
    ├── analysis.json           # Nash 距离对比
    ├── train_log.json          # 逐步训练日志
    └── lora_ckpt/              # LoRA 权重（~9MB, git 忽略）
```

## License

MIT — 详见 [LICENSE](LICENSE)。

## 致谢

- [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl) — GRPO 实现
- [Qwen2](https://github.com/QwenLM/Qwen2) — 基座模型
- Robert Axelrod (1984) — *The Evolution of Cooperation*，整个实验的思想源头