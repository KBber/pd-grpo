# Nash-Grpo 使用指南

## 快速开始

### 1. 冒烟测试（验证环境，3 步训练 ~1 分钟）

```bash
cd src
python train_grpo_pd.py --max_steps 3 --n_episodes 30 --tag smoke
```

预期输出：
- `patch_trl_compat` 调用成功，无报错
- 3 个 reward_func 都返回非零
- 训练 step 完成无 NaN
- checkpoint 写入 `outputs/lora_ckpt_smoke/`

### 2. 基线摸底（验证 LLM 默认偏合作）

```bash
python probe_baseline_pd.py --n_episodes 30
```

预期输出（`outputs/baseline.json`）：
- 平均合作率 ≈ 0.55~0.70（验证 LLM 默认过度合作假设）
- 格式率 ≈ 100%（Qwen2-0.5B-Instruct 已训练过指令）
- L2(Nash) ≈ 0.99（远未收敛到 Nash）

### 3. 正式训练

```bash
python train_grpo_pd.py --max_steps 300 --n_episodes 600 --tag v1
```

预期：
- 耗时 ~35 分钟（RTX 3050 4GB 优化版）
- GPU 峰值 ~2.4 GB
- 输出：`outputs/lora_ckpt_v1/` + `outputs/train_log_v1.json`

### 4. 训练后评估

```bash
python eval_posttrain_pd.py --model outputs/lora_ckpt_v1 --n_episodes 30
```

输出：`outputs/post_train_v1.json`

### 5. Nash 距离分析

```bash
python analyze_strategy.py --tag v1
```

输出：
- 控制台：5 个验证项 ✓/✗
- `outputs/analysis_v1.json`：详细对比
- 验证清单（5 个可量化标准）

### 6. 生成可视化图

```bash
python compare_pd_results.py --tag v1
```

输出（`outputs/figures/`）：
- `pd_train_curves.png` — 6 子图训练曲线
- `pd_nash_convergence.png` — Nash 距离演化
- `pd_coop_rate_evolution.png` — 按对手分组的合作率对比
- `pd_response_heatmap.png` — 2×2 响应矩阵 heatmap
- `pd_strategy_4d.png` — Memory-1 π̂ 4 维柱状

## 完整工作流

```bash
cd src

# 完整闭环
python train_grpo_pd.py --max_steps 3 --n_episodes 30 --tag smoke  # 冒烟
python probe_baseline_pd.py --n_episodes 30                          # 基线
python train_grpo_pd.py --max_steps 300 --n_episodes 600 --tag v1   # 正式训练
python eval_posttrain_pd.py --model outputs/lora_ckpt_v1           # 评估
python analyze_strategy.py --tag v1                                # 分析
python compare_pd_results.py --tag v1                              # 可视化
```

## 故障排查

### 报错 "No module named 'trl_compat'"
**原因**：项目内的 `src/utils.py` 没被加载。
**解决**：检查 `train_grpo_pd.py` 顶部是否有：
```python
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from utils import patch_trl_compat
patch_trl_compat()
```

### Reward 全是 0 / 训练 loss 不下降
**原因 1**：dataset `history` 列在 reward 里被覆盖了"_"占位符
**检查**：打印 `kwargs.keys()` 验证列名匹配
**原因 2**：`<action>` 被 chat template 转义为 `&lt;action&gt;`
**检查**：运行探针打印 `apply_chat_template` 输出

### 训练后合作率反而上升
**原因**：AllD 比例不够（LLM 默认合作偏置继续放大）
**解决**：增加 `AllD` 比例到 60%+，或调高 `reward_anti_overcoop` 绝对值到 -0.5

### GPU OOM
**解决**：
- 减小 `per_device_train_batch_size=1`
- 减小 `max_prompt_length=256`
- 使用更小模型（Qwen2-0.5B → Qwen2-0.5B-Instruct 的 4bit 量化版）

## 关键参数调整建议

| 想观察什么 | 调整什么 |
|------------|----------|
| 朝 Nash 更激进收敛 | 增加 `AllD` 比例到 60%+ |
| 学习更复杂策略（如 Grim） | 增加 `GrimTrigger` 比例到 15% |
| 更长视野的策略 | 调整 `EPISODE_MIX` 增加 50 轮比例 |
| 减小显存占用 | `per_device_train_batch_size=1`, `max_prompt_length=256` |
| 训练更久 | `--max_steps 600`, `--n_episodes 1200` |
| 鼓励 TFT-like 合作 | 添加 `reward_tft_shaping` 函数 |

## 自定义对手

编辑 `src/pd_opponents.py`：

```python
class MyCustomOpponent(PDOpponent):
    name = "MyCustom"
    
    def act(self, history, my_id):
        # 你的策略逻辑
        return "C" or "D"
    
    def reset(self):  # 可选
        pass

# 注册到 OPPONENT_REGISTRY
OPPONENT_REGISTRY["MyCustom"] = MyCustomOpponent

# 添加到 OPPONENT_MIX
OPPONENT_MIX = [
    ("MyCustom", 0.10),  # 10% 比例
    ...
]
```

## 自定义 Reward

在 `src/pd_reward.py` 添加：

```python
def reward_tft_shaping(completions, history, **kwargs):
    """若双方上一轮都合作 → +0.05 奖励."""
    rewards = []
    for comp, hist in zip(completions, history):
        if len(hist) < 2:
            rewards.append(0.0); continue
        my_last_two, opp_last = hist[-1]
        if my_last_two == "C" and opp_last == "C":
            rewards.append(0.05)
        else:
            rewards.append(0.0)
    return rewards
```

然后在 `train_grpo_pd.py` 中添加到 `reward_funcs` 列表。

## 命令行参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max_steps` | 300 | GRPO 训练步数 |
| `--n_episodes` | 600 | 训练局数 |
| `--num_generations` | 8 | K=8 组内采样 |
| `--per_device_batch_size` | 2 | 每设备 batch |
| `--grad_accum` | 16 | 梯度累积步数 |
| `--lr` | 2e-4 | LoRA 学习率 |
| `--tag` | "" | 实验 tag |
| `--log_completions` | False | 记录每步 completion 详情（慢） |