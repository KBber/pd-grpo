"""train_grpo_pd.py — Nash-Grpo 训练主入口.

Nash-Grpo 项目核心训练脚本:
    使用 GRPO (Group Relative Policy Optimization) + LoRA 微调 Qwen2-0.5B-Instruct,
    让 LLM agent 在囚徒困境 (Prisoner's Dilemma) 中学习朝纳什均衡收敛的策略。

技术栈:
    - TRL 0.21 (GRPOTrainer) + transformers 4.56 + peft 0.15
    - LoRA r=16, 仅微调 attention 四层 (q/k/v/o_proj)
    - bf16 训练 + GPU 显存优化

Reward 设计 (3 个 reward_func):
    - payoff:     本步博弈 payoff (T=1.0, R=0.7, P=0.3, S=0.0)
    - format:     强制 <action>C/D</action> 结构化输出
    - anti_overcoop: 对手上一步 D 且我选 C → -0.3 (防 LLM 默认过度合作)

Usage:
    python train_grpo_pd.py --max_steps 300 --n_episodes 600 --tag v1
    python train_grpo_pd.py --max_steps 3 --n_episodes 30 --tag smoke  # 冒烟测试
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import argparse
from pathlib import Path

# ----- 兼容性补丁 (必须先于 `from trl import ...`) -----
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from utils import patch_trl_compat
patch_trl_compat()

# ----- 第三方 -----
import torch
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig

# ----- 本项目模块 -----
from pd_env import PAYOFF_MATRIX
from pd_dataset import build_dataset
from pd_opponents import OPPONENT_MIX
from pd_reward import reward_payoff, reward_format, reward_anti_overcoop


# ----- 路径常量 -----
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(r"D:/badou/八斗课程/pretrain_models/Qwen2-0.5B-Instruct")
OUT_DIR = ROOT / "outputs"


def main():
    parser = argparse.ArgumentParser(description="Nash-Grpo: GRPO training for Prisoner's Dilemma")
    parser.add_argument("--max_steps", type=int, default=300,
                        help="GRPO 训练步数 (默认 300)")
    parser.add_argument("--n_episodes", type=int, default=600,
                        help="训练局数 (默认 600, 平均 22 决策点/局 ≈ 13000 行)")
    parser.add_argument("--num_generations", type=int, default=8,
                        help="组内采样数 K (默认 8)")
    parser.add_argument("--per_device_batch_size", type=int, default=2,
                        help="每设备 batch (默认 2, 适配 4GB 显存)")
    parser.add_argument("--grad_accum", type=int, default=16,
                        help="梯度累积步数 (默认 16, effective batch = 32)")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="LoRA 学习率 (默认 2e-4)")
    parser.add_argument("--tag", type=str, default="",
                        help="实验 tag (空字符串=无 tag)")
    parser.add_argument("--log_completions", action="store_true",
                        help="记录每步 completion 详情 (慢)")
    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""
    ckpt_dir = OUT_DIR / f"lora_ckpt{suffix}"
    log_path = OUT_DIR / f"train_log{suffix}.json"

    print("=" * 70)
    print("Nash-Grpo: GRPO training for Two-Agent Prisoner's Dilemma")
    print("=" * 70)
    print(f"Model path:    {MODEL_PATH}")
    print(f"Episodes:      {args.n_episodes}")
    print(f"Max steps:     {args.max_steps}")
    print(f"LoRA lr:       {args.lr}")
    print(f"Batch/accum:   {args.per_device_batch_size} × {args.grad_accum} = {args.per_device_batch_size * args.grad_accum}")
    print(f"max_completion_length: 6 (strict <action>X</action>)")
    print(f"Checkpoint:    {ckpt_dir}")
    print(f"Train log:     {log_path}")
    print()

    # ----- 1. 构造训练集 -----
    print(f"[1/4] Building training set (n_episodes={args.n_episodes}, seed=123) ...")
    dataset = build_dataset(args.n_episodes, seed=123)
    print(f"      -> {len(dataset)} decision points (avg {len(dataset) / args.n_episodes:.1f} steps/episode)")
    print(f"      Opponent mix: {[(c, p) for c, p in OPPONENT_MIX]}")

    # ----- 2. 验证 dataset ----
    print(f"[2/4] Validating dataset format ...")
    sample = dataset[0]
    print(f"      Sample prompt: {len(sample['prompt'])} chat messages")
    print(f"      History:       {len(sample['history'])} steps")
    print(f"      opp_seed:      {sample['opp_seed']} ({sample['opp_name']})")
    print(f"      step_idx:      {sample['step_idx']}/{sample['episode_length']}")
    if "<action>" in sample["prompt"][0]["content"]:
        print("      OK <action> tags preserved in system prompt")
    else:
        print("      WARN <action> tags may be escaped by chat template, investigate")
    print()

    # ----- 3. 配置 GRPOConfig + LoRA -----
    print(f"[3/4] Configuring GRPOConfig + LoRA ...")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    config = GRPOConfig(
        output_dir=str(ckpt_dir),
        model_init_kwargs={"torch_dtype": "bfloat16"},  # bf16, 必填
        # ---- GRPO core ----
        num_generations=args.num_generations,        # K=8 组内采样
        beta=0.0,                 # 不加载 ref model, 省 ~1GB
        epsilon=0.2,              # PPO clip 范围
        temperature=1.0,          # 采样温度
        max_prompt_length=384,    # PD history 较短 (5/20/50 轮 × 平均 8 token ≈ 400)
        max_completion_length=6,  # 严格匹配 <action>C/D</action> (~5 token) + 1 buffer
        # ---- Batch: 2 completions/microbatch × 16 accum = 32 completions/step ----
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        # ---- Optimizer ----
        learning_rate=args.lr,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=False,    # 必填, 开启会损坏采样
        # ---- Logging ----
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        seed=42,
        log_completions=args.log_completions,
    )

    trainer = GRPOTrainer(
        model=str(MODEL_PATH),
        args=config,
        reward_funcs=[reward_payoff, reward_format, reward_anti_overcoop],
        train_dataset=dataset,
        peft_config=peft_config,
    )
    print("      OK GRPOTrainer created")
    print()

    # ----- 4. 开始训练 -----
    print(f"[4/4] Starting training ({args.max_steps} steps) ...")
    trainer.train()

    # ----- 5. 保存 checkpoint + 日志 -----
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ckpt_dir))
    trainer.processing_class.save_pretrained(str(ckpt_dir))

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, ensure_ascii=False, indent=2)

    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3

    print()
    print("=" * 70)
    print("Training complete")
    print("=" * 70)
    print(f"Checkpoint: {ckpt_dir}")
    print(f"Train log:  {log_path}")
    print(f"GPU peak:   {peak_gb:.2f} GB")
    print()
    print("Next: run python src/eval_posttrain_pd.py to evaluate trained policy")


if __name__ == "__main__":
    main()