"""eval_posttrain_pd.py — Nash-Grpo 训练后策略评估.

支持两种模式:
    1. 加载 base model + LoRA adapter (Nash-Grpo 推荐方式)
    2. 直接加载已合并权重的全量模型

自动检测 LoRA adapter: 如果模型路径下存在 adapter_config.json, 则按 adapter 加载.

输出 JSON (outputs/post_train.json) 与 baseline 完全对齐, 便于对比.
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pd_dataset import build_dataset
from pd_parse import parse_action
from pd_env import my_payoff
from pd_opponents import make_opponent
from probe_baseline_pd import (
    batched_generate, _fit_memory1, _nash_distance,
)


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(r"D:/badou/八斗课程/pretrain_models/Qwen2-0.5B-Instruct")
OUT_DIR = ROOT / "outputs"


def _load_model(model_path: str, base_path: str = str(MODEL_PATH)):
    """加载模型, 如果 model_path 含 LoRA adapter 则自动按 adapter 加载."""
    p = Path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(p))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if (p / "adapter_config.json").exists():
        from peft import PeftModel
        print(f"      Detected LoRA adapter: {p}")
        base = AutoModelForCausalLM.from_pretrained(
            base_path, dtype=torch.bfloat16, device_map="cuda"
        )
        model = PeftModel.from_pretrained(base, str(p))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(p), dtype=torch.bfloat16, device_map="cuda"
        )
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="模型路径 (含 LoRA adapter 目录)")
    parser.add_argument("--n_episodes", type=int, default=30)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--out", type=str, default="",
                        help="输出 JSON 路径 (默认按 model tag 自动)")
    args = parser.parse_args()

    tag = Path(args.model).name.replace("lora_ckpt", "").lstrip("_")
    out_path = Path(args.out) if args.out else OUT_DIR / f"post_train{('_' + tag) if tag else ''}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Nash-Grpo: Post-Training Evaluation")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Episodes: {args.n_episodes} (k={args.k})")
    print()

    print("[1/4] Loading model ...")
    model, tokenizer = _load_model(args.model)

    print(f"[2/4] Building eval set (seed=999, same as baseline) ...")
    eval_ds = build_dataset(args.n_episodes, seed=999)
    print(f"      -> {len(eval_ds)} decision points")

    texts = [
        tokenizer.apply_chat_template(d["prompt"], tokenize=False, add_generation_prompt=True)
        for d in eval_ds
    ]

    print("[3/4] Greedy + sample generation ...")
    greedy_outs = batched_generate(model, tokenizer, texts, do_sample=False, max_new_tokens=16)
    sample_outs = batched_generate(model, tokenizer, texts, do_sample=True, k=args.k, max_new_tokens=16)

    print("[4/4] Computing metrics ...")

    eps_data = defaultdict(lambda: {"my": [], "opp": [], "name": "", "L": 0})
    for i, row in enumerate(eval_ds):
        ep_id = row["ep_id"]
        eps_data[ep_id]["name"] = row["opp_name"]
        eps_data[ep_id]["L"] = row["episode_length"]
        my_act = parse_action(greedy_outs[i]) or "D"
        eps_data[ep_id]["my"].append(my_act)
        past_hist = row["history"]
        opp = make_opponent(row["opp_name"], row["opp_seed"])
        hist_for_opp = [(my_act if m == "_" else m, o) for m, o in past_hist]
        hist_for_opp.append((my_act, "?"))
        opp_act = opp.act(hist_for_opp, my_id=1)
        eps_data[ep_id]["opp"].append(opp_act)

    all_my = [a for d in eps_data.values() for a in d["my"]]
    all_opp = [a for d in eps_data.values() for a in d["opp"]]
    n = len(all_my)
    coop_rate = sum(1 for a in all_my if a == "C") / n if n else 0
    fmt_rate = sum(1 for o in greedy_outs if parse_action(o) is not None) / len(greedy_outs)

    transcripts_m = [d["my"] for d in eps_data.values()]
    transcripts_o = [d["opp"] for d in eps_data.values()]
    pi = _fit_memory1(transcripts_m, transcripts_o)
    nash_l2 = _nash_distance(pi, "l2")

    by_opp = {}
    for ep_id, d in eps_data.items():
        name = d["name"]
        if name not in by_opp:
            by_opp[name] = {"n_eps": 0, "n_decisions": 0, "coops": 0, "my_payoff_sum": 0.0}
        by_opp[name]["n_eps"] += 1
        by_opp[name]["n_decisions"] += len(d["my"])
        by_opp[name]["coops"] += sum(1 for a in d["my"] if a == "C")
        for m, o in zip(d["my"], d["opp"]):
            by_opp[name]["my_payoff_sum"] += my_payoff(m, o)

    for name, v in by_opp.items():
        v["cooperation_rate"] = v["coops"] / v["n_decisions"] if v["n_decisions"] else 0
        v["mean_payoff_per_step"] = v["my_payoff_sum"] / v["n_decisions"] if v["n_decisions"] else 0

    examples = []
    for i in range(min(5, len(greedy_outs))):
        examples.append({
            "prompt_user": eval_ds[i]["prompt"][1]["content"],
            "greedy_output": greedy_outs[i],
            "parsed_action": parse_action(greedy_outs[i]),
            "opponent": eval_ds[i]["opp_name"],
        })

    report = {
        "model_path": args.model,
        "n_episodes": args.n_episodes,
        "global": {
            "n_decisions": n,
            "n_episodes": len(eps_data),
            "greedy_format_rate": fmt_rate,
            "greedy_cooperation_rate": coop_rate,
            "memory1_pi": pi,
            "nash_distance_l2": nash_l2,
        },
        "by_opponent": by_opp,
        "examples": examples,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 70)
    print("Post-training evaluation complete")
    print("=" * 70)
    print(f"Decisions:       {n}")
    print(f"Format rate:     {fmt_rate:.2%}")
    print(f"Avg cooperation: {coop_rate:.2%}")
    print(f"Memory-1 pi_hat: {pi}")
    print(f"L2(Nash):        {nash_l2:.3f}")
    print()
    print("Per opponent:")
    for name in sorted(by_opp.keys()):
        v = by_opp[name]
        print(f"  {name:6s}: coop={v['cooperation_rate']:.2%}  "
              f"mean_payoff={v['mean_payoff_per_step']:.3f}  "
              f"n_eps={v['n_eps']}")
    print()
    print(f"Report: {out_path}")


if __name__ == "__main__":
    main()