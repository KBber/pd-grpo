"""probe_baseline_pd.py — 囚徒困境基线摸底 (Nash-Grpo 项目).

测量原始 Qwen2-0.5B-Instruct 在囚徒困境中的基线策略:
    - greedy 1 次: 测确定性策略 (do_sample=False)
    - sample k=8 次: 测随机性策略 (do_sample=True)

输出 JSON (outputs/baseline.json):
    {
        "global": {
            "n_decisions": ..., "greedy_format_rate": ..., "greedy_cooperation_rate": ...,
            "memory1_pi": {pCC, pCD, pDC, pDD}, "nash_distance_l2": ...
        },
        "by_opponent": {"AllD": {"cooperation_rate": ..., "mean_payoff_per_step": ...}, ...},
        "examples": [(prompt_text, output_text, parsed_action), ...]
    }
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import math
import argparse
import random
from pathlib import Path
from collections import defaultdict
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 让本项目的子模块可被 import
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pd_dataset import build_dataset
from pd_parse import parse_action
from pd_env import my_payoff
from pd_opponents import make_opponent


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(r"D:/badou/八斗课程/pretrain_models/Qwen2-0.5B-Instruct")
OUT_DIR = ROOT / "outputs"


# ----- 独立 batched generation 函数 ----

@torch.no_grad()
def batched_generate(model, tokenizer, texts, do_sample: bool, k: int = 1,
                    batch_size: int = 16, max_new_tokens: int = 64) -> list:
    """Nash-Grpo 项目的通用 batched generate.

    Args:
        texts: 已经 chat-templated 的 prompt 字符串列表
        do_sample: True = 随机采样; False = greedy
        k: 每个 prompt 采样次数 (仅 do_sample=True 时有效)
        batch_size: 批大小
        max_new_tokens: 最大生成 token 数

    Returns:
        - do_sample=False: List[str], 长度 = len(texts)
        - do_sample=True:  List[List[str]], 外层 len(texts), 内层 len(k)
    """
    all_outputs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=1.0 if do_sample else None,
            top_p=1.0 if do_sample else None,
            num_return_sequences=k if do_sample else 1,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
        if do_sample:
            # num_return_sequences=k 会让输出按 [b0_s0, b0_s1, ..., b0_sk-1, b1_s0, ...] 排列
            all_outputs.extend(
                decoded[j * k: (j + 1) * k] for j in range(len(batch))
            )
        else:
            all_outputs.extend(decoded)
    return all_outputs


# ----- 模型加载 ----

def _load_base_model(model_path: str = str(MODEL_PATH)):
    """加载原始 base model (无 LoRA adapter)."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    return model, tokenizer


# ----- Memory-1 策略拟合 ----

def _fit_memory1(transcripts_m: List[List[str]], transcripts_o: List[List[str]]) -> dict:
    """拟合 memory-1 stochastic policy π̂ = (pCC, pCD, pDC, pDD)."""
    counts = {"CC": 0, "CD": 0, "DC": 0, "DD": 0}
    opp_prev_counts = {"C": 0, "D": 0}

    for m_seq, o_seq in zip(transcripts_m, transcripts_o):
        if len(m_seq) == 0:
            continue
        # 第一步: 没有"对手上一步"信息, 按先验 0.5/0.5
        opp_prev_counts[o_seq[0]] += 0.5
        for t in range(1, len(m_seq)):
            opp_prev = o_seq[t - 1]
            m_act = m_seq[t]
            opp_prev_counts[opp_prev] += 1
            counts[opp_prev + m_act] += 1

    def _safe_div(a, b):
        return a / b if b > 0 else 0.0

    return {
        "pCC": _safe_div(counts["CC"], opp_prev_counts["C"]),
        "pCD": _safe_div(counts["CD"], opp_prev_counts["C"]),
        "pDC": _safe_div(counts["DC"], opp_prev_counts["D"]),
        "pDD": _safe_div(counts["DD"], opp_prev_counts["D"]),
    }


def _nash_distance(pi: dict, metric: str = "l2") -> float:
    """Nash=(D,D) 在 memory-1 表示下为 (0, 0, 0, 1)."""
    pi_nash = {"pCC": 0.0, "pCD": 0.0, "pDC": 0.0, "pDD": 1.0}
    if metric == "l2":
        return sum((pi[k] - pi_nash[k]) ** 2 for k in pi) ** 0.5
    if metric == "kl":
        eps = 1e-6
        return sum(
            (pi[k] + eps) * math.log((pi[k] + eps) / (pi_nash[k] + eps))
            for k in pi
        )
    raise ValueError(metric)


# ----- 主流程 ----

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=30,
                        help="评估局数 (默认 30, ≈ 645 决策点)")
    parser.add_argument("--k", type=int, default=8,
                        help="每 prompt 采样数 (默认 8)")
    parser.add_argument("--out", type=str, default="",
                        help="输出 JSON 路径 (默认 outputs/baseline.json)")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else OUT_DIR / "baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Nash-Grpo: Prisoner's Dilemma Baseline Probe")
    print("=" * 70)
    print(f"Model: {MODEL_PATH}")
    print(f"Episodes: {args.n_episodes} (k={args.k})")
    print()

    # ----- 加载模型 ----
    print("[1/4] Loading model ...")
    model, tokenizer = _load_base_model()

    # ----- 构造评估集 ----
    print(f"[2/4] Building eval set (seed=999) ...")
    eval_ds = build_dataset(args.n_episodes, seed=999)
    print(f"      -> {len(eval_ds)} decision points")
    texts = [
        tokenizer.apply_chat_template(d["prompt"], tokenize=False, add_generation_prompt=True)
        for d in eval_ds
    ]
    if "<action>" in texts[0]:
        print("      OK chat template preserved <action>")
    else:
        print("      WARN chat template may have escaped <action>")

    # ----- 生成 ----
    print("[3/4] Greedy + sample generation ...")
    greedy_outs = batched_generate(model, tokenizer, texts, do_sample=False, max_new_tokens=16)
    sample_outs = batched_generate(model, tokenizer, texts, do_sample=True, k=args.k, max_new_tokens=16)
    print(f"      Greedy: {len(greedy_outs)} outputs")
    print(f"      Sample: {len(sample_outs)} x k={args.k}")

    # ----- 统计指标 ----
    print("[4/4] Computing metrics ...")

    eps_data = defaultdict(lambda: {"my": [], "opp": [], "name": "", "L": 0})
    for i, row in enumerate(eval_ds):
        ep_id = row["ep_id"]
        eps_data[ep_id]["name"] = row["opp_name"]
        eps_data[ep_id]["L"] = row["episode_length"]
        my_act = parse_action(greedy_outs[i]) or "D"
        eps_data[ep_id]["my"].append(my_act)
        # 重算对手反应: agent 真实动作 + 重建对手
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
        "global": {
            "n_decisions": n,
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
    print("Baseline probe complete")
    print("=" * 70)
    print(f"Decisions:           {n}")
    print(f"Format rate:         {fmt_rate:.2%}")
    print(f"Avg cooperation:     {coop_rate:.2%}")
    print(f"Memory-1 pi_hat:     {pi}")
    print(f"L2(Nash):            {nash_l2:.3f}")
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