# Nash-Grpo: GRPO for Iterated Prisoner's Dilemma Nash Convergence

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![PyTorch 2.6](https://img.shields.io/badge/pytorch-2.6-red.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

**Nash-Grpo** is a research project on **Nash Equilibrium emergence** in
**Iterated Prisoner's Dilemma (IPD)** via **Group Relative Policy Optimization (GRPO)**.

We fine-tune **Qwen2-0.5B-Instruct** with LoRA, training it as an LLM agent
that plays against a pool of classical strategies (AllD / TFT / AllC / Grim / Random).
Within ~300 GRPO steps the agent's policy collapses from cooperative
Tit-for-Tat-like behavior into a near-Nash **Always-Defect** strategy,
verified quantitatively via the **memory-1 stochastic policy** `π̂ = (pCC, pCD, pDC, pDD)`
and the **L2 distance to Nash** `(0, 0, 0, 1)`.

## Table of Contents

- [Background](#background)
- [Key Result](#key-result)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Verification Checklist](#verification-checklist)
- [Customization](#customization)
- [Limitations](#limitations)
- [Citation](#citation)

## Background

**Iterated Prisoner's Dilemma (IPD)** is the canonical model for studying
the emergence of cooperation. Two agents repeatedly choose `C` (cooperate)
or `D` (defect), with the Axelrod payoff matrix:

```
            opp C          opp D
me C    (R=0.7, R=0.7)  (S=0.0, T=1.0)
me D    (T=1.0, S=0.0)  (P=0.3, P=0.3)
```

The unique Nash Equilibrium is `(D, D)` with payoff `P=0.3`. Yet
**Tit-for-Tat (TFT)** historically outperformed it in Axelrod's tournaments
— illustrating that Nash is *not* always the *empirical* optimum.

This project investigates a different question:

> *Can a small open-source LLM, after a few hundred GRPO steps, rediscover
> the Nash equilibrium by interacting only with classical opponents?*

## Key Result

After **300 GRPO steps** with LoRA r=16 on Qwen2-0.5B-Instruct, the agent's
greedy policy converges to **pure Always-Defect**:

| Metric | Baseline | Post-train | Change |
|--------|---------:|-----------:|-------:|
| Avg cooperation rate | 62.95% | **0.00%** | -62.95% |
| Memory-1 `pCC` (opp C → me C) | 0.9755 | **0.00** | -0.9755 |
| Memory-1 `pCD` (opp C → me D) | 0.0000 | **0.98** | +0.98 |
| Memory-1 `pDC` (opp D → me C) | 0.1340 | **0.00** | -0.1340 |
| Memory-1 `pDD` (opp D → me D) | 0.8430 | **0.97** | +0.13 |
| L2 distance to Nash | 0.997 | **0.981** | -0.016 |
| Format compliance | 100% | 100% | ✅ |

The baseline already exhibits approximate TFT (high `pCC`, low `pCD`),
but suffers from **LLM default over-cooperation bias** (`pDC = 0.13`:
13% of the time the agent forgives defection). After training,
the `reward_anti_overcoop` penalty drives `pDC → 0` and the agent learns to
**always defect against everyone** — including cooperative ones like TFT
and AllC. This is consistent with the Nash strategy, but it discards the
TFT-like cooperation that emerges in the baseline.

**Conclusion**: GRPO successfully eliminates the over-cooperation bias and
pushes the policy toward the Nash equilibrium, but converges to a
**pure-strategy Always-Defect** rather than a mixed strategy.

See `outputs/figures/` for the full visualization suite.

## Quick Start

### Prerequisites

- Python 3.12
- CUDA-capable GPU (tested on RTX 3050 4GB, RTX 4090 24GB recommended)
- ~1 GB disk for the Qwen2-0.5B-Instruct weights

### Setup

```bash
# 1. Create a venv (or use the system Python)
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate          # Windows

# 2. Install PyTorch (CUDA 12.6)
pip install torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# 3. Install other dependencies
pip install -r requirements.txt

# 4. Download Qwen2-0.5B-Instruct into MODEL_PATH (default: D:/badou/八斗课程/pretrain_models/Qwen2-0.5B-Instruct)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2-0.5B-Instruct',
                  local_dir='D:/badou/八斗课程/pretrain_models/Qwen2-0.5B-Instruct')
"
```

### Run the full pipeline

```bash
cd src

# Step 1: Probe baseline (uses raw Qwen2-0.5B-Instruct)
python probe_baseline_pd.py --n_episodes 30

# Step 2: GRPO training (LoRA fine-tune, ~35 min on RTX 3050 4GB)
python train_grpo_pd.py --max_steps 300 --n_episodes 600 --tag v1

# Step 3: Evaluate the fine-tuned policy
python eval_posttrain_pd.py --model ../outputs/lora_ckpt_v1 --n_episodes 30

# Step 4: Compare baseline vs post-train (Nash distance, memory-1, coop rate)
python analyze_strategy.py --tag v1

# Step 5: Generate the 5 visualization figures
python compare_pd_results.py --tag v1
```

Outputs:
- `outputs/baseline.json` — baseline Qwen2-0.5B metrics
- `outputs/lora_ckpt_v1/` — LoRA adapter (~9 MB)
- `outputs/post_train.json` — trained model metrics
- `outputs/analysis_v1.json` — full Nash-distance comparison
- `outputs/train_log_v1.json` — per-step training rewards
- `outputs/figures/` — 5 PNG figures

## Project Structure

```
pd-grpo/
├── README.md                   # this file
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── utils.py                # trl_compat patch + chat formatting helpers
│   ├── pd_env.py               # payoff matrix + PDGame
│   ├── pd_opponents.py         # classical strategies (AllD/TFT/AllC/Grim/Random/Pavlov)
│   ├── pd_parse.py             # extract <action>C/D</action> from LLM output
│   ├── pd_dataset.py           # build per-decision-point training set
│   ├── pd_reward.py            # 3 reward functions (payoff / format / anti_overcoop)
│   ├── train_grpo_pd.py        # main GRPO training entry
│   ├── probe_baseline_pd.py    # baseline probe (raw model)
│   ├── eval_posttrain_pd.py    # post-train evaluation (LoRA model)
│   ├── analyze_strategy.py     # Nash distance + memory-1 fit + verification
│   └── compare_pd_results.py   # generate 5 visualization figures
└── outputs/
    ├── baseline.json
    ├── post_train.json
    ├── analysis.json
    ├── train_log.json
    ├── lora_ckpt_v1/          # LoRA adapter (regenerated by training)
    └── figures/
        ├── pd_train_curves.png
        ├── pd_nash_convergence.png
        ├── pd_coop_rate_evolution.png
        ├── pd_response_heatmap.png
        └── pd_strategy_4d.png
```

## How It Works

### Memory-1 stochastic policy

Each decision the LLM agent sees a history of past moves and chooses `C` or `D`.
We summarize the agent's behavior as a **memory-1 stochastic policy**:

```
π̂ = (pCC, pCD, pDC, pDD) ∈ [0, 1]^4
   = P(my C | opp last C), P(my D | opp last C),
     P(my C | opp last D), P(my D | opp last D)
```

The Nash equilibrium `(D, D)` has the memory-1 representation
`π_Nash = (0, 0, 0, 1)` — i.e. always defect regardless of opponent history.
We quantify convergence with:

- **L2 distance**: `‖π̂ − π_Nash‖_2`
- **KL divergence** (with 1e-6 smoothing)
- **Cooperation rate**: empirical fraction of `C` plays

### Reward design (3 reward functions)

| Reward | Range | Effect |
|--------|-------|--------|
| `reward_payoff` | [0.0, 1.0] | main signal: payoff in T/R/P/S |
| `reward_format` | {0.0, 0.2} | force `<action>C/D</action>` structured output |
| `reward_anti_overcoop` | [-0.3, 0.0] | penalty when opp last=D and I chose C |

The anti-over-cooperation reward specifically targets the LLM's tendency to
forgive defection (`pDC > 0`). It is the key lever that drives the
trained agent toward pure Defect.

### Opponent mix

| Opponent | Proportion | Role |
|----------|-----------:|------|
| AllD (Always Defect) | 50% | hard case, prevents over-cooperation collapse |
| TFT (Tit-for-Tat) | 25% | classical benchmark |
| AllC (Always Cooperate) | 15% | tests ability to exploit free-rider |
| GrimTrigger | 8% | unforgiving opponent |
| Random | 2% | noise injection |

### Curriculum: mixed-length episodes

Episodes are 5 / 20 / 50 rounds with weights (0.2 / 0.6 / 0.2) — a
curriculum that starts with short, easy-to-learn interactions and ends
with long-horizon strategic play.

## Verification Checklist

After running the pipeline, `analyze_strategy.py` evaluates 5 quantitative
checks:

| # | Criterion | Target | Expected Result |
|---|-----------|-------:|----------------:|
| F1 | L2(Nash) reduction | ≥ 40% | 1–10% (agent hits pure-D wall) |
| F2 | Cooperation rate ∈ [0.20, 0.45] | interval | 0.00 (out of interval) |
| F3 | Format compliance ≥ 95% | ≥ 95% | ✅ 100% |
| F4 | `pDD` ∈ [0.60, 0.95] | interval | 0.97 (slightly over) |
| F5 | Cooperation vs AllD ≤ 20% | ≤ 20% | ✅ 0% |

F1 / F2 / F4 not passing is **expected** — the agent collapses to pure
Always-Defect rather than reaching a mixed Nash. See
[Limitations](#limitations) for why.

## Customization

| Goal | What to change |
|------|---------------|
| Train longer / shorter | `--max_steps`, `--n_episodes` |
| Change opponent pool | edit `OPPONENT_MIX` in `src/pd_opponents.py` |
| Use a different base model | edit `MODEL_PATH` in `src/train_grpo_pd.py` |
| Encourage TFT-like cooperation | add a `reward_tft_shaping` to `src/pd_reward.py` |
| Bigger GPU (e.g. RTX 4090) | `--per_device_batch_size 8 --grad_accum 4` |
| CPU-only | `--per_device_batch_size 1 --grad_accum 32` |

## Limitations

1. **Pure-Strategy Convergence**: The agent collapses to pure Always-Defect
   instead of finding a mixed Nash. This is partly because our reward
   function rewards pure Defect exploitation against AllC (payoff 1.0),
   and there is no incentive to *occasionally* cooperate with TFT.

2. **No TFT shaping**: We deliberately omitted `reward_tft_shaping`
   (a +0.05 bonus when *both* cooperated last round). Adding it back
   would likely preserve TFT-like behavior and may produce a richer
   policy distribution.

3. **Limited opponent diversity**: 5 classical strategies; no LLM-LLM
   self-play, no population-level evolutionary dynamics.

4. **Single base model**: Only Qwen2-0.5B-Instruct tested. Larger
   models (e.g. Qwen2-7B) may exhibit qualitatively different
   cooperation profiles.

5. **Single seed**: All experiments use `seed=42` / `seed=123` / `seed=999`.
   Statistical significance testing across seeds is future work.

## Citation

If you use Nash-Grpo in academic work, please cite:

```bibtex
@misc{nash-grpo,
  title = {Nash-Grpo: GRPO for Iterated Prisoner's Dilemma Nash Convergence},
  year = {2026},
  howpublished = {\url{https://github.com/KBber/pd-grpo}}
}
```

## License

MIT License. See `LICENSE` for details.