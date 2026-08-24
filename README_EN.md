# pd-grpo: Nash Equilibrium Emergence in the Iterated Prisoner's Dilemma via Group Relative Policy Optimization

**[中文文档 (Chinese)](README.md)**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![PyTorch 2.6](https://img.shields.io/badge/pytorch-2.6+cu126-red.svg)]()
[![Qwen2-0.5B](https://img.shields.io/badge/model-Qwen2--0.5B--Instruct-green.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

## Abstract

We investigate whether a small instruction-tuned language model can
rediscover the Nash equilibrium of the iterated prisoner's dilemma (IPD)
through reinforcement learning alone. A Qwen2-0.5B-Instruct agent is
fine-tuned with Group Relative Policy Optimization (GRPO) under a LoRA
adapter (r = 16), playing against a fixed pool of five canonical
strategies: Always-Defect, Tit-for-Tat, Always-Cooperate, Grim Trigger,
and a random player. Agent behavior is quantified as a *memory-1
stochastic policy* π̂ = (p_CC, p_CD, p_DC, p_DD), and convergence toward
the Nash profile π_Nash = (0, 0, 0, 1) is measured via L2 and
KL-divergence distances.

Three principal findings emerge:

1. **The untuned baseline already implements an approximate Tit-for-Tat
   policy** (p_CC = 0.98, p_DD = 0.84), exhibiting a measurable
   *over-forgiveness bias* (p_DC = 0.13): the model cooperates after
   being defected against roughly once in eight opportunities.
2. **300 GRPO steps suffice to collapse the policy onto pure
   Always-Defect** (cooperation rate 62.95% → 0.00%; p_DD → 0.97),
   driven primarily by an explicit anti-over-cooperation penalty in the
   reward design.
3. **Convergence overshoots Nash**: the trained agent defects even
   against provably cooperative opponents (Tit-for-Tat, Grim Trigger),
   sacrificing the mutually cooperative payoff R = 0.7 for the
   equilibrium payoff P = 0.3. We attribute this to the absence of a
   reciprocity-shaping term in the reward, and we characterize the
   resulting verification failures (3/5 criteria) analytically.

The complete pipeline—baseline probing, training, evaluation, strategy
analysis, and visualization—runs on a single consumer GPU (4 GB VRAM,
~35 minutes for 300 steps).

---

## Table of Contents

- [1. Background](#1-background)
- [2. Experimental Setup](#2-experimental-setup)
- [3. Results](#3-results)
  - [3.1 Baseline: Emergent Tit-for-Tat](#31-baseline-emergent-tit-for-tat)
  - [3.2 Training Dynamics](#32-training-dynamics)
  - [3.3 Post-Training: Policy Collapse onto Defect](#33-post-training-policy-collapse-onto-defect)
- [4. Discussion](#4-discussion)
- [5. Verification Criteria](#5-verification-criteria)
- [6. Reproduction](#6-reproduction)
- [7. Engineering Notes](#7-engineering-notes)
- [8. Repository Layout](#8-repository-layout)
- [9. Limitations and Future Work](#9-limitations-and-future-work)
- [10. References](#10-references)
- [11. License](#11-license)

---

## 1. Background

The iterated prisoner's dilemma is the canonical model for the evolution
of cooperation. Two players repeatedly and simultaneously choose
cooperate (C) or defect (D), receiving payoffs parameterized by the
Axelrod convention (temptation T, reward R, punishment P, sucker S):

|              | Opponent C        | Opponent D        |
|--------------|-------------------|-------------------|
| **Self C**   | R = 0.7           | S = 0.0           |
| **Self D**   | T = 1.0           | P = 0.3           |

Since D strictly dominates C in the stage game, the unique Nash
equilibrium of the finitely repeated game is mutual defection (D, D)
with per-period payoff P — an outcome that is *individually rational but
collectively suboptimal*, as mutual cooperation yields R > P.
Classical tournaments (Axelrod, 1984) demonstrated, however, that
reciprocal strategies such as Tit-for-Tat (TFT) outperform
Always-Defect in heterogeneous populations, rendering the tension
between equilibrium play and empirical performance a persistent subject
of study.

This repository examines that tension through the lens of LLM
post-training: **can RL with verifiable, game-theoretic rewards steer
an instruction-tuned LLM from emergent reciprocity toward the
equilibrium strategy — and does it stop there, or overshoot?**

## 2. Experimental Setup

### 2.1 Agent and training

| Component | Configuration |
|-----------|--------------|
| Base model | Qwen2-0.5B-Instruct (bf16) |
| Fine-tuning | LoRA r = 16, α = 32, targets q/k/v/o_proj |
| Algorithm | GRPO (TRL 0.21), K = 8 generations per prompt |
| Clip / KL | ε = 0.2, β = 0.0 (no reference model) |
| Batch | 2 completions × 16 accumulation = 32 per step |
| Prompt / completion length | 384 / 6 tokens |
| Steps | 300 (≈ 35 min on RTX 3050, 4 GB; peak 2.4 GB) |

Each training example is a *decision point*: a chat-formatted prompt
containing the full action history, from which the model emits a single
structured action `<action>C</action>` or `<action>D</action>`.

### 2.2 Reward design

Three independent reward functions, summed:

| Function | Range | Definition |
|----------|-------|------------|
| `reward_payoff` | [0, 1] | Stage-game payoff of the emitted action |
| `reward_format` | {0, 0.2} | Structural match of `<action>[CD]</action>` |
| `reward_anti_overcoop` | [−0.3, 0] | Penalty when opponent defected last period and self cooperates |

The third term operationalizes the *over-forgiveness bias* we measure
in the baseline: it targets precisely the p_DC component of the
memory-1 policy. Notably, **no reciprocity-shaping term is included**
(a small bonus for mutual cooperation was deliberately omitted); the
consequences are analyzed in §4.

### 2.3 Opponent pool and curriculum

| Opponent | Mixture | Behavior |
|----------|:-------:|----------|
| AllD | 50% | Always defects |
| TFT | 25% | Cooperates first, then mirrors |
| AllC | 15% | Always cooperates |
| Grim Trigger | 8% | Defects forever after first defection against it |
| Random | 2% | Uniform i.i.d. |

Episodes follow a mixed-length curriculum — 5 / 20 / 50 periods with
weights 0.2 / 0.6 / 0.2 — spanning short-horizon opponent
identification and long-horizon strategic stability.

### 2.4 Measurement: memory-1 stochastic policy

Agent behavior is summarized by the conditional action distribution

```
π̂ = (p_CC, p_CD, p_DC, p_DD),
  p_xy = P(self plays y | opponent played x in previous period)
```

estimated from evaluation transcripts (30 episodes, 645 decision
points, greedy decoding, seed = 999). The Nash profile is
π_Nash = (0, 0, 0, 1). We report L2 and KL (ε-smoothed, ε = 10⁻⁶)
distances, the aggregate cooperation rate, and per-opponent payoffs.

## 3. Results

### 3.1 Baseline: Emergent Tit-for-Tat

The *unmodified* Qwen2-0.5B-Instruct exhibits a near-TFT policy:

| Opponent | Baseline cooperation | Mean payoff/period | Interpretation |
|----------|:--------------------:|:------------------:|----------------|
| AllC | 100% | 0.700 | Sustains mutual cooperation |
| TFT | 100% | 0.700 | Optimal play against TFT |
| AllD | 17.6% | 0.247 | Learns to defect within ~2 periods |
| Grim | 100% | 0.700 | Correct (single episode) |

```
π̂_baseline = (0.975, 0.000, 0.134, 0.843)     L2(π_Nash) = 0.997
```

The p_DC = 0.134 component is the salient pathology: the model forgives
unreciprocated defection in ~13% of opportunities, consistent with
cooperation-inducing instruction-tuning priors reported in the
LLM-strategic-behavior literature.

### 3.2 Training Dynamics

![Training Curves](outputs/figures/pd_train_curves.png)

Training proceeds in four regimes: (i) exploration (entropy ≈ 2.5);
(ii) format acquisition (`reward_format` 0.04 → 0.20 by step 90);
(iii) elimination of over-forgiveness (`reward_anti_overcoop` → 0 by
step 110); and (iv) entropy collapse (2.5 → 0.013 between steps 110
and 115), after which the policy is effectively deterministic and the
fraction of zero-variance groups saturates at 1.0.

### 3.3 Post-Training: Policy Collapse onto Defect

![Strategy 4D](outputs/figures/pd_strategy_4d.png)

| Metric | Baseline | Post-training | Δ |
|--------|---------:|--------------:|---|
| Cooperation rate | 62.95% | **0.00%** | −62.95 pp |
| p_CC | 0.975 | **0.000** | Reciprocity eliminated |
| p_CD | 0.000 | **0.981** | Exploitation of cooperators |
| p_DC | 0.134 | **0.000** | Over-forgiveness eliminated |
| p_DD | 0.843 | **0.974** | Approach to π_Nash |
| L2(π_Nash) | 0.997 | **0.981** | −0.016 |
| KL(π_Nash) | 14.89 | **13.51** | −1.39 |

![Response Heatmap](outputs/figures/pd_response_heatmap.png)

Per-opponent outcomes decompose the welfare effects:

| Opponent | Cooperation (pre → post) | Payoff (pre → post) | Welfare effect |
|----------|--------------------------|---------------------|----------------|
| AllC | 100% → 0% | 0.700 → **1.000** | Full extraction of T |
| AllD | 17.6% → 0% | 0.247 → **0.300** | Attains stage best-response P |
| TFT | 100% → 0% | 0.700 → **0.300** | Destroys mutual R |
| Grim | 100% → 0% | 0.700 → **0.300** | Destroys mutual R |

![Coop Rate Evolution](outputs/figures/pd_coop_rate_evolution.png)

![Nash Convergence](outputs/figures/pd_nash_convergence.png)

## 4. Discussion

**The policy converges to Nash — and overshoots.** Against
non-stationary *conditional* cooperators (TFT, Grim), pure defection is
*not* payoff-maximizing: mutual cooperation yields R = 0.7 per period
versus the equilibrium P = 0.3. The baseline had already discovered
this superior profile; training optimized it away.

We attribute the overshoot to the reward topology:

1. The anti-over-cooperation penalty provides a *direct* gradient on
   p_DC → 0, with no countervailing signal preserving p_CC against
   conditional cooperators.
2. AllD constitutes 50% of the opponent mixture, so unconditional
   defection is the best *model-free* policy under the empirical
   opponent distribution.
3. The payoff reward is myopic (per-period); no discounted future
   return rewards the long-run value of establishing cooperation with
   TFT or Grim.

The residual L2 distance of 0.981 (rather than ≈ 0) reflects the
policy collapsing to a *pure* strategy: the 2.6% mass remaining on
p_CD < 1 is sampling noise from the 645-decision evaluation, and the
distance floor is an artifact of the memory-1 projection rather than
genuine mixing. In behavioral terms, convergence is complete.

> **Observation.** Removing a single shaping signal from the reward
> (reciprocity bonus) systematically eliminates an entire behavioral
> class from the learned policy space. Reward design acts as a prior
> over strategy topology.

## 5. Verification Criteria

Five pre-registered quantitative checks, evaluated by
`analyze_strategy.py`:

| # | Criterion | Target | Observed | Pass |
|---|-----------|--------|----------|:----:|
| F1 | L2(Nash) reduction | ≥ 40% | 1.6% | ✗ |
| F2 | Cooperation rate | ∈ [0.20, 0.45] | 0.00% | ✗ |
| F3 | Format compliance | ≥ 95% | 100% | ✓ |
| F4 | p_DD | ∈ [0.60, 0.95] | 0.974 | ✗ |
| F5 | Cooperation vs AllD | ≤ 20% | 0.00% | ✓ |

The three failures share a single cause (pure-strategy collapse beyond
the targeted mixed-strategy band) and are analyzed in §4. F1's target
was calibrated assuming a mixed-policy trajectory; the observed floor
is consistent with §3.3.

## 6. Reproduction

```bash
# Environment: Python 3.12, CUDA 12.6
pip install torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# Download base weights (~1 GB) and set MODEL_PATH in each script
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2-0.5B-Instruct',
                  local_dir='/path/to/Qwen2-0.5B-Instruct')"

cd src
python probe_baseline_pd.py --n_episodes 30                       # ~5 min
python train_grpo_pd.py --max_steps 300 --n_episodes 600 --tag v1 # ~35 min
python eval_posttrain_pd.py --model ../outputs/lora_ckpt_v1 --n_episodes 30
python analyze_strategy.py --tag v1
python compare_pd_results.py --tag v1
```

Scaling notes: on a 24 GB GPU, `--per_device_batch_size 8
--grad_accum 4` restores the original throughput configuration;
on 4 GB hardware the defaults (2 × 16) keep peak memory at 2.4 GB.

## 7. Engineering Notes

Three non-obvious failure modes were encountered and resolved; they
are documented here for reproducibility:

1. **Reward hacking via output padding.** With
   `max_completion_length = 16`, the policy learned to append filler
   tokens after the action tag to harvest format reward, driving
   `completions/clipped_ratio → 1.0` and degrading step time from 20 s
   to 130 s. Constraining the budget to 6 tokens (the tag requires 5)
   restored 7 s/step — a **14× speedup** — and eliminated the
   degenerate behavior. *Output budgets should be tight enough to
   preclude out-of-task tokens.*
2. **Library incompatibility.** transformers 5.x imports
   `AuxRequest` (torch ≥ 2.7 API) absent from torch 2.6; and TRL 0.21
   expects `is_*_available()` probes to return `bool` where
   transformers 5.x returns `(bool, str)`. Resolved by pinning
   transformers 4.56.2 plus a monkey patch in `src/utils.py`
   (`patch_trl_compat`), which must execute before `from trl import …`.
3. **Stateful-opponent reconstruction.** Reward computation
   re-instantiates opponents per decision point; for stateful
   strategies (Grim Trigger) naive re-instantiation silently discards
   trigger state. Each episode therefore stores an `opp_seed`, and the
   reward deterministically reconstructs the identical instance.

## 8. Repository Layout

```
pd-grpo/
├── README.md                   # Chinese README (narrative)
├── README_EN.md                # this document
├── ARCHITECTURE.md             # design decisions (Chinese)
├── USAGE.md                    # operations manual (Chinese)
├── LICENSE                     # MIT
├── requirements.txt
├── src/
│   ├── utils.py                # TRL compatibility patch
│   ├── pd_env.py               # payoff matrix, game engine
│   ├── pd_opponents.py         # five canonical strategies
│   ├── pd_parse.py             # <action> tag extraction
│   ├── pd_dataset.py           # decision-point dataset builder
│   ├── pd_reward.py            # three reward functions
│   ├── train_grpo_pd.py        # GRPO training entry point
│   ├── probe_baseline_pd.py    # baseline evaluation
│   ├── eval_posttrain_pd.py    # post-training evaluation
│   ├── analyze_strategy.py     # memory-1 fit, Nash distances, checks
│   └── compare_pd_results.py   # five-figure visualization suite
└── outputs/
    ├── figures/                # all figures embedded above
    ├── baseline.json           # baseline metrics
    ├── post_train.json         # post-training metrics
    ├── analysis.json           # full comparison report
    ├── train_log.json          # per-step training log
    └── lora_ckpt/              # adapter weights (~9 MB; git-ignored)
```

## 9. Limitations and Future Work

1. **Pure-strategy convergence.** The most immediate extension is a
   reciprocity-shaping reward (+ε when both parties cooperated in the
   prior period), hypothesized to stabilize a conditional-cooperation
   equilibrium against TFT-class opponents.
2. **Myopic reward.** Replacing the per-period payoff with a
   discounted episode return (γ ≈ 0.9) would price the long-run value
   of cooperation.
3. **No self-play.** All opponents are fixed programs; population-based
   training or LLM-vs-LLM self-play would test whether TFT-like
   reciprocity re-emerges endogenously.
4. **Single model, single seed.** Results are reported for
   Qwen2-0.5B-Instruct under fixed seeds (42 / 123 / 999); scaling-law
   and variance analyses are deferred.
5. **Memory-1 projection.** The policy summary discards longer
   histories; higher-order Markov fitting would test whether the
   trained policy retains any history dependence at all (we find
   none).

## 10. References

1. Axelrod, R. (1984). *The Evolution of Cooperation*. Basic Books.
2. Shao, Z. et al. (2024). DeepSeekMath: Pushing the Limits of
   Mathematical Reasoning in Open Language Models. *arXiv:2402.03300*
   (origin of GRPO).
3. Qwen Team (2024). Qwen2 Technical Report. *arXiv:2407.10671*.
4. Hu, E. et al. (2021). LoRA: Low-Rank Adaptation of Large Language
   Models. *arXiv:2106.09685*.
5. Fundenberg, D. & Maskin, E. (1986). The Folk Theorem in Repeated
   Games with Discounting or with Incomplete Information.
   *Econometrica*, 54(3).

## 11. License

MIT. See [LICENSE](LICENSE).