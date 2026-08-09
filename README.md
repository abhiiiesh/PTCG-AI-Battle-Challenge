# PTCG AI Battle Challenge — V40.1 TPU Hybrid RL Notebook

This repository is focused on building a competitive Kaggle agent for **The Pokémon Company - PTCG AI Battle Challenge**. The current primary notebook is a V40.1-style hybrid reinforcement-learning/self-play pipeline designed to protect the best known model while iterating toward stronger leaderboard scores.

## Primary objective

Our goal is to move beyond the current 200–400 ELO band, recover and exceed the prior 464.2 ELO benchmark, and iterate toward the current top public leaderboard cluster. Based on the screenshot provided on 2026-08-09, the visible leaders are roughly 1134–1224 ELO with rank 1 at 1223.7, so 1200+ is the benchmark to chase. A 1200 ELO result cannot be guaranteed from offline code alone; it requires repeated Kaggle submissions, replay ingestion, arena validation, and controlled tuning.

## Notebooks

- `ptcg_v40_1_tpu_hybrid_rl.ipynb` — **recommended current notebook**. It documents the V40.1 competition plan and contains the TPU training, winner-only behavioural cloning, dual-head policy/value network, rich Monte Carlo returns, prioritized self-play/KL distillation, league arena, Wilson confidence promotion gate, and submission packaging flow.
- `ptcg_v4_tpu_training.ipynb` — previous experimental notebook retained as a baseline/reference snapshot.

## V40.1 pipeline

```text
Replay Episodes ──> Winner-Only Behavioral Cloning
                         │
                         ▼
               Dual-Head PTCGPolicyValueNet
               (Policy Head + Value Head)
                         │
                         ▼
          70/30 Self-Play + KL Distillation
          (hard pairs + search distributions)
                         │
                         ▼
        League Arena + Wilson CI Promotion Gate
                         │
                         ▼
               Protected best_model.pt
```

## What the notebook is built to do

1. Locate and copy the official `cg/` game-engine package from mounted Kaggle inputs.
2. Build and package a legal 60-card deck for the agent.
3. Parse public replay episodes and keep winner-only action examples.
4. Train a dual-head `PTCGPolicyValueNet` with policy ranking loss and SmoothL1 value loss.
5. Use rich Monte Carlo returns that include discount, prize advantage, board advantage, and tempo signals.
6. Generate hard self-play/KL distillation data with fixed candidate shapes to reduce TPU/XLA recompilation stalls.
7. Run a local league arena and only promote candidates that pass the direct head-to-head Wilson confidence gate.
8. Discover prior model artifacts from `/kaggle/input`, `/kaggle/working`, or the repository using `best_model.pt`, `best_model.net`, `policy_net.pt`, and `prev_policy_net.pt` names.
9. Package `main.py`, `deck.csv`, `deck.pkl`, `policy_net.pt`, and the `cg/` runtime into `submission.tar.gz`.

## Required from your side

| Input | Why it matters | Required? |
|---|---|---|
| Kaggle competition dataset `pokemon-tcg-ai-battle` | Card data and environment assets | Yes |
| Public runtime dataset [`abhiiiish/ptcg-v2-agent`](https://www.kaggle.com/datasets/abhiiiish/ptcg-v2-agent) | Required compiled game simulator runtime (`cg/`) | Yes |
| Public replay dataset [`kaggle/pokemon-tcg-ai-battle-episodes-2026-08-08`](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-2026-08-08) or newer | Main training signal for winner-only BC and hard-negative mining | Strongly recommended |
| Previous champion model ([`best_model.pt`](https://github.com/abhiiiesh/PTCG-AI-Battle-Challenge/blob/main/best_model.pt), [`policy_net.pt`](https://github.com/abhiiiesh/PTCG-AI-Battle-Challenge/blob/main/policy_net.pt), `best_model.net`, or `prev_policy_net.pt`) | Allows cross-session champion protection instead of restarting from scratch; the notebook can download the public GitHub `.pt` files when Kaggle internet is enabled | Strongly recommended |
| Kaggle TPU v5e-8 session | Needed for practical neural-network training speed | Recommended |
| Live Kaggle leaderboard results after each submission | Required to decide whether to adjust blend, deck, search, or promotion thresholds | Yes for final tuning |

## Recommended execution plan

1. Run `ptcg_v40_1_tpu_hybrid_rl.ipynb` unchanged for Phase 1 baseline verification.
2. Confirm self-play is not collapsing into draws and that the Wilson promotion gate blocks regressions.
3. Submit the packaged model and record live ELO/win-rate behavior.
4. Only after a protected baseline is established, run one controlled change at a time: 50/50 blend, then 20/80 blend, larger replay windows, richer hard-negative mining, and finally tighter MCTS/search budgets.

## Prior model handling

The notebook now checks mounted Kaggle inputs first, then `/kaggle/working`, then the repository checkout, and finally downloads the public GitHub artifacts you provided when internet is enabled:

- `https://github.com/abhiiiesh/PTCG-AI-Battle-Challenge/blob/main/best_model.pt`
- `https://github.com/abhiiiesh/PTCG-AI-Battle-Challenge/blob/main/policy_net.pt`

For the most reproducible Kaggle run, still prefer attaching these model files as a Kaggle dataset, because competition notebooks may have internet disabled depending on settings.
