# PTCG AI Battle Challenge Kaggle Notebook

This repository contains a Kaggle-ready notebook for **The Pokémon Company - PTCG AI Battle Challenge**. The notebook builds a complete Simulation Category agent package and includes a methodology summary that can be used as a starting point for the Strategy Category write-up.

## Notebook

- `ptcg_kaggle_competition_agent.ipynb` — recommended notebook for Kaggle submission development.
- `ptcg_v4_tpu_training.ipynb` — previous experimental TPU training notebook kept for reference.

## What the new notebook does

1. Discovers mounted Kaggle datasets under `/kaggle/input` instead of depending on one fixed dataset slug.
2. Copies the official `cg/` simulator package into the submission agent directory when present.
3. Writes synchronized `deck.csv` and `deck.pkl` files for a 60-card fallback deck.
4. Builds compact state/action features for every legal action.
5. Optionally trains a PyTorch pairwise ranker from winner-only replay actions when replay episodes are attached.
6. Writes a robust `main.py` agent with deterministic heuristic fallback if no neural weights are available.
7. Packages `submission.tar.gz` and emits `strategy_summary.md` for competition documentation.

## Kaggle usage

1. Create a Kaggle notebook for the Simulation competition.
2. Attach the competition dataset, the baseline/runtime dataset that contains `cg/`, and any public episode replay datasets.
3. Upload or copy `ptcg_kaggle_competition_agent.ipynb` into Kaggle.
4. Run all cells.
5. Submit `/kaggle/working/submission.tar.gz` to the Simulation leaderboard.
6. Use `/kaggle/working/agent/strategy_summary.md` as the first draft of the Strategy Category methodology, then add live validation results and analysis.

The notebook is intentionally safe-by-default: even if episode parsing or neural training is skipped, the packaged agent still runs using heuristic action selection.
