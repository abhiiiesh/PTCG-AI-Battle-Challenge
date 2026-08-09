1. 🏆 Competition Overview & Objective
Competition Name: Pokémon TCG AI Battle Challenge
Objective: Build an autonomous AI agent capable of playing the Pokémon Trading Card Game (TCG) against other submitted agents in a simulated environment.
Core Task: At each turn or decision state, your agent receives an observation of the game state and available options, and must return the optimal decision index (card to play, energy to attach, attack to use, Pokémon to switch, etc.).
2. 📜 Rules & Game Engine (cg Library)
Game Engine (cg):
The official simulation engine is written in optimized C++ and wrapped as a Python/C extension module (cg).
It simulates full Pokémon TCG mechanics: active/bench Pokémon, energy attachments, evolution, card draws, prize cards, stadium effects, and special conditions (poison, burn, sleep, paralysis, confusion).
Standard Game Rules:
Deck Size: Exactly 60 cards per deck.
Win Conditions:
Take all 6 Prize Cards.
Knock out the opponent's active Pokémon when they have no bench Pokémon remaining.
Opponent is unable to draw a card at the start of their turn (deck-out).
Turn Time Budget: Agents must make decisions within strict per-move time limits (~200ms recommended, hard limit enforced by Kaggle execution harness).
Turn Actions:
A single turn consists of multiple choice phases (SelectContext):
Play Basic Pokémon to Bench.
Evolve Pokémon (Stage 1 / Stage 2 / Mega ex).
Attach Energy (once per turn).
Play Trainer Cards (Items, Supporters, Tools, Stadiums).
Retreat Active Pokémon.
Use Pokémon Abilities.
Declare an Attack (ends the turn).
3. 📊 Datasets & Replay Files
The competition provides multiple dataset resources:

Game Replays (pokemon-tcg-ai-battle-episodes):
Contains real self-play and ladder battle logs released regularly (~5,000–35,000 episodes).
Formatted as compressed JSON files (.json, .gz).
Each episode contains full step-by-step game logs from start to finish, including choices made by winning and losing players.
Card Database (pokemon-tcg-ai-battle):
Over 1,267 unique cards across 19 expansions.
Contains detailed stats for every card (HP, move damage, energy costs, retreat costs, weaknesses, special abilities).
🎴 Card Pool Breakdown:
Total Pokémon: 1,805 rows (958 Basic, 618 Stage 1, 229 Stage 2).
Mega Pokémon ex: 54 unique high-stat Mega Pokémon.
Trainers & Energy: 82 Items, 61 Supporters, 28 Tools, 26 Stadiums, 12 Special Energy, 8 Basic Energy.
Common Deck Strategies: Mismagius-ex + Latias-ex + Munkidori + Scream Tail ex (Psychic Engine).
4. 🧠 Feature Representation & Architecture (Our Pipeline)
Our system (PTCGPolicyValueNet) converts raw engine states into vectorized neural inputs:

State Dimension (193-dim):
Prize differential, hand size, deck counts, active HP percentages, bench counts, total energy count on both sides.
Status effects (poisoned, burned, asleep, paralyzed, confused).
Key card presence in hand/active/bench (One-hot & feature embeddings).
SelectContext context type one-hot encodings.
Action Dimension (48-dim):
Option types (ATTACK, EVOLVE, ABILITY, PLAY, ATTACH, RETREAT, etc.).
Target slot, in-play index, area type, special condition, card ID indicators.
Total Input Feature Dimension: 241-dim (193 state + 48 action).
5. 🥇 Evaluation & Leaderboard Mechanics
Kaggle Ladder / ELO Rating:
Submissions play continuous head-to-head matches against other participating agents on Kaggle.
Agents are ranked via a dynamic ELO rating system.
Internal Validation & Promotion Gate:
Winner-Only Behavioral Cloning: Training excludes loser moves to prevent learning bad play styles.
League Arena: Checkpoints play head-to-head matches locally against each other and historical baselines.
Strict Dethroning Protocol: A candidate model can only overwrite best_model.pt if it plays a 100-game head-to-head match and satisfies:
Win rate 
≥
55
%
≥55%
Wilson Score 95% Confidence Interval lower bound 
>
50
%
>50%
≥
20
≥20 decisive (non-draw) games.
🔗 Key Links & References
Official Competition Page: Kaggle - Pokémon TCG AI Battle (Access via Kaggle Competitions tab)
Official Data Input Directory: /kaggle/input/pokemon-tcg-ai-battle
Episode Replay Datasets: /kaggle/input/pokemon-tcg-ai-battle-episodes-*
Baseline Repository / cg Library: Included in your competition dataset under ptcg-v2-agent.