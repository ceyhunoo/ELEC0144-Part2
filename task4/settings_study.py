# CODE MAP of settings_study.py
# Settings     the chosen training settings, the one-at-a-time changes to them, the training seeds and the
#              validation sequences
# Study        trains one agent per setting and seed and scores its greedy policy on the validation sequences;
#              as a check only, also its exact expected reward and whether it is an optimal policy (exact_check.py)
# Summary      mean, lowest and highest validation reward of each setting over the seeds
# Save         results/settings_study.csv (one row per setting and seed), the evidence for the chosen settings
# AI use       Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder:  python settings_study.py   (about five minutes)
# Validation sequences (seed 1000) are separate from the evaluation sequences (seed 2026), which are
# only used by compare.py, so no setting is chosen on the sequences used to compare the controllers.
# Each setting is trained with five seeds: with a constant step size the Q-values keep moving a little, so
# one run can land on a slightly different policy where two actions are almost equally good.
import csv
import time
from pathlib import Path

import numpy as np

from robot_env import make_request_sequences, evaluate, EVAL_SEED
from q_agent import train, greedy_controller, q_index, SETTINGS, VAL_SEED
from rule_based import rule_based
from exact_check import policy_value, exact_q, GAMMA

N_VAL = 5000
SEEDS = [1, 2, 3, 4, 5]                               # seed 1 is the run used in the report (train_agent.py)
assert VAL_SEED not in SEEDS and EVAL_SEED not in SEEDS
val_sequences = make_request_sequences(N_VAL, VAL_SEED)
changes = [('chosen settings', {}),
           ('step size alpha 0.05', {'alpha': 0.05}),
           ('step size alpha 0.2', {'alpha': 0.2}),
           ('discount gamma 0.9', {'gamma': 0.9}),
           ('20,000 episodes', {'n_episodes': 20000}),
           ('100,000 episodes', {'n_episodes': 100000}),
           ('eps_min 0.1', {'eps_min': 0.1}),
           ('decay 1e-4 (faster)', {'decay': 1e-4})]
Q_STAR = exact_q(-1.0, GAMMA)
best_possible = policy_value(lambda s: int(np.argmax(Q_STAR[q_index(s)])), -1.0, GAMMA)


# %% Study
rule_score = float(evaluate(rule_based, val_sequences)['reward'].mean())
rows = [{'setting': 'rule-based controller (reference)', 'seed': '', 'val_avg_reward': rule_score,
         'exact_expected_reward': float(policy_value(rule_based, -1.0, GAMMA)), 'optimal_policy': False, 'seconds': 0.0}]
for name, change in changes:
    for seed in SEEDS:
        start = time.time()
        Q, *_ = train(seed=seed, **{**SETTINGS, **change})
        policy = greedy_controller(Q)
        score = float(evaluate(policy, val_sequences)['reward'].mean())
        exact = float(policy_value(policy, -1.0, GAMMA))   # check only: never used to choose a setting
        rows.append({'setting': name, 'seed': seed, 'val_avg_reward': score, 'exact_expected_reward': exact,
                     'optimal_policy': bool(np.isclose(exact, best_possible)), 'seconds': time.time() - start})
    print(f'{name:22s} done', flush=True)


# %% Summary
print(f'\nvalidation average reward over seeds {SEEDS} (rule-based on the same sequences: {rule_score:.3f})')
print(f'{"setting":22s} {"mean":>7s} {"lowest":>7s} {"highest":>7s}   optimal policy (check)')
for name, _ in changes:
    v = np.array([r['val_avg_reward'] for r in rows if r['setting'] == name])
    n_opt = sum(r['optimal_policy'] for r in rows if r['setting'] == name)
    print(f'{name:22s} {v.mean():7.3f} {v.min():7.3f} {v.max():7.3f}   {n_opt} of {len(SEEDS)} seeds')


# %% Save
out = Path(__file__).resolve().parent / 'results' / 'settings_study.csv'
out.parent.mkdir(exist_ok=True)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'\nbest possible expected reward {best_possible:.3f}; saved {out.name}')
