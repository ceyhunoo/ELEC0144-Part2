# CODE MAP of train_agent.py
# Settings        the charge reward (-1, or -4 for 4d); the training settings and seeds come from q_agent.py
# Train           Q-learning for 50,000 episodes; the greedy policy scored on 2,000 validation sequences every
#                 1,000 episodes (learning curve)
# Policy          the learned greedy action in every state visited in training, printed as a table
# Worked updates  the first update (episode continues) and the last update (episode ends) of episode 500
# Save            Q-table, visit counts, history, learning curve and worked updates in results/
# AI use          Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder:  python train_agent.py   (add --charge-reward -4 for the 4d exploration)
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from robot_env import make_request_sequences, ACTION_NAMES, N_DECISIONS
from q_agent import train, q_index, SETTINGS, TRAIN_SEED, VAL_SEED, N_VAL_CURVE

parser = argparse.ArgumentParser()
parser.add_argument('--charge-reward', type=float, default=-1.0)
args, _ = parser.parse_known_args()
tag = f'charge{int(args.charge_reward)}'                # file names: charge-1, charge-4 (whole numbers only)
RESULTS = Path(__file__).resolve().parent / 'results'
RECORD_EPISODE = 500      # an early episode (epsilon about 0.94), so its updates still change the estimates


# %% Train
val_sequences = make_request_sequences(N_VAL_CURVE, VAL_SEED)
Q, visits, history, curve, recorded = train(seed=TRAIN_SEED, charge_reward=args.charge_reward,
                                            val_sequences=val_sequences, val_every=1000,
                                            record_episode=RECORD_EPISODE, **SETTINGS)
print(f'charge reward {args.charge_reward}: {SETTINGS["n_episodes"]} episodes, {int(visits.sum())} decisions, '
      f'{sum(h["explored"] for h in history)} of them exploring; final epsilon {history[-1]["epsilon"]:.4f}')
failed = np.array([h['failed'] for h in history])
print(f'training episodes ending in a failure: {failed.sum()} of {len(failed)} '
      f'(first 1,000: {failed[:1000].sum()}; last 10,000: {failed[-10000:].sum()})')
print(f'greedy policy on {N_VAL_CURVE} validation sequences: average reward {curve[-1]["val_avg_reward"]:.3f}')


# %% Policy
letters = {0: 'W', 1: 'C', 2: '.'}
print('\nlearned greedy action (W = Work, C = Charge, . = Wait, - = never visited), decisions left 12 ... 1')
for b in (4, 2, 0):
    for r in (1, 0):
        acts = [letters[int(np.argmax(Q[q_index((b, r, k))]))] if visits[q_index((b, r, k))].sum() > 0 else '-'
                for k in range(N_DECISIONS, 0, -1)]
        print(f'  battery {b}, request {r}: ' + ' '.join(acts))


# %% Worked updates
continuing = next(u for u in recorded if not u['done'])      # first update of the episode
ending = recorded[-1]                                         # the update on the step that ends it
assert ending['done']
for name, u in (('episode continues', continuing), ('episode ends', ending)):
    print(f'\n{name} (episode {RECORD_EPISODE}, learning step {u["step"]}): state {u["state"]}, '
          f'action {ACTION_NAMES[u["action"]]} ({"explored" if u["explored"] else "greedy"}), '
          f'reward {u["reward"]:+g}, next state {u["next_state"]}')
    if u['done']:
        print(f'  target = reward = {u["target"]:.4f}')
    else:
        print(f'  target = {u["reward"]:+g} + {SETTINGS["gamma"]:g} x {u["best_next_q"]:.4f} = {u["target"]:.4f}')
    print(f'  Q = {u["old_q"]:.4f} + {SETTINGS["alpha"]:g} x ({u["target"]:.4f} - {u["old_q"]:.4f}) = {u["new_q"]:.4f}')


# %% Save
RESULTS.mkdir(exist_ok=True)
np.save(RESULTS / f'q_table_{tag}.npy', Q)
np.save(RESULTS / f'visits_{tag}.npy', visits)
for name, rows in (('history', history), ('curve', curve)):
    with open(RESULTS / f'{name}_{tag}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
plain = lambda u: {k: (list(v) if isinstance(v, tuple) else v) for k, v in u.items()}
(RESULTS / f'worked_updates_{tag}.json').write_text(json.dumps(
    {'settings': SETTINGS, 'seed': TRAIN_SEED, 'episode': RECORD_EPISODE,
     'continuing': plain(continuing), 'ending': plain(ending)}, indent=2))
print(f'\nsaved results/q_table_{tag}.npy, visits, history, curve and worked updates')
