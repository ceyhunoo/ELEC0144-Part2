# CODE MAP of figures.py
# Settings        reads the saved results (results/); trains nothing
# Learning curve  greedy policy scored on the validation sequences every 1,000 episodes, the rule-based controller
#                 on the same sequences, and the reward the exploring agent collected while training
# Policy map      learned action in every state (battery, request, decisions left); states the robot cannot
#                 reach are grey; cells outlined where the rule-based controller would choose differently
# AI use          Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder after train_agent.py:  python figures.py
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from robot_env import make_request_sequences, evaluate, N_DECISIONS
from q_agent import q_index, VAL_SEED, N_VAL_CURVE
from rule_based import rule_based
from exact_check import reachable_states

parser = argparse.ArgumentParser()
parser.add_argument('--charge-reward', type=float, default=-1.0)
args, _ = parser.parse_known_args()
tag = f'charge{int(args.charge_reward)}'
RESULTS = Path(__file__).resolve().parent / 'results'
Q = np.load(RESULTS / f'q_table_{tag}.npy')
matplotlib.rcParams.update({'font.size': 8})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw={'width_ratios': [1, 1.25]})


# %% Learning curve
with open(RESULTS / f'curve_{tag}.csv') as f:
    curve = list(csv.DictReader(f))
with open(RESULTS / f'history_{tag}.csv') as f:
    history = list(csv.DictReader(f))
rule_score = evaluate(rule_based, make_request_sequences(N_VAL_CURVE, VAL_SEED), args.charge_reward)['reward'].mean()
train_reward = np.array([float(h['total_reward']) for h in history])
window = 1000
moving = np.convolve(train_reward, np.ones(window) / window, mode='valid')
ax1.plot(np.arange(window, len(train_reward) + 1), moving, color='0.6', lw=1,
         label='while training (exploring), 1,000-episode mean')
ax1.plot([int(c['episode']) for c in curve], [float(c['val_avg_reward']) for c in curve], color='tab:blue',
         marker='o', ms=2, lw=1, label='greedy policy, validation sequences')
ax1.axhline(rule_score, color='tab:red', ls='--', lw=1, label='rule-based, same sequences')
ax1.set_xlabel('training episode')
ax1.set_ylabel('average total reward')
ax1.set_ylim(min(0, moving.min()) - 1, 34)
ax1.legend(fontsize=6, loc='lower right')
ax1.grid(alpha=0.3)
ax1.set_title('(a) Learning curve', fontsize=8)


# %% Policy map
rows = [(4, 1), (4, 0), (2, 1), (2, 0), (0, 1), (0, 0)]
reach = set(reachable_states())
grid = np.full((len(rows), N_DECISIONS), 3)          # 3 = unreachable
for i, (b, r) in enumerate(rows):
    for j, k in enumerate(range(N_DECISIONS, 0, -1)):
        if (b, r, k) in reach:
            grid[i, j] = int(np.argmax(Q[q_index((b, r, k))]))
cmap = ListedColormap(['#4C9F70', '#E1A33B', '#9DB4D3', '#E6E6E6'])   # Work, Charge, Wait, unreachable
ax2.imshow(grid, cmap=cmap, vmin=-0.5, vmax=3.5, aspect='auto')
letters = {0: 'W', 1: 'C', 2: 'Wt', 3: ''}
for i, (b, r) in enumerate(rows):
    for j, k in enumerate(range(N_DECISIONS, 0, -1)):
        ax2.text(j, i, letters[grid[i, j]], ha='center', va='center', fontsize=6)
        if grid[i, j] != 3 and grid[i, j] != rule_based((b, r, k)):
            ax2.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='black', lw=1.5))
ax2.set_xticks(range(N_DECISIONS), [str(k) for k in range(N_DECISIONS, 0, -1)])
ax2.set_yticks(range(len(rows)), [f'b={b}, r={r}' for b, r in rows])
ax2.set_xlabel('decisions left k')
ax2.set_title('(b) Learned action (W Work, C Charge, Wt Wait)', fontsize=8)
plt.tight_layout(pad=0.4)
plt.savefig(RESULTS / f'fig_task4_{tag}.png', dpi=250)
print(f'saved results/fig_task4_{tag}.png (rule-based on the validation sequences: {rule_score:.3f})')
