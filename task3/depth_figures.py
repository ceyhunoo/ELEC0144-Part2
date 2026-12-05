# CODE MAP of depth_figures.py
# Settings   reads task3/results/depth_results.json (written by depth_experiment.py); runs no network
# Recall     recall per category for RGB, depth and RGB + depth, validation frames (left) and test frames (right);
#            the shape group (bowl, mug, plate) and the appearance group (cans, bottle) side by side
# AI use     Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the repo folder after depth_experiment.py:  python task3/depth_figures.py
import json

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from t3_common import RESULTS_DIR

results = json.loads((RESULTS_DIR / 'depth_results.json').read_text())
order = results['question_groups']['shape'] + results['question_groups']['appearance']
INPUTS = [('rgb', 'RGB', 'tab:blue'), ('depth', 'depth', 'tab:orange'), ('rgb+depth', 'RGB + depth', 'tab:green')]
matplotlib.rcParams.update({'font.size': 8})


# %% Recall
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
x = np.arange(len(order))
width = 0.27
for ax, split, title in ((axes[0], 'val', 'validation, 11 objects'), (axes[1], 'test', 'test, 6 unseen objects')):
    for i, (key, label, colour) in enumerate(INPUTS):
        ax.bar(x + (i - 1) * width, [results[split][key]['recall'][c] for c in order], width, color=colour,
               label=label)
    balanced = ', '.join(f'{label} {100 * results[split][key]["balanced_accuracy"]:.1f}' for key, label, _ in INPUTS)
    ax.set_title(f'{title}\nbalanced accuracy (%): {balanced}', fontsize=7)
    ax.axvline(2.5, color='0.5', lw=0.8, ls=':')
    ax.text(1, 1.04, 'shape group', ha='center', fontsize=7, color='0.3')
    ax.text(4, 1.04, 'appearance group', ha='center', fontsize=7, color='0.3')
    ax.set_xticks(x, [c.replace('_', '\n') for c in order])
    ax.set_ylim(0, 1.12)
    ax.grid(axis='y', alpha=0.3)
axes[0].set_ylabel('recall (share of frames right)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=7, frameon=False)
plt.tight_layout(pad=0.4, rect=(0, 0.07, 1, 1))
plt.savefig(RESULTS_DIR / 'fig_depth_results.png', dpi=250)
print('saved task3/results/fig_depth_results.png')
