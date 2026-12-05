# CODE MAP of figures.py
# Settings          reads the saved results (task3/results/); runs no network
# Validation curves  validation balanced accuracy after every epoch, all four training runs in one plot
# Confusion         test confusion matrices of the two chosen models
# Hardest object    the test object with the lowest share of correct frames (mean over both networks), one frame
#                   per video, next to the first four training objects of its category and of the category it was
#                   taken for; its name is saved in hardest_object.json
# AI use            Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the repo folder after evaluate.py:  python task3/figures.py
import csv
import json

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

from t3_common import read_frames, class_names, pad_to_square, DATA_DIR, RESULTS_DIR

NETWORKS = ['resnet18', 'mobilenet_v2']
LABELS = {'resnet18': 'ResNet-18', 'mobilenet_v2': 'MobileNetV2'}
names = class_names()
results = json.loads((RESULTS_DIR / 'test_results.json').read_text())
matplotlib.rcParams.update({'font.size': 8})


# %% Validation curves
fig, ax = plt.subplots(figsize=(3.6, 2.3))
colours = {'resnet18': 'tab:blue', 'mobilenet_v2': 'tab:orange'}
for net in NETWORKS:
    for mode, style, text in (('finetune', '-', 'all layers'), ('frozen', '--', 'new layer only')):
        with open(RESULTS_DIR / f'{net}_{mode}_s2026_history.csv') as f:
            rows = list(csv.DictReader(f))
        ax.plot([int(r['epoch']) for r in rows], [float(r['val_balanced_accuracy']) for r in rows],
                style, marker='o', ms=2.5, color=colours[net], label=f'{LABELS[net]}, {text}')
ax.set_xlabel('epoch')
ax.set_ylabel('validation balanced accuracy')
ax.grid(alpha=0.3)
ax.legend(fontsize=6.5, loc='upper right', ncol=1, framealpha=0.9)
ax.set_ylim(0.78, 0.99)
plt.tight_layout(pad=0.3)
plt.savefig(RESULTS_DIR / 'fig_validation_curves.png', dpi=250)


# %% Confusion
short = ['bowl', 'mug', 'plate', 'food can', 'soda can', 'bottle']
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
for ax, net in zip(axes, NETWORKS):
    c = np.array(results[net]['test_confusion'])
    share = c / c.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if c[i, j]:
                ax.text(j, i, c[i, j], ha='center', va='center', fontsize=7,
                        color='white' if share[i, j] > 0.5 else 'black')
    ax.set_xticks(range(len(names)), short, rotation=45, ha='right')
    ax.set_yticks(range(len(names)), short)
    ax.set_xlabel('predicted')
    ax.set_title(f'{LABELS[net]}: test accuracy {results[net]["test_accuracy"]:.3f}')
axes[0].set_ylabel('true (test object)')
plt.tight_layout(pad=0.3)
plt.savefig(RESULTS_DIR / 'fig_test_confusion.png', dpi=250)


# %% Hardest object
test_rows, train_rows = read_frames('test'), read_frames('train')
hardest = min(results['test_objects'],
              key=lambda o: np.mean([results[n]['per_object'][o]['share_correct'] for n in NETWORKS]))
true_c = names.index(results[NETWORKS[0]]['per_object'][hardest]['true'])
row = sum(np.array(results[n]['test_confusion'])[true_c] for n in NETWORKS)
row[true_c] = -1
confused_c = int(row.argmax())                       # the category it was most often taken for


def middle_frame(obj, video=None):
    rows = [r for r in test_rows + train_rows if r['object'] == obj and (video is None or r['video'] == video)]
    return rows[len(rows) // 2]


def first_objects(c, k=4):
    objs = sorted({r['object'] for r in train_rows if r['label'] == c}, key=lambda o: int(o.rsplit('_', 1)[1]))
    return objs[:k]


panels = [(middle_frame(hardest, v), f'{hardest}\nvideo {v}') for v in sorted({r['video'] for r in test_rows})]
panels += [(middle_frame(o, '2'), o) for o in first_objects(true_c) + first_objects(confused_c)]
fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 1.0))
for ax, (r, title) in zip(axes, panels):
    ax.imshow(pad_to_square(Image.open(DATA_DIR / r['rgb']).convert('RGB')))
    ax.set_title(title, fontsize=6)
    ax.axis('off')
plt.savefig(RESULTS_DIR / 'fig_hardest_object.png', dpi=250, bbox_inches='tight', pad_inches=0.02)
(RESULTS_DIR / 'hardest_object.json').write_text(json.dumps(
    {'object': hardest, 'true': names[true_c], 'confused_with': names[confused_c]}, indent=2))
print(f'hardest test object: {hardest} ({names[true_c]}, mostly taken for {names[confused_c]})')
print('saved fig_validation_curves.png, fig_test_confusion.png, fig_hardest_object.png, hardest_object.json')
