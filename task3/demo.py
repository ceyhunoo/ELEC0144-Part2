# CODE MAP of demo.py
# Settings   which network to show (--model resnet18 or mobilenet_v2) and how many example frames
# Load       the saved model chosen on validation for that network (task3/results/selection.json)
# Evaluate   predicts every test frame; prints accuracy, balanced accuracy and the confusion matrix,
#            which match task3/results/test_results.json and the report
# Examples   a figure of example test frames with the true and predicted class
# AI use     Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Viva demonstration (under a minute on a laptop CPU), from the repo folder:
#   python task3/demo.py --model resnet18
#   python task3/demo.py --model mobilenet_v2
import argparse
import json
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from t3_common import (FrameDataset, eval_transform, build_model, predict, metrics, class_names,
                       pad_to_square, MODELS_DIR, RESULTS_DIR)

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['resnet18', 'mobilenet_v2'], default='resnet18')
parser.add_argument('--examples', type=int, default=8)
args, _ = parser.parse_known_args()
names = class_names()


# %% Load
run = json.loads((RESULTS_DIR / 'selection.json').read_text())[args.model]
ckpt = torch.load(MODELS_DIR / f'{run}.pt', map_location='cpu', weights_only=True)
model = build_model(ckpt['model'], n_classes=len(names), pretrained=False)
model.load_state_dict(ckpt['state_dict'])
model.eval()
print(f'Loaded task3/models/{run}.pt (epoch {ckpt["best_epoch"]}, '
      f'validation balanced accuracy {ckpt["val_balanced_accuracy"]:.3f})')


# %% Evaluate
test_set = FrameDataset('test', eval_transform)
loader = torch.utils.data.DataLoader(test_set, batch_size=64, shuffle=False)
start = time.time()
y, p, prob = predict(model, loader, torch.device('cpu'))
m = metrics(y, p, len(names))
print(f'Test set: {len(y)} frames of {", ".join(sorted({r["object"] for r in test_set.rows}))}')
print(f'accuracy {m["accuracy"]:.4f}, balanced accuracy {m["balanced_accuracy"]:.4f} '
      f'({time.time() - start:.1f} s)')
print('confusion matrix (rows true, columns predicted):', names)
print(m['confusion'])


# %% Examples
rng = np.random.default_rng()                        # different frames each time it is run
idx = rng.choice(len(test_set), size=args.examples, replace=False)
fig, axes = plt.subplots(1, args.examples, figsize=(2 * args.examples, 2.4))
for ax, i in zip(np.atleast_1d(axes), idx):
    ax.imshow(pad_to_square(test_set.images[i]))
    ok = p[i] == y[i]
    ax.set_title(f'true: {names[y[i]]}\npred: {names[p[i]]} ({prob[i, p[i]]:.2f})',
                 fontsize=8, color='green' if ok else 'red')
    ax.axis('off')
plt.tight_layout()
plt.show()
