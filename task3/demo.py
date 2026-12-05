# CODE MAP of demo.py
# Settings   which network (--model resnet18 or mobilenet_v2) and which input (--input rgb, depth or both) to show,
#            and how many example frames
# Load       the saved model(s) chosen on validation: task3/results/selection.json for RGB (3b, 3c),
#            task3/results/depth_results.json for depth (3d, MobileNetV2)
# Evaluate   predicts every test frame; prints accuracy, balanced accuracy and the confusion matrix, which match
#            test_results.json (RGB) or depth_results.json (depth, RGB + depth) and the report
# Examples   a figure of example test frames, as the network saw them, with the true and predicted class
# AI use     Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Viva demonstration (under a minute on a laptop CPU), from the repo folder:
#   python task3/demo.py --model resnet18
#   python task3/demo.py --model mobilenet_v2
#   python task3/demo.py --input depth           (3d: the depth model, MobileNetV2)
#   python task3/demo.py --input both            (3d: mean of the RGB and the depth model's probabilities)
import argparse
import json
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from t3_common import (FrameDataset, eval_transform, build_model, predict, metrics, class_names,
                       pad_to_square, MODELS_DIR, RESULTS_DIR)

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['resnet18', 'mobilenet_v2'], default='resnet18',
                    help='network for --input rgb; depth and both always use MobileNetV2 (3d)')
parser.add_argument('--input', choices=['rgb', 'depth', 'both'], default='rgb')
parser.add_argument('--examples', type=int, default=8)
args, _ = parser.parse_known_args()
names = class_names()


# %% Load
def load(run):
    ckpt = torch.load(MODELS_DIR / f'{run}.pt', map_location='cpu', weights_only=True)
    model = build_model(ckpt['model'], n_classes=len(names), pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    print(f'Loaded task3/models/{run}.pt (epoch {ckpt["best_epoch"]}, '
          f'validation balanced accuracy {ckpt["val_balanced_accuracy"]:.3f})')
    return model.eval()


runs = {}
if args.input == 'rgb':
    runs['rgb'] = json.loads((RESULTS_DIR / 'selection.json').read_text())[args.model]
else:
    depth_results = json.loads((RESULTS_DIR / 'depth_results.json').read_text())
    runs['depth'] = depth_results['depth_run']
    if args.input == 'both':
        runs['rgb'] = depth_results['rgb_run']
models = {modality: load(run) for modality, run in runs.items()}


# %% Evaluate
test_sets = {modality: FrameDataset('test', eval_transform, modality) for modality in models}
start = time.time()
probs = {}
for modality, model in models.items():
    loader = torch.utils.data.DataLoader(test_sets[modality], batch_size=64, shuffle=False)
    y, _, probs[modality] = predict(model, loader, torch.device('cpu'))
prob = sum(probs.values()) / len(probs)              # one model: its own; both: the mean of the two
p = prob.argmax(1)
m = metrics(y, p, len(names))
shown = test_sets['depth' if args.input == 'depth' else 'rgb']
print(f'Input: {args.input}. Test set: {len(y)} frames of {", ".join(sorted({r["object"] for r in shown.rows}))}')
print(f'accuracy {m["accuracy"]:.4f}, balanced accuracy {m["balanced_accuracy"]:.4f} '
      f'({time.time() - start:.1f} s)')
print('confusion matrix (rows true, columns predicted):', names)
print(m['confusion'])


# %% Examples
rng = np.random.default_rng()                        # different frames each time it is run
idx = rng.choice(len(y), size=args.examples, replace=False)
fig, axes = plt.subplots(1, args.examples, figsize=(2 * args.examples, 2.4))
for ax, i in zip(np.atleast_1d(axes), idx):
    ax.imshow(pad_to_square(shown.images[i]))
    ok = p[i] == y[i]
    ax.set_title(f'true: {names[y[i]]}\npred: {names[p[i]]} ({prob[i, p[i]]:.2f})',
                 fontsize=8, color='green' if ok else 'red')
    ax.axis('off')
plt.tight_layout()
plt.show()
