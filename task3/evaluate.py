# CODE MAP of evaluate.py
# Settings        the trained runs in task3/models/ and where the results go
# Choose models   for each network, the RGB run with the best validation balanced accuracy (validation numbers only);
#                 per-category validation recall of the chosen models
# Test            each chosen model predicts the 837 test frames; per-frame predictions saved
# Results         accuracy, balanced accuracy, per-class recall, confusion matrix, per-object majority vote and
#                 accuracy per video (camera height), confidence of right and wrong answers; test_results.json
# Size and speed  parameters, saved-file size, multiply-adds per image, CPU time per image (batch of 1,
#                 one thread, the two networks taking turns);
#                 the figures are drawn from these saved results by figures.py
# AI use          Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the repo folder after the training runs:  python task3/evaluate.py
# Nothing here feeds back into training or into the choice of model: the choice below uses only the
# validation results stored in each saved model. Running it again gives the same accuracies and predictions;
# the CPU times are measured afresh each run, so they change slightly.
import csv
import json
import platform
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from t3_common import (FrameDataset, eval_transform, build_model, predict, metrics, class_names,
                       MODELS_DIR, RESULTS_DIR, IMAGE_SIZE)

NETWORKS = ['resnet18', 'mobilenet_v2']
LABELS = {'resnet18': 'ResNet-18', 'mobilenet_v2': 'MobileNetV2'}
names = class_names()
torch.manual_seed(0)


# %% Choose models
runs = {}
for path in sorted(MODELS_DIR.glob('*.pt')):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    runs[path.stem] = ckpt
chosen = {}
validation_runs = {}
for net in NETWORKS:
    # RGB runs only (3b, 3c); the depth runs of 3d are handled by depth_experiment.py. Runs saved
    # before 3d have no 'modality' entry and are all RGB.
    candidates = {k: v for k, v in runs.items() if v['model'] == net and v.get('modality', 'rgb') == 'rgb'}
    best = max(candidates, key=lambda k: (candidates[k]['val_balanced_accuracy'], candidates[k]['val_accuracy']))
    chosen[net] = best
    for k, v in candidates.items():
        validation_runs[k] = {'model': v['model'], 'mode': v['mode'], 'best_epoch': v['best_epoch'],
                              'val_accuracy': v['val_accuracy'], 'val_balanced_accuracy': v['val_balanced_accuracy'],
                              'chosen': k == best}
        print(f'{k:28s} validation balanced accuracy {v["val_balanced_accuracy"]:.4f} '
              f'(epoch {v["best_epoch"]}){"  <- chosen" if k == best else ""}')


def load_model(run):
    ckpt = runs[run]
    model = build_model(ckpt['model'], n_classes=len(names), pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval()


# Per-category validation recall of the chosen models (validation frames only), to compare with the test results.
val_set = FrameDataset('val', eval_transform)
val_loader = torch.utils.data.DataLoader(val_set, batch_size=64, shuffle=False)
val_recall = {}
for net in NETWORKS:
    yv, pv, _ = predict(load_model(chosen[net]), val_loader, torch.device('cpu'))
    val_recall[net] = dict(zip(names, metrics(yv, pv, len(names))['recall'].round(4).tolist()))


# %% Test
test_set = FrameDataset('test', eval_transform)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=64, shuffle=False)
device = torch.device('cpu')
predictions = {}
for net in NETWORKS:
    y, p, prob = predict(load_model(chosen[net]).to(device), test_loader, device)
    predictions[net] = (y, p, prob)
    with open(RESULTS_DIR / f'test_predictions_{chosen[net]}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['object', 'video', 'frame', 'true', 'predicted', 'confidence'])
        for r, yi, pi, pr in zip(test_set.rows, y, p, prob):
            w.writerow([r['object'], r['video'], r['frame'], names[yi], names[pi], f'{pr[pi]:.4f}'])


# %% Results
results = {'test_objects': sorted({r['object'] for r in test_set.rows}), 'test_frames': len(test_set),
           'validation_runs': validation_runs}
videos = np.array([int(r['video']) for r in test_set.rows])
objects = np.array([r['object'] for r in test_set.rows])
for net in NETWORKS:
    y, p, prob = predictions[net]
    m = metrics(y, p, len(names))
    confidence = prob[np.arange(len(p)), p]                 # probability the model gave its own answer
    per_object = {}
    for obj in sorted(set(objects)):
        sel = objects == obj
        votes = np.bincount(p[sel], minlength=len(names))
        per_object[obj] = {'true': names[y[sel][0]], 'majority_vote': names[int(votes.argmax())],
                           'share_correct': float((p[sel] == y[sel]).mean()), 'frames': int(sel.sum()),
                           'share_correct_per_video': {int(v): float((p[sel & (videos == v)] == y[sel & (videos == v)]).mean())
                                                       for v in sorted(set(videos[sel]))}}
    results[net] = {
        'run': chosen[net], 'best_epoch': runs[chosen[net]]['best_epoch'],
        'val_balanced_accuracy': runs[chosen[net]]['val_balanced_accuracy'],
        'val_accuracy': runs[chosen[net]]['val_accuracy'],
        'val_recall': val_recall[net],
        'mean_confidence_right': float(confidence[p == y].mean()),
        'mean_confidence_wrong': float(confidence[p != y].mean()) if (p != y).any() else None,
        # If the robot only acted on answers with confidence >= 0.9: share of wrong frames it would still
        # accept, and share of right frames it would reject.
        'threshold_0.9_wrong_accepted': float((confidence[p != y] >= 0.9).mean()) if (p != y).any() else None,
        'threshold_0.9_right_rejected': float((confidence[p == y] < 0.9).mean()),
        'test_accuracy': m['accuracy'], 'test_balanced_accuracy': m['balanced_accuracy'],
        'test_recall': dict(zip(names, m['recall'].round(4).tolist())),
        'test_confusion': m['confusion'].tolist(),
        'objects_right_by_majority_vote': sum(v['true'] == v['majority_vote'] for v in per_object.values()),
        'per_object': per_object,
        'test_accuracy_per_video': {int(v): float((p[videos == v] == y[videos == v]).mean())
                                    for v in sorted(set(videos))},
    }
    print(f'\n{LABELS[net]} ({chosen[net]}): test accuracy {m["accuracy"]:.4f}, '
          f'balanced {m["balanced_accuracy"]:.4f}, objects right by majority vote '
          f'{results[net]["objects_right_by_majority_vote"]}/{len(per_object)}')
    for c, rc in zip(names, m['recall']):
        print(f'  {c:13s} {rc:.3f}')
    print('  confusion (rows true, columns predicted):')
    print('  ' + str(m['confusion']).replace('\n', '\n  '))


# %% Size and speed
# Measured on this computer's CPU with a batch of one image, as a robot classifying one camera frame
# at a time would run it, on one CPU thread. The two networks take turns, 20 images each, for 15 rounds,
# so a change in the load on this (possibly shared) computer affects both alike. Reported: the median
# time per image over the rounds, and the median and range of the per-round speed ratio.
def time_networks(models, rounds=15, n=20):
    torch.set_num_threads(1)
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    per_round = {net: [] for net in models}
    with torch.no_grad():
        for model in models.values():
            for _ in range(10):                       # warm-up
                model(x)
        for _ in range(rounds):
            for net, model in models.items():
                times = []
                for _ in range(n):
                    t = time.perf_counter()
                    model(x)
                    times.append(time.perf_counter() - t)
                per_round[net].append(float(np.median(times) * 1000))
    return per_round


def cpu_name():
    try:                                              # Linux
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return f'{platform.system()} {platform.machine()} {platform.processor()}'.strip()


all_threads = torch.get_num_threads()
results['hardware'] = {'cpu': cpu_name(), 'threads_available': all_threads, 'torch': torch.__version__}
models = {net: load_model(chosen[net]) for net in NETWORKS}
for net, model in models.items():
    n_params = sum(p.numel() for p in model.parameters())
    with FlopCounterMode(display=False) as counter:
        with torch.no_grad():
            model(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    results[net]['parameters'] = n_params
    results[net]['size_MB_float32'] = n_params * 4 / 1e6
    results[net]['GMACs_per_image'] = counter.get_total_flops() / 2 / 1e9     # 1 multiply-add = 2 FLOPs
per_round = time_networks(models)
torch.set_num_threads(all_threads)
ratios = np.array(per_round['resnet18']) / np.array(per_round['mobilenet_v2'])
results['speed_ratio_resnet18_over_mobilenet_v2'] = {'median': float(np.median(ratios)),
                                                     'min': float(ratios.min()), 'max': float(ratios.max())}
for net in NETWORKS:
    results[net]['ms_per_image_1_thread'] = float(np.median(per_round[net]))
    results[net]['ms_per_image_1_thread_range'] = [min(per_round[net]), max(per_round[net])]
    print(f'{LABELS[net]}: {results[net]["parameters"] / 1e6:.2f} M parameters, '
          f'{results[net]["size_MB_float32"]:.1f} MB, {results[net]["GMACs_per_image"]:.2f} GMACs, '
          f'{results[net]["ms_per_image_1_thread"]:.1f} ms per image on 1 thread '
          f'(rounds {min(per_round[net]):.1f}-{max(per_round[net]):.1f})')
print(f'ResNet-18 / MobileNetV2 time ratio: median {np.median(ratios):.2f}, range {ratios.min():.2f}-{ratios.max():.2f}')

with open(RESULTS_DIR / 'test_results.json', 'w') as f:
    json.dump(results, f, indent=2)
with open(RESULTS_DIR / 'selection.json', 'w') as f:
    json.dump(chosen, f, indent=2)

print('\nsaved task3/results/test_results.json, selection.json, test_predictions_<run>.csv')
