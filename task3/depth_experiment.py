# CODE MAP of depth_experiment.py
# Settings          the question's two groups of categories; the RGB model (MobileNetV2 chosen in 3c) and the
#                   depth runs; where the results go
# Choose depth      the depth run with the best validation balanced accuracy (validation numbers only), the same
#                   rule as for RGB in evaluate.py
# Inputs            the validation and test frames as RGB and as depth images, in the same order; the share of
#                   each frame's object pixels with no depth reading
# Predict           RGB, depth, and RGB + depth (the mean of the two networks' class probabilities, no further
#                   training or weighting) on the validation frames, then the test frames; for each: accuracy,
#                   balanced accuracy, recall per category, mean recall of the shape group and of the appearance
#                   group, confusion matrix, per-object majority vote; where RGB and depth are wrong
# Checks            validation only, no choice made: the depth run that was not chosen, alone and averaged with RGB;
#                   the two RGB networks of 3b and 3c averaged (does averaging any two networks help?)
# Missing depth     added after the first results had been seen, no choice made: missing depth per category and per
#                   object (training objects too); missing share of the frames the depth model gets right and
#                   wrong; within soda can frames, how the depth model's 'water bottle' probability follows it
# Results           per-frame test predictions
# Cost              multiply-adds, and CPU time per image (batch of one, one thread) for RGB, depth and RGB + depth,
#                   each including its image preparation, the three taking turns; time ratios
# Save              task3/results/depth_results.json and test_predictions_depth_experiment.csv
# AI use            Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the repo folder after the two depth training runs (3d):
#   python task3/train.py --model mobilenet_v2 --mode frozen --modality depth
#   python task3/train.py --model mobilenet_v2 --mode finetune --modality depth
#   python task3/depth_experiment.py           (about five minutes on a laptop CPU)
# The question (3d): does depth recognise unseen bowls, mugs and plates (categories that differ mainly in
# 3-D shape) better than RGB, and unseen food cans, soda cans and water bottles (upright cylinders that differ
# mainly in label, material and size) worse? And does averaging RGB and depth beat RGB alone? The groups were
# fixed before any depth model was trained. The test set plays no part in any choice.
import csv
import json
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

from t3_common import (FrameDataset, eval_transform, build_model, predict, metrics, class_names, depth_to_image,
                       read_frames, DATA_DIR, MODELS_DIR, RESULTS_DIR, IMAGE_SIZE)

SHAPE_GROUP = ['bowl', 'coffee_mug', 'plate']
APPEARANCE_GROUP = ['food_can', 'soda_can', 'water_bottle']
NETWORK = 'mobilenet_v2'                              # the network chosen for the robot in 3c
INPUTS = ['rgb', 'depth', 'rgb+depth']
names = class_names()
assert sorted(SHAPE_GROUP + APPEARANCE_GROUP) == sorted(names)
torch.manual_seed(0)
device = torch.device('cpu')


def load(run):
    """A saved model from task3/models/, ready for evaluation, and its checkpoint."""
    ckpt = torch.load(MODELS_DIR / f'{run}.pt', map_location='cpu', weights_only=True)
    model = build_model(ckpt['model'], n_classes=len(names), pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt


# %% Choose depth
selection = json.loads((RESULTS_DIR / 'selection.json').read_text())      # RGB models chosen in 3b and 3c
rgb_run = selection[NETWORK]
depth_runs = {}
for path in sorted(MODELS_DIR.glob(f'{NETWORK}_depth_*.pt')):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    assert ckpt['modality'] == 'depth'
    depth_runs[path.stem] = {'mode': ckpt['mode'], 'best_epoch': ckpt['best_epoch'],
                             'val_balanced_accuracy': ckpt['val_balanced_accuracy'],
                             'val_accuracy': ckpt['val_accuracy']}
depth_run = max(depth_runs, key=lambda k: (depth_runs[k]['val_balanced_accuracy'], depth_runs[k]['val_accuracy']))
other_depth_run = [k for k in depth_runs if k != depth_run][0]
for k, v in depth_runs.items():
    v['chosen'] = k == depth_run
    print(f'{k:34s} validation balanced accuracy {v["val_balanced_accuracy"]:.4f} '
          f'(epoch {v["best_epoch"]}){"  <- chosen" if v["chosen"] else ""}')
models = {'rgb': load(rgb_run)[0], 'depth': load(depth_run)[0],
          'depth_other': load(other_depth_run)[0],             # checks only, validation only
          'rgb_resnet18': load(selection['resnet18'])[0]}      # checks only, validation only
print(f'RGB model: {rgb_run}; depth model: {depth_run}')


# %% Inputs
def missing_share(row):
    """Share of the object's mask pixels that have no depth reading (value 0) in this frame."""
    depth = np.array(Image.open(DATA_DIR / row['depth']))
    mask = np.array(Image.open(DATA_DIR / row['mask'])) > 0
    return float((depth[mask] == 0).mean()) if mask.any() else 1.0


def frames(split):
    """The frames of one split as RGB and as depth (same rows, same order), and their missing-depth shares."""
    sets = {m: FrameDataset(split, eval_transform, m) for m in ('rgb', 'depth')}
    assert [r['rgb'] for r in sets['rgb'].rows] == [r['rgb'] for r in sets['depth'].rows]
    return sets, np.array([missing_share(r) for r in sets['rgb'].rows])


# %% Predict
def probabilities(model_name, sets):
    """Class probabilities of one saved model for every frame of a split (RGB or depth input)."""
    modality = 'depth' if model_name.startswith('depth') else 'rgb'
    loader = torch.utils.data.DataLoader(sets[modality], batch_size=64, shuffle=False)
    y, _, prob = predict(models[model_name], loader, device)
    return y, prob


def summary(y, prob, rows):
    """Measures for one input on one split."""
    p = prob.argmax(1)
    m = metrics(y, p, len(names))
    recall = dict(zip(names, m['recall'].tolist()))
    objects = np.array([r['object'] for r in rows])
    per_object = {}
    for obj in sorted(set(objects)):
        sel = objects == obj
        votes = np.bincount(p[sel], minlength=len(names))
        per_object[obj] = {'true': names[y[sel][0]], 'majority_vote': names[int(votes.argmax())],
                           'share_correct': float((p[sel] == y[sel]).mean())}
    return {'accuracy': m['accuracy'], 'balanced_accuracy': m['balanced_accuracy'], 'recall': recall,
            'shape_group_recall': float(np.mean([recall[c] for c in SHAPE_GROUP])),
            'appearance_group_recall': float(np.mean([recall[c] for c in APPEARANCE_GROUP])),
            'confusion': m['confusion'].tolist(), 'per_object': per_object,
            'objects_right_by_majority_vote': sum(v['true'] == v['majority_vote'] for v in per_object.values())}


results = {'question_groups': {'shape': SHAPE_GROUP, 'appearance': APPEARANCE_GROUP},
           'rgb_run': rgb_run, 'depth_runs': depth_runs, 'depth_run': depth_run}
saved = {}
for split in ('val', 'test'):                         # validation first, then the test frames
    sets, missing = frames(split)
    y, p_rgb = probabilities('rgb', sets)
    _, p_depth = probabilities('depth', sets)
    probs = {'rgb': p_rgb, 'depth': p_depth, 'rgb+depth': (p_rgb + p_depth) / 2}   # equal weights, fixed in advance
    rows = sets['rgb'].rows
    results[split] = {inp: summary(y, probs[inp], rows) for inp in INPUTS}
    results[split]['frames'] = len(y)
    # Where RGB and depth are wrong: if they are rarely wrong on the same frames, averaging can help.
    wrong_rgb, wrong_depth = p_rgb.argmax(1) != y, p_depth.argmax(1) != y
    wrong_fused = probs['rgb+depth'].argmax(1) != y
    results[split]['agreement'] = {
        'same_answer': float((p_rgb.argmax(1) == p_depth.argmax(1)).mean()),
        'rgb_wrong_frames': int(wrong_rgb.sum()), 'depth_wrong_frames': int(wrong_depth.sum()),
        'both_wrong_frames': int((wrong_rgb & wrong_depth).sum()),
        'at_least_one_right': float((~(wrong_rgb & wrong_depth)).mean()),
        # On the frames RGB + depth gets wrong: how sure each network was of its own answer.
        'fused_wrong_frames': int(wrong_fused.sum()),
        'fused_wrong_mean_confidence': {m: float(probs[m].max(1)[wrong_fused].mean()) if wrong_fused.any() else None
                                        for m in ('rgb', 'depth')}}
    saved[split] = (sets, rows, y, probs, missing)
    print(f'\n{split}: {len(y)} frames')
    for inp in INPUTS:
        r = results[split][inp]
        print(f'  {inp:10s} balanced accuracy {r["balanced_accuracy"]:.4f}  shape group {r["shape_group_recall"]:.3f}  '
              f'appearance group {r["appearance_group_recall"]:.3f}  | ' +
              ' '.join(f'{c} {r["recall"][c]:.2f}' for c in names))
    print(f'  wrong frames: RGB {wrong_rgb.sum()}, depth {wrong_depth.sum()}, both {(wrong_rgb & wrong_depth).sum()}')


# %% Checks
# Validation only; nothing here is used to choose anything. (1) The depth run that was not chosen, alone and
# averaged with RGB: does the RGB + depth result depend on which depth run was picked? (2) ResNet-18 and
# MobileNetV2 on RGB averaged: does averaging any two networks help, or does depth add something?
sets, rows, y, probs, _ = saved['val']
_, p_other = probabilities('depth_other', sets)
_, p_r18 = probabilities('rgb_resnet18', sets)
results['val_checks'] = {
    'other_depth_run': other_depth_run,
    'other_depth': summary(y, p_other, rows),
    'rgb+other_depth': summary(y, (probs['rgb'] + p_other) / 2, rows),
    'rgb_resnet18+rgb_mobilenet_v2': summary(y, (probs['rgb'] + p_r18) / 2, rows)}
for k in ('other_depth', 'rgb+other_depth', 'rgb_resnet18+rgb_mobilenet_v2'):
    print(f'validation check {k}: balanced accuracy {results["val_checks"][k]["balanced_accuracy"]:.4f}')


# %% Missing depth
# Added after the first results had been seen, to look into the depth model's can and bottle errors.
for split in ('val', 'test'):
    sets, rows, y, probs, missing = saved[split]
    labels = np.array([r['category'] for r in rows])
    right = probs['depth'].argmax(1) == y
    results[split]['missing_depth_share'] = {c: float(missing[labels == c].mean()) for c in names}
    # Per category: mean missing share of the frames the depth model gets right and of those it gets wrong.
    results[split]['depth_missing_share_right_wrong'] = {
        c: {'right': float(missing[(labels == c) & right].mean()) if ((labels == c) & right).any() else None,
            'wrong': float(missing[(labels == c) & ~right].mean()) if ((labels == c) & ~right).any() else None,
            'frames_wrong': int(((labels == c) & ~right).sum())} for c in names}
    # Soda can frames: correlation between the share of missing depth and the depth model's probability
    # for 'water bottle'.
    can = labels == 'soda_can'
    results[split]['soda_can_missing_vs_bottle_probability_r'] = float(
        np.corrcoef(missing[can], probs['depth'][can, names.index('water_bottle')])[0, 1])
# Missing share per object (training objects too) for the soda cans and water bottles.
per_object_missing = {}
for split in ('train', 'val', 'test'):
    for r in read_frames(split):
        if r['category'] in ('soda_can', 'water_bottle'):
            per_object_missing.setdefault((r['category'], split, r['object']), []).append(missing_share(r))
results['missing_depth_per_object'] = [{'category': c, 'split': s, 'object': o, 'share': float(np.mean(v))}
                                       for (c, s, o), v in sorted(per_object_missing.items())]


# %% Results
sets, rows, y, probs, missing = saved['test']
with open(RESULTS_DIR / 'test_predictions_depth_experiment.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['object', 'video', 'frame', 'true', 'missing_depth_share'] +
               [f'{inp}_{x}' for inp in INPUTS for x in ('predicted', 'confidence')])
    for i, r in enumerate(rows):
        line = [r['object'], r['video'], r['frame'], names[y[i]], f'{missing[i]:.3f}']
        for inp in INPUTS:
            k = int(probs[inp][i].argmax())
            line += [names[k], f'{probs[inp][i, k]:.4f}']
        w.writerow(line)


# %% Cost
# Batch of one image, one CPU thread, the three pipelines taking turns, 20 images each for 15 rounds, as in
# evaluate.py, but here each pipeline starts from the image file's pixels: RGB includes padding, resizing and
# normalising the colour crop; depth also includes depth_to_image, because a robot would do this every frame.
# Absolute times on a shared computer vary from run to run, so the per-round time ratios are also kept.
def timed_pipelines(rounds=15, n=20):
    torch.set_num_threads(1)
    raw_rgb = sets['rgb'].images[0]
    raw_depth = np.array(Image.open(DATA_DIR / rows[0]['depth']))

    def rgb():
        models['rgb'](eval_transform(raw_rgb).unsqueeze(0))

    def depth():
        models['depth'](eval_transform(Image.fromarray(depth_to_image(raw_depth))).unsqueeze(0))

    def both():
        rgb()
        depth()

    pipelines = {'rgb': rgb, 'depth': depth, 'rgb+depth': both}
    per_round = {k: [] for k in pipelines}
    with torch.no_grad():
        for f in pipelines.values():
            for _ in range(10):                       # warm-up
                f()
        for _ in range(rounds):
            for k, f in pipelines.items():
                times = []
                for _ in range(n):
                    t = time.perf_counter()
                    f()
                    times.append(time.perf_counter() - t)
                per_round[k].append(float(np.median(times) * 1000))
    return per_round


threads = torch.get_num_threads()
with FlopCounterMode(display=False) as counter:
    with torch.no_grad():
        models['rgb'](torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE))
gmacs = counter.get_total_flops() / 2 / 1e9
per_round = timed_pipelines()
torch.set_num_threads(threads)
ratio = {k: np.array(per_round[k]) / np.array(per_round['rgb']) for k in ('depth', 'rgb+depth')}
results['cost'] = {'GMACs_per_image': {'rgb': gmacs, 'depth': gmacs, 'rgb+depth': 2 * gmacs},
                   'ms_per_image_1_thread': {k: float(np.median(v)) for k, v in per_round.items()},
                   'time_ratio_to_rgb': {k: {'median': float(np.median(v)), 'min': float(v.min()), 'max': float(v.max())}
                                         for k, v in ratio.items()}}
print('\ncost per image: ' + ', '.join(
    f'{k} {results["cost"]["GMACs_per_image"][k]:.2f} GMACs, {results["cost"]["ms_per_image_1_thread"][k]:.1f} ms'
    for k in INPUTS))
print('time ratio to RGB (median, range over rounds): ' + ', '.join(
    f'{k} {v["median"]:.2f} ({v["min"]:.2f}-{v["max"]:.2f})' for k, v in results['cost']['time_ratio_to_rgb'].items()))


# %% Save
(RESULTS_DIR / 'depth_results.json').write_text(json.dumps(results, indent=2))
print('saved task3/results/depth_results.json and test_predictions_depth_experiment.csv')
