# CODE MAP of train.py
# Settings     command-line choices (network, what is trained, RGB or depth input, epochs, seed) and the fixed
#              training recipe
# Data         training and validation frames only; the test frames are never loaded in this file
# Model        pretrained network with a new 6-class layer; in 'frozen' mode only that layer learns
# Optimiser    SGD with momentum; pretrained layers get a 10x smaller step than the new layer; cosine decay
# Validation   validate(): loss, accuracy and balanced accuracy on the validation frames
# Training     class-weighted cross-entropy, one pass over the shuffled training frames per epoch, then
#              validate(); the epoch with the best validation balanced accuracy is kept
# Save         best model to task3/models/<run>.pt, per-epoch history to task3/results/<run>_history.csv
# AI use       Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the repo folder, for example:
#   python task3/train.py --model resnet18 --mode finetune
#   python task3/train.py --model mobilenet_v2 --mode frozen
#   python task3/train.py --model mobilenet_v2 --mode finetune --modality depth     (3d)
import argparse
import csv
import random
import time

import numpy as np
import torch
import torch.nn as nn

from t3_common import (FrameDataset, train_transform, depth_train_transform, eval_transform, build_model,
                       new_layer, predict, metrics, pick_device, class_names, MODELS_DIR, RESULTS_DIR)

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['resnet18', 'mobilenet_v2'], default='resnet18')
parser.add_argument('--mode', choices=['finetune', 'frozen'], default='finetune',
                    help='finetune: every layer learns; frozen: only the new 6-class layer learns')
parser.add_argument('--modality', choices=['rgb', 'depth'], default='rgb',
                    help='rgb: the colour crops (3b, 3c); depth: the depth crops as colour-mapped images (3d)')
parser.add_argument('--epochs', type=int, default=8)
parser.add_argument('--seed', type=int, default=2026)
parser.add_argument('--threads', type=int, default=None, help='CPU threads (default: PyTorch chooses)')
args, _ = parser.parse_known_args()

# Training recipe: the same for both networks and both modes, so they can be compared fairly.
BATCH_SIZE = 32
LR_NEW = 0.01           # step size for the new 6-class layer (starts from random weights)
LR_PRETRAINED = 0.001   # pretrained layers: 10x smaller, so ImageNet features are adjusted, not overwritten
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4     # small L2 penalty (ResNet's ImageNet value), the same for both networks

# Run name, e.g. mobilenet_v2_finetune_s2026 (RGB) or mobilenet_v2_depth_finetune_s2026 (depth).
run = f'{args.model}_{"depth_" if args.modality == "depth" else ""}{args.mode}_s{args.seed}'
if args.threads:
    torch.set_num_threads(args.threads)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)                         # new layer's initial weights, shuffling, augmentation
device = pick_device()
print(f'{run}: device {device}, {torch.get_num_threads()} CPU threads')


# %% Data
train_set = FrameDataset('train', depth_train_transform if args.modality == 'depth' else train_transform,
                         args.modality)
val_set = FrameDataset('val', eval_transform, args.modality)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                                           generator=torch.Generator().manual_seed(args.seed))
val_loader = torch.utils.data.DataLoader(val_set, batch_size=64, shuffle=False)
names = class_names()
counts = np.bincount(train_set.labels, minlength=len(names))
print('training frames per class:', dict(zip(names, counts.tolist())), '| validation frames:', len(val_set))

# Class weights: w_c = N / (6 n_c). Each class then contributes the same total weight to the loss,
# so the network is not pushed towards food_can just because it has about 3x more frames.
class_weights = torch.tensor(len(train_set) / (len(names) * counts), dtype=torch.float32)


# %% Model
model = build_model(args.model, n_classes=len(names), pretrained=True).to(device)
head = new_layer(model, args.model)
if args.mode == 'frozen':
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True


def set_train_mode():
    """finetune: whole network in training mode (batch-norm statistics and dropout update).
    frozen: the pretrained body stays in evaluation mode (its batch-norm statistics stay ImageNet's);
    only the classifier part is in training mode."""
    if args.mode == 'finetune':
        model.train()
    else:
        model.eval()
        (model.fc if args.model == 'resnet18' else model.classifier).train()


# %% Optimiser
head_params = list(head.parameters())
head_ids = {id(p) for p in head_params}
body_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
groups = [{'params': head_params, 'lr': LR_NEW}]
if body_params:
    groups.append({'params': body_params, 'lr': LR_PRETRAINED})
optimiser = torch.optim.SGD(groups, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
# Cosine decay: each group's step size falls smoothly from its start value to 0 over all updates.
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs * len(train_loader))
loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))


# %% Validation
def validate():
    """Run the current model on the validation frames.
    Out: metrics() dict, and the mean cross-entropy over the frames. This validation loss has no
    class weights, while the training loss in the history file is the class-weighted one."""
    y_val, p_val, prob_val = predict(model, val_loader, device)
    m = metrics(y_val, p_val, len(names))
    loss = float(np.mean(-np.log(prob_val[np.arange(len(y_val)), y_val] + 1e-12)))
    return m, loss


# %% Training
history = []
best = {'balanced_accuracy': -1.0}
for epoch in range(1, args.epochs + 1):
    start = time.time()
    set_train_mode()
    total_loss, total_correct, total_n = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimiser.step()
        scheduler.step()
        total_loss += loss.item() * len(y)
        total_correct += (out.argmax(1) == y).sum().item()
        total_n += len(y)

    m, val_loss = validate()
    row = {'epoch': epoch, 'train_loss': total_loss / total_n, 'train_accuracy': total_correct / total_n,
           'val_loss': val_loss, 'val_accuracy': m['accuracy'], 'val_balanced_accuracy': m['balanced_accuracy'],
           'seconds': time.time() - start}
    history.append(row)
    print(f'epoch {epoch:2d}  train loss {row["train_loss"]:.3f} acc {row["train_accuracy"]:.3f} | '
          f'val loss {val_loss:.3f} acc {m["accuracy"]:.3f} balanced {m["balanced_accuracy"]:.3f} | '
          f'{row["seconds"]:.0f} s', flush=True)
    # Keep the epoch with the best validation balanced accuracy (ties: lower validation loss).
    if (m['balanced_accuracy'] > best['balanced_accuracy'] or
            (m['balanced_accuracy'] == best['balanced_accuracy'] and val_loss < best['val_loss'])):
        best = {'epoch': epoch, 'balanced_accuracy': m['balanced_accuracy'], 'accuracy': m['accuracy'],
                'val_loss': val_loss,
                'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}


# %% Save
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
torch.save({'model': args.model, 'mode': args.mode, 'modality': args.modality, 'seed': args.seed,
            'class_names': names,
            'best_epoch': best['epoch'], 'val_balanced_accuracy': best['balanced_accuracy'],
            'val_accuracy': best['accuracy'], 'epochs': args.epochs,
            'recipe': {'batch_size': BATCH_SIZE, 'lr_new': LR_NEW, 'lr_pretrained': LR_PRETRAINED,
                       'momentum': MOMENTUM, 'weight_decay': WEIGHT_DECAY},
            'state_dict': best['state_dict']},
           MODELS_DIR / f'{run}.pt')
with open(RESULTS_DIR / f'{run}_history.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
print(f'best epoch {best["epoch"]}: validation balanced accuracy {best["balanced_accuracy"]:.3f}, '
      f'accuracy {best["accuracy"]:.3f}; saved task3/models/{run}.pt')
