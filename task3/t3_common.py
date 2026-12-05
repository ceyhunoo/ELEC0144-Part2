# CODE MAP of t3_common.py
# Settings            folders, image size, ImageNet statistics, pretrained weight files and their checksums
# Frames              read_frames(): rows of splits/frames.csv for one split; class names in label order
# Image preparation   pad_to_square(), eval_transform (pad, resize to 224, normalise), train_transform (adds augmentation);
#                     depth_train_transform (the same augmentation without the colour changes)
# Depth images        depth_to_image(): a depth crop in mm -> a colour image the pretrained networks can take (3d)
# Dataset             FrameDataset: loads the RGB or the depth frames of one split into memory, returns (image tensor, label)
# Models              build_model(): ImageNet ResNet-18 or MobileNetV2 with a new 6-class last layer
# Prediction          predict(): true and predicted labels for every frame in a loader
# Metrics             metrics(): accuracy, balanced accuracy, per-class recall, confusion matrix
# Device              pick_device(): NVIDIA GPU, Apple GPU (MPS) or CPU
# AI use              Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Shared by the other task3 scripts; nothing runs when this file is imported.
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from matplotlib import colormaps
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]           # the repo folder, one level above task3/
DATA_DIR = ROOT / 'data' / 'rgbd-dataset_eval'       # the unzipped dataset (not in git)
WEIGHTS_DIR = ROOT / 'data' / 'weights'              # torchvision's ImageNet weight files (not in git)
SPLIT_FILE = ROOT / 'splits' / 'frames.csv'          # written once by make_split.py, frozen
MODELS_DIR = ROOT / 'task3' / 'models'               # trained models, kept for the viva demo
RESULTS_DIR = ROOT / 'task3' / 'results'             # training histories, test results, figures

IMAGE_SIZE = 224                                     # input size both networks were trained on (ImageNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]                # per-channel statistics the pretrained weights expect
IMAGENET_STD = [0.229, 0.224, 0.225]

# torchvision's ImageNet weights (IMAGENET1K_V1 for both networks: the same original training recipe).
# The file name contains the start of the file's SHA-256, which build_model() checks.
WEIGHT_FILES = {'resnet18': 'resnet18-f37072fd.pth',
                'mobilenet_v2': 'mobilenet_v2-b0353104.pth'}
WEIGHT_URLS = {name: 'https://download.pytorch.org/models/' + f for name, f in WEIGHT_FILES.items()}


# %% Frames
def read_frames(split):
    """Rows of splits/frames.csv whose split is 'train', 'val' or 'test'.
    Each row: category, label (0-5), object, video, frame and the rgb / depth / mask paths."""
    with open(SPLIT_FILE, newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == split]
    for r in rows:
        r['label'] = int(r['label'])
    return rows


def class_names():
    """Category names in label order (label 0 first), taken from the split file."""
    with open(SPLIT_FILE, newline='') as f:
        pairs = {(int(r['label']), r['category']) for r in csv.DictReader(f)}
    return [name for _, name in sorted(pairs)]


# %% Image preparation
def pad_to_square(img):
    """Pad a PIL image on its short side so it becomes square, object centred.
    Everything outside the object in these crops is already pure black (checked on the training
    frames), so black padding adds no visible border, and the object's shape is not stretched
    the way a plain resize to 224 x 224 would stretch a wide plate or a tall bottle."""
    w, h = img.size
    s = max(w, h)
    square = Image.new(img.mode, (s, s))             # all zeros = black
    square.paste(img, ((s - w) // 2, (s - h) // 2))
    return square


# Validation and test: no randomness, the same every time.
eval_transform = T.Compose([
    T.Lambda(pad_to_square),
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),                                    # 0-255 -> 0-1, shape (3, 224, 224)
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Training: the same steps plus small random changes, so the network sees each training object
# in more conditions than the turntable recordings give (the test objects are unseen instances).
train_transform = T.Compose([
    T.Lambda(pad_to_square),
    T.RandomRotation(10, fill=0),                    # camera roll of a moving robot, +-10 degrees
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),  # framing and distance
    T.RandomHorizontalFlip(),                        # a mirrored mug or can is still a mug or can
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),  # other lighting
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Depth (3d): the same geometric changes as for RGB, so both inputs get the same augmentation budget.
# No colour jitter: the colours of a depth image encode distance, not lighting.
depth_train_transform = T.Compose([
    T.Lambda(pad_to_square),
    T.RandomRotation(10, fill=0),
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# %% Depth images
DEPTH_PERCENTILES = (2, 98)                          # robust near and far limits of the object's depth
JET = (colormaps['jet'](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)   # 256 x 3 colour table


def depth_to_image(depth_mm):
    """Turn a depth crop into a 3-channel image for a network pretrained on RGB (3d).
    In:  depth_mm, 2-D uint16 array in millimetres; 0 = no reading or outside the object (the
         dataset's depth crops are already 0 outside the object mask).
    1. Valid pixels are those with depth > 0.
    2. Near and far limits: the 2nd and 98th percentiles of the valid depths, so the few background
       pixels at the mask edge, which can be metres behind the object, do not set the scale.
    3. Scale every valid pixel to 0 (far limit) .. 1 (near limit), clipped. The image then shows the
       object's shape (depth relative to itself), not how far it was from the camera.
    4. Colour the 0..1 values with the jet colour map (blue far, red near), as Eitel et al. did with this
       dataset, so the three input channels carry different information, as they do for RGB.
    5. Pixels with no depth stay black, the same as the background around every object.
    Out: H x W x 3 uint8 array."""
    out = np.zeros(depth_mm.shape + (3,), dtype=np.uint8)
    valid = depth_mm > 0
    if not valid.any():                              # no reading at all: an all-black image
        return out
    near, far = np.percentile(depth_mm[valid], DEPTH_PERCENTILES)
    scaled = np.clip((far - depth_mm[valid].astype(float)) / max(far - near, 1.0), 0, 1)
    out[valid] = JET[np.round(scaled * 255).astype(int)]
    return out


# %% Dataset
class FrameDataset(torch.utils.data.Dataset):
    """Frames of one split, as RGB crops (modality 'rgb') or as depth crops turned into colour images
    by depth_to_image() (modality 'depth'). Both use the same rows of splits/frames.csv, so the two
    inputs cover exactly the same frames. All images are read once into memory (about 6,800 small
    crops), so each epoch only applies the transform."""

    def __init__(self, split, transform, modality='rgb'):
        self.rows = read_frames(split)
        self.transform = transform
        self.modality = modality
        if modality == 'rgb':
            self.images = [Image.open(DATA_DIR / r['rgb']).convert('RGB') for r in self.rows]
            for im in self.images:
                im.load()                            # decode now, not at every epoch
        elif modality == 'depth':
            self.images = [Image.fromarray(depth_to_image(np.array(Image.open(DATA_DIR / r['depth']))))
                           for r in self.rows]
        else:
            raise ValueError(modality)
        self.labels = np.array([r['label'] for r in self.rows])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


# %% Models
def sha256_prefix(path, n=8):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()[:n]


def build_model(name, n_classes=6, pretrained=True):
    """ResNet-18 or MobileNetV2 with ImageNet weights, last layer replaced for our classes.
    In:  name 'resnet18' or 'mobilenet_v2'; pretrained=False gives the same network untrained
         (used when loading one of our saved models, which already holds every weight).
    Out: the network. The new last layer starts from PyTorch's default random initialisation."""
    if name == 'resnet18':
        model = torchvision.models.resnet18()
    elif name == 'mobilenet_v2':
        model = torchvision.models.mobilenet_v2()
    else:
        raise ValueError(name)
    if pretrained:
        path = WEIGHTS_DIR / WEIGHT_FILES[name]
        if not path.exists():
            raise SystemExit(f'Missing {path}. Download it from {WEIGHT_URLS[name]}')
        expected = WEIGHT_FILES[name].split('-')[-1].split('.')[0]
        if sha256_prefix(path) != expected:
            raise SystemExit(f'{path.name} does not match its checksum; download it again')
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    # Replace the 1000-class ImageNet layer by a 6-class one; everything before it is kept.
    if name == 'resnet18':
        model.fc = nn.Linear(model.fc.in_features, n_classes)                  # 512 -> 6
    else:
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)  # 1280 -> 6
    return model


def new_layer(model, name):
    """The 6-class layer added by build_model (the only layer trained from scratch)."""
    return model.fc if name == 'resnet18' else model.classifier[1]


# %% Prediction
@torch.no_grad()
def predict(model, loader, device):
    """Run the model on every batch. Out: true labels, predicted labels, class probabilities."""
    model.eval()
    ys, ps, probs = [], [], []
    for x, y in loader:
        out = torch.softmax(model(x.to(device)), dim=1).cpu()
        ys.append(y.numpy())
        ps.append(out.argmax(1).numpy())
        probs.append(out.numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)


# %% Metrics
def metrics(y_true, y_pred, n_classes=6):
    """accuracy: share of frames classified correctly.
    balanced accuracy: mean of the per-class recalls, so every category counts the same however
    many frames it has (food_can has about three times the training and validation frames of the others).
    confusion[i, j]: number of frames of true class i predicted as class j."""
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1
    recall = confusion.diagonal() / confusion.sum(axis=1)
    return {'accuracy': float((y_true == y_pred).mean()),
            'balanced_accuracy': float(recall.mean()),
            'recall': recall,
            'confusion': confusion}


# %% Device
def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
