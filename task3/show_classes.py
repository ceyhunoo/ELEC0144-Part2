# CODE MAP of show_classes.py
# Settings   which frame to show per class (training objects only; no test object is ever shown)
# Figure     one RGB crop per class with its depth image below (missing depth, value 0, in red) and, in the
#            third row, the same depth crop as the depth network sees it (depth_to_image, 3d)
# Numbers    share of missing depth inside the object mask per class (every 10th training frame); share of
#            pure-black pixels outside the mask (every 40th training frame); range of crop sizes (training and
#            validation frames)
# AI use     Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the repo folder:  python task3/show_classes.py
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

from t3_common import read_frames, class_names, pad_to_square, depth_to_image, DATA_DIR, RESULTS_DIR

names = class_names()
train = read_frames('train')
VIDEO, INDEX = '2', 10          # the 11th frame of video 2 of each class's first training object


# %% Figure
matplotlib.rcParams.update({'font.size': 8})
fig, axes = plt.subplots(3, len(names), figsize=(7.2, 3.8))
for j, c in enumerate(names):
    rows = [r for r in train if r['category'] == c and r['video'] == VIDEO]
    first = sorted({r['object'] for r in rows}, key=lambda o: int(o.rsplit('_', 1)[1]))[0]
    r = [x for x in rows if x['object'] == first][INDEX]
    rgb = pad_to_square(Image.open(DATA_DIR / r['rgb']).convert('RGB'))
    depth = np.array(pad_to_square(Image.open(DATA_DIR / r['depth']))).astype(float)
    mask = np.array(pad_to_square(Image.open(DATA_DIR / r['mask']))) > 0
    axes[0, j].imshow(rgb)
    axes[0, j].set_title(f'{c}\n({r["object"]})')
    shown = np.where(mask & (depth > 0), depth, np.nan)              # measured depth on the object
    axes[1, j].imshow(np.zeros_like(depth), cmap='gray', vmin=0, vmax=1)
    axes[1, j].imshow(shown, cmap='viridis')
    missing = np.zeros((*depth.shape, 4))
    missing[mask & (depth == 0)] = [1, 0, 0, 1]                      # on the object, no depth
    axes[1, j].imshow(missing)
    axes[2, j].imshow(pad_to_square(Image.fromarray(depth_to_image(np.array(Image.open(DATA_DIR / r['depth']))))))
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
axes[0, 0].set_ylabel('RGB')
axes[1, 0].set_ylabel('depth')
axes[2, 0].set_ylabel('depth input (3d)')
plt.tight_layout(pad=0.3)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(RESULTS_DIR / 'fig_classes.png', dpi=200)


# %% Numbers
print('missing depth inside the object mask (every 10th training frame):')
for c in names:
    shares = []
    for r in [x for x in train if x['category'] == c][::10]:
        d = np.array(Image.open(DATA_DIR / r['depth']))
        m = np.array(Image.open(DATA_DIR / r['mask'])) > 0
        shares.append((d[m] == 0).mean())
    print(f'  {c:13s} {100 * np.mean(shares):5.1f} %')

# Background of the RGB crops: share of pure-black pixels outside the object mask (every 40th training frame).
outside = []
for r in train[::40]:
    rgb = np.array(Image.open(DATA_DIR / r['rgb']).convert('RGB'))
    m = np.array(Image.open(DATA_DIR / r['mask'])) > 0
    outside.append((rgb[~m].sum(axis=1) == 0).mean())
print(f'pure-black pixels outside the mask: lowest share {min(outside):.3f} over {len(outside)} training frames')

# Crop sizes (training and validation frames), which the resize to 224 x 224 has to cover.
sizes = np.array([Image.open(DATA_DIR / r['rgb']).size for r in train + read_frames('val')])
print(f'crop width {sizes[:, 0].min()}-{sizes[:, 0].max()} px (median {np.median(sizes[:, 0]):.0f}), '
      f'height {sizes[:, 1].min()}-{sizes[:, 1].max()} px (median {np.median(sizes[:, 1]):.0f}), '
      f'{len(sizes)} frames')
