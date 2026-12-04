# CODE MAP of make_split.py
# Settings        the six categories, seed, validation share, folders and output files
# Read test ids   reads testinstance_ids.txt into {trial number: test objects}
# Choose trial    draws one of the 10 trials with the seed; its object in each category is the test object
# Split objects   per category: test object from the trial, then a quarter of the rest (at least one) to
#                 validation by random draw, the others to training. Whole objects only, never single frames
# List frames     every RGB frame of every chosen object, with its depth and mask file, inheriting its object's split
# Check           each object in exactly one split, test objects = the trial's, every frame has its depth file
# Save            writes splits/objects.csv and splits/frames.csv; if they already exist, checks the new split is
#                 identical and stops otherwise (the split is frozen once chosen)
# Summary         objects and frames per category and split, for the report
# AI use          Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from anywhere:  python task3/make_split.py
# Needs data/rgbd-dataset_eval/ (unzipped) and data/testinstance_ids.txt, both from
# https://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_eval/
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]           # the repo folder, one level above task3/
DATA_DIR = ROOT / 'data' / 'rgbd-dataset_eval'
TEST_IDS_FILE = ROOT / 'data' / 'testinstance_ids.txt'
OBJECTS_FILE = ROOT / 'splits' / 'objects.csv'
FRAMES_FILE = ROOT / 'splits' / 'frames.csv'

# Six categories, chosen before any training from the dataset's contents only:
# - every one has at least 6 objects, so after the test object at least 4 remain for
#   training and 1 for validation (categories with 3-4 objects would leave 1-2 to train on);
# - all are tableware or containers a household robot would pick up, clear or put away;
# - bowl, coffee mug and plate differ mainly in 3-D shape; food can, soda can and water
#   bottle are all upright cylinders that differ mainly in size, material and printed label.
# Label numbers follow this order.
CATEGORIES = ['bowl', 'coffee_mug', 'plate', 'food_can', 'soda_can', 'water_bottle']

SEED = 2026             # draws the test trial and the validation objects
VAL_SHARE = 0.25        # share of each category's non-test objects that go to validation


# %% Read test ids
def read_test_ids(path):
    """testinstance_ids.txt has 10 blocks, each '****** trial N ******' followed by one
    object name per category (51 lines). Out: {N: set of object names}."""
    trials, current = {}, None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith('*'):
            current = int(line.strip('* ').split()[1])
            trials[current] = set()
        elif line:
            trials[current].add(line)
    return trials


trials = read_test_ids(TEST_IDS_FILE)
assert sorted(trials) == list(range(1, 11)), f'expected trials 1-10, found {sorted(trials)}'


# %% Choose trial
rng = np.random.default_rng(SEED)
TRIAL = int(rng.integers(1, 11))                     # 1..10, drawn before looking at any result
print(f'Test set: trial {TRIAL} of testinstance_ids.txt (drawn with seed {SEED})')


# %% Split objects
def object_number(name):
    return int(name.rsplit('_', 1)[1])               # 'coffee_mug_12' -> 12


split_of = {}                                        # object name -> 'train' / 'val' / 'test'
category_of = {}
for cat in CATEGORIES:
    objects = sorted((p.name for p in (DATA_DIR / cat).iterdir() if p.is_dir()), key=object_number)
    test = [o for o in objects if o in trials[TRIAL]]
    assert len(test) == 1, f'{cat}: expected one test object in trial {TRIAL}, found {test}'
    rest = [o for o in objects if o != test[0]]
    n_val = max(1, int(VAL_SHARE * len(rest) + 0.5))  # a quarter, rounded half up, at least one
    # Each remaining object gets a random number; the n_val lowest go to validation.
    order = np.argsort(rng.random(len(rest)))
    val = {rest[i] for i in order[:n_val]}
    for o in objects:
        split_of[o] = 'test' if o == test[0] else 'val' if o in val else 'train'
        category_of[o] = cat


# %% List frames
# File names: <object>_<video>_<frame>_crop.png (RGB), with _depthcrop.png and _maskcrop.png
# beside it. Every frame takes its object's split, so no object is ever in two splits.
frames = []
for obj, split in split_of.items():
    cat = category_of[obj]
    for rgb in sorted((DATA_DIR / cat / obj).glob(f'{obj}_*_crop.png')):
        video, frame = rgb.name[len(obj) + 1:].split('_')[:2]
        frames.append({
            'split': split, 'category': cat, 'label': CATEGORIES.index(cat), 'object': obj,
            'video': int(video), 'frame': int(frame),
            'rgb': rgb.relative_to(DATA_DIR).as_posix(),
            'depth': rgb.relative_to(DATA_DIR).as_posix().replace('_crop.png', '_depthcrop.png'),
            'mask': rgb.relative_to(DATA_DIR).as_posix().replace('_crop.png', '_maskcrop.png'),
        })
frames.sort(key=lambda f: (f['label'], object_number(f['object']), f['video'], f['frame']))


# %% Check
splits_per_object = {}
for f in frames:
    splits_per_object.setdefault(f['object'], set()).add(f['split'])
assert all(len(s) == 1 for s in splits_per_object.values()), 'an object has frames in two splits'
assert set(splits_per_object) == set(split_of), 'an object has no frames'
test_objects = {o for o, s in split_of.items() if s == 'test'}
assert test_objects == {o for o in trials[TRIAL] if category_of.get(o)}, 'test objects differ from the trial'
missing = [f['depth'] for f in frames if not (DATA_DIR / f['depth']).exists()]
missing += [f['mask'] for f in frames if not (DATA_DIR / f['mask']).exists()]
assert not missing, f'{len(missing)} depth or mask files missing, e.g. {missing[:3]}'
print(f'Checks passed: {len(split_of)} objects, {len(frames)} frames, each object in one split, '
      f'every frame has its depth and mask file')


# %% Save
object_rows = [{'category': category_of[o], 'object': o, 'split': s,
                'frames': sum(f['object'] == o for f in frames)}
               for o, s in sorted(split_of.items(),
                                  key=lambda kv: (CATEGORIES.index(category_of[kv[0]]), object_number(kv[0])))]


def to_csv_text(rows):
    lines = [','.join(rows[0])] + [','.join(str(v) for v in r.values()) for r in rows]
    return '\n'.join(lines) + '\n'


for path, rows in ((OBJECTS_FILE, object_rows), (FRAMES_FILE, frames)):
    text = to_csv_text(rows)
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f'{path.name} already exists and differs from this split. The split is frozen '
                             f'once chosen; delete the file only if the whole team agrees.')
        print(f'{path.relative_to(ROOT)}: identical to the saved split')
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        print(f'{path.relative_to(ROOT)}: written ({len(rows)} rows)')


# %% Summary
print(f'\n{"category":13s} {"train":>14s} {"val":>14s} {"test":>14s}   objects (frames)')
for cat in CATEGORIES:
    cells = []
    for s in ('train', 'val', 'test'):
        objs = [r for r in object_rows if r['category'] == cat and r['split'] == s]
        cells.append(f'{len(objs)} ({sum(r["frames"] for r in objs)})')
    print(f'{cat:13s} {cells[0]:>14s} {cells[1]:>14s} {cells[2]:>14s}')
for s in ('train', 'val', 'test'):
    objs = [r for r in object_rows if r['split'] == s]
    print(f'{s:5s}: {len(objs)} objects, {sum(r["frames"] for r in objs)} frames: '
          + ', '.join(r['object'] for r in objs))
