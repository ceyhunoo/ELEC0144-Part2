# ELEC0144 Part II: Group 10

Code for ELEC0144 Machine Learning for Robotics, Assignment Part II:
Task 3 (transfer learning on RGB-D images of household objects) and Task 4 (Q-learning for robot energy management).
Python 3.12 with [uv](https://docs.astral.sh/uv/). Part I is in a separate repo, `ELEC0144-Machine-Learning-for-Robotics`.

## Setup
1. `uv sync` in this folder installs NumPy, Matplotlib, PyTorch and torchvision at the versions in `uv.lock`.
2. Task 3 data (not in git, not in the ZIP). From https://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_eval/
   download `rgbd-dataset_eval.zip`, `README.txt` and `testinstance_ids.txt`. Unzip the zip into `data/`, so that
   `data/rgbd-dataset_eval/<category>/<object>/` exists, and put `testinstance_ids.txt` in `data/`.
3. ImageNet weights for Task 3 (not in git). Save these two files in `data/weights/`; their SHA-256 is checked when loaded:
   - https://download.pytorch.org/models/resnet18-f37072fd.pth
   - https://download.pytorch.org/models/mobilenet_v2-b0353104.pth

## Task 3: commands (run from this folder)
| Step | Command | Writes |
|---|---|---|
| Split (done once, frozen) | `uv run python task3/make_split.py` | `splits/objects.csv`, `splits/frames.csv`; a rerun checks they are unchanged |
| Example frames (Fig. 1) | `uv run python task3/show_classes.py` | `task3/results/fig_classes.png` |
| Training, four runs | `uv run python task3/train.py --model resnet18 --mode frozen`<br>`uv run python task3/train.py --model resnet18 --mode finetune`<br>`uv run python task3/train.py --model mobilenet_v2 --mode frozen`<br>`uv run python task3/train.py --model mobilenet_v2 --mode finetune` | `task3/models/<run>.pt`, `task3/results/<run>_history.csv` |
| Choice on validation, then the test evaluation | `uv run python task3/evaluate.py` | `task3/results/test_results.json`, `selection.json`, `test_predictions_<run>.csv` |
| Figures 2-4 of the report | `uv run python task3/figures.py` | `fig_validation_curves.png`, `fig_test_confusion.png`, `fig_hardest_object.png`, `hardest_object.json` |
| Viva demo | `uv run python task3/demo.py --model resnet18` (or `--model mobilenet_v2`) | prints the test results of the saved model, shows example frames |
| 3d depth: two training runs (MobileNetV2) | `uv run python task3/train.py --model mobilenet_v2 --mode frozen --modality depth`<br>`uv run python task3/train.py --model mobilenet_v2 --mode finetune --modality depth` | `task3/models/mobilenet_v2_depth_<mode>_s2026.pt`, `task3/results/mobilenet_v2_depth_<mode>_s2026_history.csv` |
| 3d: choice on validation, RGB vs depth vs RGB + depth, then the test set (about five minutes) | `uv run python task3/depth_experiment.py` | `task3/results/depth_results.json`, `test_predictions_depth_experiment.csv` |
| 3d figure and Fig. 1 | `uv run python task3/depth_figures.py`<br>`uv run python task3/show_classes.py` | `fig_depth_results.png`; `fig_classes.png` (its third row is the depth input) |
| 3d viva demo | `uv run python task3/demo.py --input depth` (or `--input both`) | test results of the depth model, or of RGB + depth |

The reported results were produced on CPU (see `task3/results/test_results.json` for the processor and PyTorch version).
Retraining on another device or PyTorch version gives slightly different numbers; the saved models in `task3/models/`
reproduce the reported accuracies and predictions exactly with `evaluate.py` or `demo.py`. The CPU times in
`test_results.json` are measured afresh on every run of `evaluate.py`, so they change slightly. The test frames are only
read by `evaluate.py`, `figures.py` and `demo.py`, never by `train.py`.

The depth runs (3d) use the same split, frames, recipe, 8 epochs, seed and selection rule as the RGB runs; only the
input differs (`depth_to_image` in `t3_common.py` turns each depth crop into a colour image) and the colour jitter is
left out. `evaluate.py` only considers the RGB runs, so its results do not change when the depth models are added.

`demo.py` and `evaluate.py` need the dataset in `data/`, `splits/` and `task3/models/`, but not the ImageNet weight files.
`demo.py` opens a figure window at the end, so run it where a display is available.

## Task 4: commands
Run in this order from this folder (or from `task4/` without the `task4/` prefix). NumPy and Matplotlib only; no GPU.
| Step | Command | Output |
|---|---|---|
| Environment checks (4a) | `uv run python task4/check_env.py` | 31 PASS lines and the example episode (Table 3) |
| Rule-based controller (4c) | `uv run python task4/rule_based.py` | the 4c measures on the 10,000 evaluation sequences |
| Q-learning training (4b), about 10 s | `uv run python task4/train_agent.py` | `task4/results/q_table_charge-1.npy`, visit counts, `history_`, `curve_` and `worked_updates_charge-1.json`; prints the learned policy and the two worked updates |
| Settings study (4b), about five minutes | `uv run python task4/settings_study.py` | `task4/results/settings_study.csv` (validation sequences, seed 1000) |
| Check against exact Q-values (4b) | `uv run python task4/exact_check.py` | `task4/results/exact_check_charge-1.json` |
| Comparison (4c), viva demo, about 1 s | `uv run python task4/compare.py` | Table 4, paired difference, states where the controllers differ; `comparison_charge-1.json` |
| Figure 5 of the report | `uv run python task4/figures.py` | `task4/results/fig_task4_charge-1.png` |
| 4d: retrained agent (charge -4), about 10 s | `uv run python task4/train_agent.py --charge-reward -4`<br>`uv run python task4/exact_check.py --charge-reward -4`<br>`uv run python task4/compare.py --charge-reward -4` | `q_table_charge-4.npy` and the other `_charge-4` files, `exact_check_charge-4.json`, `comparison_charge-4.json` |
| 4d: kept vs retrained agent, 20 seeds, Fig. 7, about five minutes | `uv run python task4/charge_cost.py` | `task4/results/charge_cost.json`, `fig_task4d.png` |
| 4d: learning curve and policy of the retrained agent (not in the report) | `uv run python task4/figures.py --charge-reward -4` | `task4/results/fig_task4_charge-4.png` |

Seeds: training 1, validation 1000, evaluation 2026 (`q_agent.py` asserts they differ). Training is deterministic for a given
NumPy version, so `train_agent.py` reproduces the saved Q-table; `charge_cost.py` checks that its seed-1 runs
match the saved tables. `charge_cost.py` reads results of the rows above (both Q-tables and visit counts,
`comparison_charge-1.json`, `exact_check_charge-1.json`), so run those first.

## Layout
- `task3/`: `t3_common.py` (shared data, image and depth preparation, models, metrics), `make_split.py`, `train.py`,
  `evaluate.py`, `figures.py`, `demo.py`, `show_classes.py`, `depth_experiment.py`, `depth_figures.py`; `models/` saved networks; `results/` histories, test results and figures
- `task4/`: `robot_env.py` (environment), `check_env.py`, `rule_based.py`, `q_agent.py` (Q-table, epsilon-greedy, update,
  training), `train_agent.py`, `settings_study.py`, `exact_check.py`, `compare.py`, `figures.py`, `charge_cost.py` (4d);
  `results/` saved Q-tables and results
- `splits/`: the frozen Task 3 split
- `data/`: dataset and ImageNet weights, downloaded by each member; ignored by git

## Rules we keep to
- Task 3 test set = one trial from `testinstance_ids.txt` (trial 9). Every image of an object stays in one split.
  The same six classes and split for 3b, 3c and 3d. No changes after seeing test results; the test set is only used
  for the final evaluation.
- Task 4: environment and Q-learning written by us, no RL toolbox or ready-made agent. Both controllers are compared
  on the same request sequences, none used in training, with epsilon = 0.
- 3d and 4d: write down the question and every member's prediction before anyone looks at the results. For 3d
  the runs were made first and their results left unopened until the predictions were written; for 4d the
  predictions were written before anyone in the group saw the results.
- Every code file starts with a code map; its last line names the AI tool used (or "none").
  The report says which AI tools were used, for what, and how their output was checked.
- Nothing shared with other groups.

## Workflow
- Pull before you start; commit and push each working change.
- Don't commit the dataset or the ImageNet weight files.
- Task 4 training must not use seed 2026: a generator with that seed replays the evaluation request sequences.
