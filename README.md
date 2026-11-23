# ELEC0144 Part II: Team 10

Team 10's working repo for ELEC0144 Machine Learning for Robotics, Assignment Part II:
Task 3 (transfer learning on RGB-D images) and Task 4 (Q-learning for robot energy management).
This README is for the team. The README for the assessor goes in `Group10-codes.zip` and is written at the end.

Part I is in a separate repo, `ELEC0144-Machine-Learning-for-Robotics` (tag `part1-submitted`).

## Open decisions
- Language: Python or MATLAB. To be decided by Wed 25 Nov. The brief prefers MATLAB because the
  hackathon is in MATLAB; Python only if all four of us agree.
- Who leads Task 3 and who leads Task 4. Everyone gets viva questions on both tasks.

## Layout (filled in once the language is chosen)
- `task3/`: Washington RGB-D experiments (ResNet-18, MobileNetV2, RGB vs depth)
- `task4/`: delivery-robot environment, Q-learning agent, rule-based controller
- `splits/`: the Task 3 training/validation/test split, committed and frozen once chosen
- `data/`: the dataset, downloaded by each member; ignored by git

## Data (Task 3)
1. Download `rgbd-dataset_eval.zip` from https://rgbd-dataset.cs.washington.edu/dataset/rgbd-dataset_eval/
2. Unzip it into `data/` in this folder. Git ignores `data/` and every `.zip`.
3. Read the dataset's `README.txt` and `testinstance_ids.txt` before choosing categories.

## Rules from the brief we keep to
- Task 3 test set = one trial from `testinstance_ids.txt`. Every image of an object stays in one split.
  The same six classes and split for 3b, 3c and 3d. No changes after seeing test results; the test set
  is only used for the final evaluation.
- Task 4: environment and Q-learning written by us, no RL toolbox or ready-made agent. Both
  controllers are compared on the same request sequences, none used in training, with epsilon = 0.
- 3d and 4d: write down the question and every member's prediction before running anything.
- Every code file starts with a code map; its last line names the AI tool used (or "none").
  The report says which AI tools were used, for what, and how their output was checked.
- Nothing shared with other groups.

## Workflow
- Pull before you start; commit and push each working change.
- Don't commit the dataset or large training output. Which saved models go in git for the viva demo: TBC.
