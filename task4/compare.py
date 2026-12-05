# CODE MAP of compare.py
# Settings            the evaluation sequences (10,000, seed 2026, never used in training) and the charge reward
# Controllers         the rule-based controller and the trained agent's greedy policy (epsilon = 0)
# Evaluate            both controllers on exactly the same request sequences; the Task 4c measures
# Paired difference   per-sequence reward difference (agent minus rule-based): mean, standard error, wins and losses
# Where they differ   the states in which the two controllers choose differently, how often the agent met them,
#                     and the charges made with a request waiting or on the last decision
# Save                results/comparison_<tag>.json
# AI use              Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder after train_agent.py:  python compare.py   (viva demo, about 1 s)
# For 4d: python compare.py --charge-reward -4  (the agent trained with -4, both judged with -4)
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from robot_env import (make_request_sequences, evaluate, RobotEnv, N_EVAL, EVAL_SEED,
                       ACTION_NAMES, CHARGE)
from q_agent import greedy_controller
from rule_based import rule_based

parser = argparse.ArgumentParser()
parser.add_argument('--charge-reward', type=float, default=-1.0)
args, _ = parser.parse_known_args()
tag = f'charge{int(args.charge_reward)}'
RESULTS = Path(__file__).resolve().parent / 'results'
sequences = make_request_sequences(N_EVAL, EVAL_SEED)


# %% Controllers
q_file = RESULTS / f'q_table_{tag}.npy'
if not q_file.exists():
    raise SystemExit(f'{q_file.name} not found: run train_agent.py first')
Q = np.load(q_file)
controllers = {'rule-based': rule_based, 'Q-learning (epsilon = 0)': greedy_controller(Q)}


# %% Evaluate
results = {name: evaluate(c, sequences, args.charge_reward) for name, c in controllers.items()}
summary = {}
print(f'{N_EVAL} evaluation sequences (seed {EVAL_SEED}), charge reward {args.charge_reward}')
print(f'{"controller":26s} {"avg reward":>10s} {"deliveries":>10s} {"charges":>8s} {"failures":>8s} '
      f'{"waits":>6s} {"missed":>7s}')
for name, r in results.items():
    n = len(r['reward'])
    summary[name] = {'avg_total_reward': float(r['reward'].mean()),
                     'reward_standard_error': float(r['reward'].std(ddof=1) / np.sqrt(n)),
                     'deliveries_per_episode': float(r['delivery'].mean()),
                     'charges_per_episode': float(r['charge'].mean()),
                     'failure_percent': float(100 * r['fail'].mean()),
                     'waits_per_episode': float(r['wait'].mean()),
                     'idle_works_per_episode': float(r['idle work'].mean()),
                     'missed_requests_per_episode': float((r['requests'] - r['delivery']).mean())}
    s = summary[name]
    print(f'{name:26s} {s["avg_total_reward"]:10.3f} {s["deliveries_per_episode"]:10.3f} '
          f'{s["charges_per_episode"]:8.3f} {s["failure_percent"]:7.2f}% {s["waits_per_episode"]:6.2f} '
          f'{s["missed_requests_per_episode"]:7.3f}')


# %% Paired difference
# Both controllers met the same requests in every episode, so compare them episode by episode.
diff = results['Q-learning (epsilon = 0)']['reward'] - results['rule-based']['reward']
paired = {'mean_difference': float(diff.mean()),
          'standard_error': float(diff.std(ddof=1) / np.sqrt(len(diff))),
          'agent_better_share': float((diff > 1e-9).mean()), 'same_share': float((np.abs(diff) <= 1e-9).mean()),
          'rule_based_better_share': float((diff < -1e-9).mean())}
print(f'\nagent minus rule-based, per episode: mean {paired["mean_difference"]:+.3f} '
      f'(standard error {paired["standard_error"]:.3f}); agent better in {100 * paired["agent_better_share"]:.1f}%, '
      f'same in {100 * paired["same_share"]:.1f}%, rule-based better in {100 * paired["rule_based_better_share"]:.1f}%')


# %% Where they differ
# Replay every evaluation episode with each controller and count the states it meets.
met = {}
for name, controller in controllers.items():
    met[name] = Counter()
    env = RobotEnv(charge_reward=args.charge_reward)
    for seq in sequences:
        state, done = env.reset(seq), False
        while not done:
            met[name][state] += 1
            state, _, done, _ = env.step(controller(state))
agent = controllers['Q-learning (epsilon = 0)']
differ = sorted(((s, n) for s, n in met['Q-learning (epsilon = 0)'].items() if agent(s) != rule_based(s)),
                key=lambda x: -x[1])
print('\nstates where the agent and the rule-based controller differ (times the agent met them):')
for (b, r, k), n in differ:
    print(f'  battery {b}, request {r}, {k:2d} left: agent {ACTION_NAMES[agent((b, r, k))]:6s} '
          f'rule-based {ACTION_NAMES[rule_based((b, r, k))]:6s} ({n} times)')

# Two kinds of charge that cost something beyond the charge itself: with a request waiting (the request
# expires unserved) and on the last decision (the energy can no longer be used).
print(f'\n  {"charges per episode":26s} {"with a request waiting":>22s} {"on the last decision":>22s}')
for name, controller in controllers.items():
    charges = {s: n for s, n in met[name].items() if controller(s) == CHARGE}
    summary[name]['charges_with_request_waiting_per_episode'] = sum(n for s, n in charges.items() if s[1] == 1) / N_EVAL
    summary[name]['charges_on_last_decision_per_episode'] = sum(n for s, n in charges.items() if s[2] == 1) / N_EVAL
    print(f'  {name:26s} {summary[name]["charges_with_request_waiting_per_episode"]:22.3f} '
          f'{summary[name]["charges_on_last_decision_per_episode"]:22.3f}')


# %% Save
RESULTS.mkdir(exist_ok=True)
(RESULTS / f'comparison_{tag}.json').write_text(json.dumps(
    {'charge_reward': args.charge_reward, 'n_sequences': N_EVAL, 'seed': EVAL_SEED, 'summary': summary,
     'paired': paired,
     'differences': [{'state': list(s), 'agent': ACTION_NAMES[agent(s)], 'rule_based': ACTION_NAMES[rule_based(s)],
                      'times_met_by_agent': n} for s, n in differ]}, indent=2))
print(f'\nsaved results/comparison_{tag}.json')
