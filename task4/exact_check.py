# CODE MAP of exact_check.py
# Settings      charge reward and gamma (the training values) and the saved Q-table to check
# One step      outcome(): reward, battery afterwards and episode end of one action, taken from robot_env.py itself;
#               reachable_states(): the states an episode can reach from its start
# Exact values  exact_q(): the true Q-values by backward induction over the decisions left (planning with the
#               known rules, as in Lecture 7); a check on the learned table, never used by the agent
# Policy value  policy_value(): exact expected total reward of a fixed controller, from the start of an episode
# Comparison    learned against exact Q-values on the states the robot can reach; whether the learned greedy action
#               is one of the best actions; exact expected reward of the rule-based, learned and best controllers
# AI use        Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder after train_agent.py:  python exact_check.py   (add --charge-reward -4 for 4d)
import argparse
import json
from pathlib import Path

import numpy as np

from robot_env import RobotEnv, N_DECISIONS, P_REQUEST, BATTERY_MAX
from q_agent import Q_SHAPE, N_ACTIONS, q_index, SETTINGS
from rule_based import rule_based

parser = argparse.ArgumentParser()
parser.add_argument('--charge-reward', type=float, default=-1.0)
args, _ = parser.parse_known_args()
GAMMA = SETTINGS['gamma']                             # the training value (q_agent.py)
RESULTS = Path(__file__).resolve().parent / 'results'
tag = f'charge{int(args.charge_reward)}'


# %% One step
def outcome(battery, request, decisions_left, action, charge_reward):
    """Reward, battery afterwards and whether the episode ends, for one action from one state.
    Uses RobotEnv.step itself (with a replayed request sequence), so the exact model cannot
    disagree with the environment the agent was trained in."""
    env = RobotEnv(charge_reward=charge_reward)
    env.reset(np.full(N_DECISIONS, request))
    env.battery, env.request = battery, request
    env.decisions_left, env.t = decisions_left, N_DECISIONS - decisions_left
    _, reward, done, _ = env.step(action)
    return reward, env.battery, done


def reachable_states():
    """Every state an episode can reach from a full battery with 12 decisions left, whatever the actions.
    The battery starts at 4 and changes by 2, so only 4, 2 and 0 occur, and not at every time."""
    frontier = {(BATTERY_MAX, r, N_DECISIONS) for r in (0, 1)}
    seen = set(frontier)
    while frontier:
        new = set()
        for b, r, k in frontier:
            for a in range(N_ACTIONS):
                _, b2, done = outcome(b, r, k, a, -1.0)
                if not done:
                    new |= {(b2, r2, k - 1) for r2 in (0, 1)}
        frontier = new - seen
        seen |= frontier
    return sorted(seen)


# %% Exact values
def exact_q(charge_reward, gamma=GAMMA):
    """Q*(state, action) for every state, working backwards from 1 decision left to 12.
    Q*(b, r, k, a) = reward + gamma * [0.7 V*(b', 1, k-1) + 0.3 V*(b', 0, k-1)],  V* = max over actions,
    and just the reward when the action ends the episode."""
    Q = np.zeros(Q_SHAPE)
    V = np.zeros(Q_SHAPE[:3])
    for k in range(1, N_DECISIONS + 1):
        for b in range(BATTERY_MAX + 1):
            for r in (0, 1):
                for a in range(N_ACTIONS):
                    reward, b2, done = outcome(b, r, k, a, charge_reward)
                    future = 0.0 if done else P_REQUEST * V[b2, 1, k - 2] + (1 - P_REQUEST) * V[b2, 0, k - 2]
                    Q[b, r, k - 1, a] = reward + gamma * future
                V[b, r, k - 1] = Q[b, r, k - 1].max()
    return Q


# %% Policy value
def policy_value(controller, charge_reward, gamma=GAMMA):
    """Exact expected total reward of a controller over a whole episode (full battery, 12 decisions)."""
    V = np.zeros(Q_SHAPE[:3])
    for k in range(1, N_DECISIONS + 1):
        for b in range(BATTERY_MAX + 1):
            for r in (0, 1):
                reward, b2, done = outcome(b, r, k, controller((b, r, k)), charge_reward)
                future = 0.0 if done else P_REQUEST * V[b2, 1, k - 2] + (1 - P_REQUEST) * V[b2, 0, k - 2]
                V[b, r, k - 1] = reward + gamma * future
    return P_REQUEST * V[BATTERY_MAX, 1, N_DECISIONS - 1] + (1 - P_REQUEST) * V[BATTERY_MAX, 0, N_DECISIONS - 1]


# %% Comparison
if __name__ == '__main__':
    Q_learned = np.load(RESULTS / f'q_table_{tag}.npy')
    visits = np.load(RESULTS / f'visits_{tag}.npy')
    Q_star = exact_q(args.charge_reward)
    reachable = reachable_states()
    diffs = np.array([Q_learned[q_index(s)] - Q_star[q_index(s)] for s in reachable])
    n_visits = np.array([visits[q_index(s)] for s in reachable])
    value_error = np.array([Q_learned[q_index(s)].max() - Q_star[q_index(s)].max() for s in reachable])
    learned_action = [int(np.argmax(Q_learned[q_index(s)])) for s in reachable]
    best_actions = [set(np.flatnonzero(np.isclose(Q_star[q_index(s)], Q_star[q_index(s)].max()))) for s in reachable]
    agree = [a in best for a, best in zip(learned_action, best_actions)]
    disagree = [(s, a, sorted(int(x) for x in best)) for s, a, best, ok
                in zip(reachable, learned_action, best_actions, agree) if not ok]
    learned_controller = lambda s: int(np.argmax(Q_learned[q_index(s)]))
    best_controller = lambda s: int(np.argmax(Q_star[q_index(s)]))
    out = {'charge_reward': args.charge_reward, 'gamma': GAMMA, 'reachable_states': len(reachable),
           'mean_abs_q_error': float(np.abs(diffs).mean()), 'max_abs_q_error': float(np.abs(diffs).max()),
           'entries': int(n_visits.size), 'fewest_updates_of_an_entry': int(n_visits.min()),
           'mean_abs_value_error': float(np.abs(value_error).mean()),
           'max_abs_value_error': float(np.abs(value_error).max()),
           'greedy_action_is_optimal_share': float(np.mean(agree)), 'states_with_other_action': disagree,
           'expected_reward_rule_based': float(policy_value(rule_based, args.charge_reward)),
           'expected_reward_learned': float(policy_value(learned_controller, args.charge_reward)),
           'expected_reward_best_possible': float(policy_value(best_controller, args.charge_reward))}
    (RESULTS / f'exact_check_{tag}.json').write_text(json.dumps(out, indent=2))
    print(f'charge reward {args.charge_reward}: {len(reachable)} reachable states')
    print(f'  learned vs exact Q-values: mean |error| {out["mean_abs_q_error"]:.3f}, max {out["max_abs_q_error"]:.3f}')
    print(f'    {out["entries"]} entries (reachable states x 3 actions), each updated at least '
          f'{out["fewest_updates_of_an_entry"]} times')
    print(f'  value of the best action, max_a Q: mean |error| {out["mean_abs_value_error"]:.3f}, '
          f'max {out["max_abs_value_error"]:.3f}')
    print(f'  learned greedy action is a best action in {100 * out["greedy_action_is_optimal_share"]:.1f}% of states')
    for s, a, best in disagree:
        print(f'    state {s}: learned action {a}, best {best}, Q* {np.round(Q_star[q_index(s)], 3)}')
    print(f'  exact expected total reward: rule-based {out["expected_reward_rule_based"]:.3f}, '
          f'learned {out["expected_reward_learned"]:.3f}, best possible {out["expected_reward_best_possible"]:.3f}')
