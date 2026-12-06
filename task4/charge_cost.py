# CODE MAP of charge_cost.py
# Settings           the 4d question: charging now costs -4 instead of -1; keep the agent trained at -1, or retrain?
#                    The two saved Q-tables, the seeds, the evaluation sequences
# Best policies      exact best policy at -1 and at -4 (exact_check.py): the states where the cost change alters the
#                    best action, and the most that retraining could gain
# Same sequences     rule-based, kept (-1) agent, retrained (-4) agent and the -4 best policy on the same 10,000
#                    evaluation sequences, all rewarded at -4: the Task 4c measures and paired differences
# Lead over rules    how far each controller is ahead of the rule-based controller, at -1 (Task 4c) and at -4
# Where they differ  the states where the kept and retrained agents choose differently, how often each met them,
#                    and whether the -4 best policy agrees with the retrained agent there
# Twenty seeds       both agents trained again with seeds 1-20; exact value under -4 of every kept and retrained
#                    agent; the states each one gets wrong; how often the retrained agent's choice switched in the
#                    states it gets wrong; a check with step size 0.05 (seeds 1-5)
# Why the errors     in the states the retrained agents get wrong: what the error costs, the gap between the two
#                    best actions, how much one update target varies, how often the best action was taken
# Figure             fig_task4d.png: (a) retrained agent's policy, differences from the kept agent outlined;
#                    (b) exact value under -4 of the kept and retrained agents of each seed
# Save               results/charge_cost.json
# AI use             Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder after train_agent.py, exact_check.py and compare.py have been run with and without
# --charge-reward -4 (it reads their results):  python charge_cost.py   (about five minutes: 45 training runs)
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from robot_env import (RobotEnv, make_request_sequences, evaluate, N_EVAL, EVAL_SEED, N_DECISIONS, P_REQUEST,
                       ACTION_NAMES, CHARGE, WAIT)
from q_agent import train, greedy_controller, q_index, SETTINGS, TRAIN_SEED
from rule_based import rule_based
from exact_check import exact_q, policy_value, reachable_states, outcome

OLD, NEW = -1.0, -4.0                     # charge reward in the brief, and in this exploration
SEEDS = list(range(1, 21))                # seed 1 is the run used in the report (train_agent.py)
ALPHA_CHECK, ALPHA_CHECK_SEEDS = 0.05, [1, 2, 3, 4, 5]   # the smaller step size of the settings study
assert EVAL_SEED not in SEEDS
RESULTS = Path(__file__).resolve().parent / 'results'
Q_kept = np.load(RESULTS / 'q_table_charge-1.npy')        # trained at -1 (Task 4b), kept unchanged
Q_retrained = np.load(RESULTS / 'q_table_charge-4.npy')   # same settings and seed, trained at -4
sequences = make_request_sequences(N_EVAL, EVAL_SEED)
reachable = reachable_states()
out = {'charge_reward_old': OLD, 'charge_reward_new': NEW, 'settings': SETTINGS, 'seeds': SEEDS}


def best_actions(Q_star, s):
    """All actions whose exact Q-value equals the best one in state s."""
    q = Q_star[q_index(s)]
    return {int(a) for a in np.flatnonzero(np.isclose(q, q.max()))}


def gap(Q_star, s):
    """Exact Q-value of the best action minus that of the second-best action in state s."""
    q = np.sort(Q_star[q_index(s)])
    return float(q[-1] - q[-2])


# %% Best policies
Q_old, Q_new = exact_q(OLD), exact_q(NEW)
best_old = greedy_controller(Q_old)        # the best policy for each cost: the greedy policy of the exact Q-values
best_new = greedy_controller(Q_new)
changed = [s for s in reachable if best_new(s) not in best_actions(Q_old, s)]
out['best_policy_changes'] = [{'state': list(s), 'best_at_old': ACTION_NAMES[best_old(s)],
                               'best_at_new': ACTION_NAMES[best_new(s)],
                               'q_star_new': [round(float(x), 4) for x in Q_new[q_index(s)]],
                               'charge_minus_wait_old': float(Q_old[q_index(s)][CHARGE] - Q_old[q_index(s)][WAIT]),
                               'charge_minus_wait_new': float(Q_new[q_index(s)][CHARGE] - Q_new[q_index(s)][WAIT])}
                              for s in changed]
out['exact_best_new'] = float(policy_value(best_new, NEW))
out['exact_old_best_policy_under_new'] = float(policy_value(best_old, NEW))
out['most_retraining_can_gain'] = out['exact_best_new'] - out['exact_old_best_policy_under_new']
out['smallest_gap_old'] = min(gap(Q_old, s) for s in reachable)
out['smallest_gap_new'] = min(gap(Q_new, s) for s in reachable)
print(f'best policy at {NEW:g} differs from the best policy at {OLD:g} in {len(changed)} reachable state(s):')
for c in out['best_policy_changes']:
    print(f'  state {tuple(c["state"])}: {c["best_at_old"]} -> {c["best_at_new"]}, Q* at {NEW:g} {c["q_star_new"]}; '
          f'Charge minus Wait {c["charge_minus_wait_old"]:+.2f} at {OLD:g}, '
          f'{c["charge_minus_wait_new"]:+.2f} at {NEW:g}')
print(f'exact expected reward under {NEW:g}: best policy {out["exact_best_new"]:.3f}, '
      f'best policy for {OLD:g} {out["exact_old_best_policy_under_new"]:.3f}; '
      f'the most retraining can gain is {out["most_retraining_can_gain"]:.3f} per episode')
print(f'smallest gap between the two best actions: {out["smallest_gap_old"]:.3f} at {OLD:g}, '
      f'{out["smallest_gap_new"]:.3f} at {NEW:g}')


# %% Same sequences
controllers = {'rule-based': rule_based, 'kept (trained at -1)': greedy_controller(Q_kept),
               'retrained (trained at -4)': greedy_controller(Q_retrained), 'best policy at -4 (exact)': best_new}
results = {name: evaluate(c, sequences, NEW) for name, c in controllers.items()}
met = {}                                  # states each controller meets on the evaluation sequences
for name, c in controllers.items():
    met[name] = Counter()
    env = RobotEnv(charge_reward=NEW)
    for seq in sequences:
        state, done = env.reset(seq), False
        while not done:
            met[name][state] += 1
            state, _, done, _ = env.step(c(state))
summary = {}
print(f'\n{N_EVAL} evaluation sequences (seed {EVAL_SEED}), every controller rewarded with charge {NEW:g}')
print(f'{"controller":27s} {"reward":>7s} {"(SE)":>6s} {"deliv.":>6s} {"charges":>7s} {"waits":>6s} '
      f'{"missed":>6s} {"fail %":>6s} {"ch.req":>6s} {"ch.last":>7s}')
for name, r in results.items():
    n = len(r['reward'])
    charges = {s: m for s, m in met[name].items() if controllers[name](s) == CHARGE}
    summary[name] = {'avg_total_reward': float(r['reward'].mean()),
                     'reward_standard_error': float(r['reward'].std(ddof=1) / np.sqrt(n)),
                     'deliveries_per_episode': float(r['delivery'].mean()),
                     'charges_per_episode': float(r['charge'].mean()),
                     'waits_per_episode': float(r['wait'].mean()),
                     'missed_requests_per_episode': float((r['requests'] - r['delivery']).mean()),
                     'failure_percent': float(100 * r['fail'].mean()),
                     'charges_with_request_waiting_per_episode': sum(m for s, m in charges.items() if s[1] == 1) / n,
                     'charges_on_last_decision_per_episode': sum(m for s, m in charges.items() if s[2] == 1) / n,
                     'exact_expected_reward': float(policy_value(controllers[name], NEW))}
    s = summary[name]
    print(f'{name:27s} {s["avg_total_reward"]:7.3f} {s["reward_standard_error"]:6.3f} '
          f'{s["deliveries_per_episode"]:6.3f} {s["charges_per_episode"]:7.3f} {s["waits_per_episode"]:6.3f} '
          f'{s["missed_requests_per_episode"]:6.3f} {s["failure_percent"]:6.2f} '
          f'{s["charges_with_request_waiting_per_episode"]:6.3f} {s["charges_on_last_decision_per_episode"]:7.3f}')
out['summary_new'] = summary


def paired(a, b):
    """Episode-by-episode reward difference a minus b on the same sequences."""
    d = results[a]['reward'] - results[b]['reward']
    return {'mean_difference': float(d.mean()), 'standard_error': float(d.std(ddof=1) / np.sqrt(len(d))),
            'first_better_share': float((d > 1e-9).mean()), 'same_share': float((np.abs(d) <= 1e-9).mean()),
            'second_better_share': float((d < -1e-9).mean())}


out['paired'] = {'retrained minus kept': paired('retrained (trained at -4)', 'kept (trained at -1)'),
                 'retrained minus rule-based': paired('retrained (trained at -4)', 'rule-based'),
                 'kept minus rule-based': paired('kept (trained at -1)', 'rule-based'),
                 'best at -4 minus rule-based': paired('best policy at -4 (exact)', 'rule-based'),
                 'best at -4 minus kept': paired('best policy at -4 (exact)', 'kept (trained at -1)')}
print()
for key, p in out['paired'].items():
    print(f'{key:28s} mean {p["mean_difference"]:+.3f} (SE {p["standard_error"]:.3f}); first better in '
          f'{100 * p["first_better_share"]:.1f}%, same in {100 * p["same_share"]:.1f}%, '
          f'second better in {100 * p["second_better_share"]:.1f}%')


# %% Lead over rules
# The agent's lead over the rule-based controller at -1 (Task 4c, compare.py) and at -4, on the same evaluation
# sequences; the exact values (exact_check.py) are given beside them.
cmp_old = json.loads((RESULTS / 'comparison_charge-1.json').read_text())
exact_old = json.loads((RESULTS / 'exact_check_charge-1.json').read_text())
rule_exact_new = summary['rule-based']['exact_expected_reward']
out['lead_over_rule_based'] = {
    'at -1, agent trained at -1 (Task 4c)': {'evaluation': cmp_old['paired']['mean_difference'],
                                             'exact': exact_old['expected_reward_learned']
                                             - exact_old['expected_reward_rule_based']},
    'at -4, kept agent': {'evaluation': out['paired']['kept minus rule-based']['mean_difference'],
                          'exact': summary['kept (trained at -1)']['exact_expected_reward'] - rule_exact_new},
    'at -4, best policy': {'evaluation': out['paired']['best at -4 minus rule-based']['mean_difference'],
                           'exact': out['exact_best_new'] - rule_exact_new},
    'at -4, retrained agent': {'evaluation': out['paired']['retrained minus rule-based']['mean_difference'],
                               'exact': summary['retrained (trained at -4)']['exact_expected_reward'] - rule_exact_new}}
# The kept agent makes the same moves at -1 and -4, so its lead shrinks by 3 x (its charges - the rules' charges).
out['kept_extra_charges_cost'] = 3 * (summary['kept (trained at -1)']['charges_per_episode']
                                      - summary['rule-based']['charges_per_episode'])
print('\nlead over the rule-based controller (evaluation sequences / exact):')
for key, v in out['lead_over_rule_based'].items():
    print(f'  {key:38s} {v["evaluation"]:+.3f} / {v["exact"]:+.3f}')
print(f'  3 x the kept agent\'s extra charges per episode: {out["kept_extra_charges_cost"]:.3f}')


# %% Where they differ
kept, retrained = controllers['kept (trained at -1)'], controllers['retrained (trained at -4)']
differ = [s for s in reachable if kept(s) != retrained(s)]
out['kept_vs_retrained'] = [{'state': list(s), 'kept': ACTION_NAMES[kept(s)], 'retrained': ACTION_NAMES[retrained(s)],
                             'best_at_new': sorted(ACTION_NAMES[a] for a in best_actions(Q_new, s)),
                             'retrained_is_best_at_new': retrained(s) in best_actions(Q_new, s),
                             'times_met_by_kept': met['kept (trained at -1)'][s],
                             'times_met_by_retrained': met['retrained (trained at -4)'][s]} for s in differ]
print(f'\nstates where the kept and retrained agents differ ({len(differ)}), times met in {N_EVAL} episodes:')
for d in out['kept_vs_retrained']:
    print(f'  state {tuple(d["state"])}: kept {d["kept"]:6s} retrained {d["retrained"]:6s} best at {NEW:g} '
          f'{"/".join(d["best_at_new"]):6s} met {d["times_met_by_kept"]} / {d["times_met_by_retrained"]} times')


# %% Twenty seeds
# Each seed gives a slightly different agent (constant step size), so one run per cost is not enough to say
# whether retraining helps. Exact values remove the evaluation noise; only the training noise is left.
WATCH = [(0, 0, 2), (0, 1, 2), (2, 0, 4)]   # the states the seed-1 retrained agent gets wrong


def wrong_states(Q, Q_star):
    """Reachable states where the greedy action of Q is not a best action."""
    return [s for s in reachable if int(np.argmax(Q[q_index(s)])) not in best_actions(Q_star, s)]


def switches_and_share(history, s, best):
    """How often the greedy action in state s changed during training, and in what share of the last
    10,000 episodes it was the best action (read from the history written by train(watch_states=...))."""
    greedy = np.array([h[f'greedy {s}'] for h in history])
    return int((greedy[1:] != greedy[:-1]).sum()), float((greedy[-10000:] == best).mean())


per_seed = []
for seed in SEEDS:
    # train() returns the Q-table, visit counts, history, curve and recorded updates; only some are needed here
    Qk, *_ = train(seed=seed, charge_reward=OLD, **SETTINGS)
    Qr, _, history_r, _, _ = train(seed=seed, charge_reward=NEW, watch_states=WATCH, **SETTINGS)
    if seed == TRAIN_SEED:                # the saved tables must be the seed-1 runs
        assert np.array_equal(Qk, Q_kept) and np.array_equal(Qr, Q_retrained)
    row = {'seed': seed,
           'kept_value_new': float(policy_value(greedy_controller(Qk), NEW)),
           'retrained_value_new': float(policy_value(greedy_controller(Qr), NEW)),
           'kept_wrong_states_at_old': [list(s) for s in wrong_states(Qk, Q_old)],
           'retrained_wrong_states_at_new': [list(s) for s in wrong_states(Qr, Q_new)],
           'retrained_wrong_actions': {str(s): ACTION_NAMES[int(np.argmax(Qr[q_index(s)]))]
                                       for s in wrong_states(Qr, Q_new)},
           'kept_wrong_loss': [], 'watched': {}}
    row['retraining_gain'] = row['retrained_value_new'] - row['kept_value_new']
    # what each of the kept agent's non-best choices costs each time it is made, at -1 and at -4
    for s in wrong_states(Qk, Q_old):
        a = int(np.argmax(Qk[q_index(s)]))
        row['kept_wrong_loss'].append({'state': list(s), 'action': ACTION_NAMES[a],
                                       'loss_old': float(Q_old[q_index(s)].max() - Q_old[q_index(s) + (a,)]),
                                       'loss_new': float(Q_new[q_index(s)].max() - Q_new[q_index(s) + (a,)])})
    for s in WATCH:
        n_switch, share = switches_and_share(history_r, s, best_new(s))
        row['watched'][str(s)] = {'switches': n_switch, 'best_greedy_share_last_10000': share}
    if seed in ALPHA_CHECK_SEEDS:
        # the same settings with only alpha changed ({**SETTINGS, ...} copies the dict with one value replaced)
        Qs, *_ = train(seed=seed, charge_reward=NEW, **{**SETTINGS, 'alpha': ALPHA_CHECK})
        row['retrained_alpha_check_value_new'] = float(policy_value(greedy_controller(Qs), NEW))
        row['retrained_alpha_check_wrong_states_at_new'] = [list(s) for s in wrong_states(Qs, Q_new)]
    per_seed.append(row)
    print(f'seed {seed:2d}: under {NEW:g} kept {row["kept_value_new"]:.3f}, retrained '
          f'{row["retrained_value_new"]:.3f} (gain {row["retraining_gain"]:+.3f}); kept wrong at {OLD:g} in '
          f'{len(row["kept_wrong_states_at_old"])}, retrained wrong at {NEW:g} in '
          f'{len(row["retrained_wrong_states_at_new"])} states')
    for w in row['kept_wrong_loss']:
        print(f'    kept agent: {w["action"]} in {tuple(w["state"])}, {w["loss_old"]:.2f} below the best at {OLD:g}, '
              f'{w["loss_new"]:.2f} at {NEW:g}')

k_vals = np.array([r['kept_value_new'] for r in per_seed])
r_vals = np.array([r['retrained_value_new'] for r in per_seed])
gains = r_vals - k_vals
kept_ok = np.array([not r['kept_wrong_states_at_old'] for r in per_seed])   # kept agent optimal at -1
a_vals = np.array([r['retrained_alpha_check_value_new'] for r in per_seed if 'retrained_alpha_check_value_new' in r])
out['per_seed'] = per_seed
out['seeds_summary'] = {
    'n_seeds': len(SEEDS), 'kept_mean': float(k_vals.mean()), 'retrained_mean': float(r_vals.mean()),
    'kept_min': float(k_vals.min()), 'kept_max': float(k_vals.max()),
    'retrained_min': float(r_vals.min()), 'retrained_max': float(r_vals.max()),
    'gain_mean': float(gains.mean()), 'gain_standard_error': float(gains.std(ddof=1) / np.sqrt(len(gains))),
    'gain_min': float(gains.min()), 'gain_max': float(gains.max()),
    'retrained_better_seeds': int((gains > 1e-9).sum()),
    'retrained_optimal_seeds': int(np.isclose(r_vals, out['exact_best_new']).sum()),
    'kept_optimal_at_old_seeds': int(kept_ok.sum()),
    'gain_when_kept_optimal': {'n': int(kept_ok.sum()), 'mean': float(gains[kept_ok].mean()),
                               'min': float(gains[kept_ok].min()), 'max': float(gains[kept_ok].max())},
    'gain_when_kept_not_optimal': {'n': int((~kept_ok).sum()), 'mean': float(gains[~kept_ok].mean()),
                                   'min': float(gains[~kept_ok].min()), 'max': float(gains[~kept_ok].max()),
                                   'retrained_better': int((gains[~kept_ok] > 1e-9).sum())},
    'alpha_check': {'alpha': ALPHA_CHECK, 'seeds': ALPHA_CHECK_SEEDS, 'values': [float(v) for v in a_vals],
                    'optimal_seeds': int(np.isclose(a_vals, out['exact_best_new']).sum())}}
f = out['seeds_summary']
print(f'\nmean under {NEW:g} over {len(SEEDS)} seeds: kept {f["kept_mean"]:.3f}, retrained {f["retrained_mean"]:.3f}; '
      f'gain {f["gain_mean"]:+.3f} (SE {f["gain_standard_error"]:.3f}), from {f["gain_min"]:+.3f} to '
      f'{f["gain_max"]:+.3f}; retrained better for {f["retrained_better_seeds"]}, optimal for '
      f'{f["retrained_optimal_seeds"]}')
for key in ('gain_when_kept_optimal', 'gain_when_kept_not_optimal'):
    g = f[key]
    print(f'  {key} ({g["n"]} seeds): mean {g["mean"]:+.3f}, from {g["min"]:+.3f} to {g["max"]:+.3f}')
print(f'  alpha {ALPHA_CHECK}, seeds {ALPHA_CHECK_SEEDS}: {np.round(a_vals, 3)}, '
      f'optimal for {f["alpha_check"]["optimal_seeds"]}')


# %% Why the errors
# The update target of an action is reward + max Q(next state). The next state depends on whether a request
# arrives (chance 0.7), so the target varies by sqrt(0.7 x 0.3) x (difference between the two next-state values).
# With a constant step size alpha the estimate is an exponentially weighted average of such targets: its standard
# deviation settles near target spread x sqrt(alpha / (2 - alpha)).
def target_spread(Q_star, s, a):
    """Standard deviation of the update target of action a in state s, with the exact values Q_star (cost NEW)."""
    _, b2, done = outcome(*s, a, NEW)
    if done:
        return 0.0
    k = s[2]
    v_request, v_none = Q_star[b2, 1, k - 2].max(), Q_star[b2, 0, k - 2].max()   # next state has k - 1 left
    return float(np.sqrt(P_REQUEST * (1 - P_REQUEST)) * abs(v_request - v_none))


def loss_if_changed(s, a):
    """Exact expected reward lost when the -4 best policy takes action a in state s and is otherwise unchanged."""
    changed_policy = lambda state: a if state == s else best_new(state)
    return out['exact_best_new'] - float(policy_value(changed_policy, NEW))


visits_kept = np.load(RESULTS / 'visits_charge-1.npy')
visits_retrained = np.load(RESULTS / 'visits_charge-4.npy')
wrong_any = sorted({tuple(s) for r in per_seed for s in r['retrained_wrong_states_at_new']})
alpha = SETTINGS['alpha']
out['why'] = []
for s in wrong_any:
    a = best_new(s)
    # the action the retrained agents chose instead (the most common one if they differ)
    wrong = Counter(r['retrained_wrong_actions'][str(s)] for r in per_seed
                    if str(s) in r['retrained_wrong_actions']).most_common(1)[0][0]
    spread = target_spread(Q_new, s, a)
    row = {'state': list(s), 'best_action_at_new': ACTION_NAMES[a],
           'seeds_wrong': sum(list(s) in r['retrained_wrong_states_at_new'] for r in per_seed),
           'seeds_wrong_alpha_check': sum(list(s) in r.get('retrained_alpha_check_wrong_states_at_new', [])
                                          for r in per_seed),
           'wrong_action': wrong, 'loss_of_wrong_action': loss_if_changed(s, ACTION_NAMES.index(wrong)),
           'gap_old': gap(Q_old, s), 'gap_new': gap(Q_new, s), 'target_spread': spread,
           'estimate_spread': spread * np.sqrt(alpha / (2 - alpha)),
           'estimate_spread_alpha_check': spread * np.sqrt(ALPHA_CHECK / (2 - ALPHA_CHECK)),
           'updates_of_best_action_seed1_kept': int(visits_kept[q_index(s) + (a,)]),
           'updates_of_best_action_seed1_retrained': int(visits_retrained[q_index(s) + (a,)]),
           'share_of_visits_best_action_seed1_kept': float(visits_kept[q_index(s) + (a,)]
                                                           / visits_kept[q_index(s)].sum()),
           'share_of_visits_best_action_seed1_retrained': float(visits_retrained[q_index(s) + (a,)]
                                                                / visits_retrained[q_index(s)].sum()),
           'retrained_seed1_error_of_best_action': float(Q_retrained[q_index(s) + (a,)] - Q_new[q_index(s) + (a,)])}
    if s in WATCH:
        sw = [r['watched'][str(s)]['switches'] for r in per_seed]
        sh = [r['watched'][str(s)]['best_greedy_share_last_10000'] for r in per_seed]
        row.update({'switches_min': min(sw), 'switches_max': max(sw), 'switches_median': float(np.median(sw)),
                    'best_greedy_share_last_10000_median': float(np.median(sh)),
                    'best_greedy_share_last_10000_max': float(max(sh))})
    out['why'].append(row)
    print(f'state {s}: best {ACTION_NAMES[a]}, wrong for {row["seeds_wrong"]} of {len(SEEDS)} seeds (alpha '
          f'{ALPHA_CHECK}: {row["seeds_wrong_alpha_check"]} of {len(ALPHA_CHECK_SEEDS)}); {wrong} there costs '
          f'{row["loss_of_wrong_action"]:.3f}; gap {row["gap_old"]:.2f} at {OLD:g}, {row["gap_new"]:.2f} at {NEW:g}; '
          f'target spread {spread:.2f}, estimate spread {row["estimate_spread"]:.2f}; best action taken on '
          f'{100 * row["share_of_visits_best_action_seed1_kept"]:.0f}% of visits at {OLD:g}, '
          f'{100 * row["share_of_visits_best_action_seed1_retrained"]:.0f}% at {NEW:g} (seed 1)')
    if s in WATCH:
        print(f'    greedy action switched {row["switches_min"]}-{row["switches_max"]} times per run; best action '
              f'greedy after a median {100 * row["best_greedy_share_last_10000_median"]:.0f}% of the last 10,000 '
              f'episodes '
              f'(highest {100 * row["best_greedy_share_last_10000_max"]:.0f}%)')


# %% Figure
matplotlib.rcParams.update({'font.size': 8})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={'width_ratios': [1.25, 1]})
rows = [(4, 1), (4, 0), (2, 1), (2, 0), (0, 1), (0, 0)]
reach = set(reachable)
grid = np.full((len(rows), N_DECISIONS), 3)          # 3 = unreachable
for i, (b, r) in enumerate(rows):
    for j, k in enumerate(range(N_DECISIONS, 0, -1)):
        if (b, r, k) in reach:
            grid[i, j] = retrained((b, r, k))
ax1.imshow(grid, cmap=ListedColormap(['#4C9F70', '#E1A33B', '#9DB4D3', '#E6E6E6']), vmin=-0.5, vmax=3.5,
           aspect='auto')
letters = {0: 'W', 1: 'C', 2: 'Wt', 3: ''}
for i, (b, r) in enumerate(rows):
    for j, k in enumerate(range(N_DECISIONS, 0, -1)):
        ax1.text(j, i, letters[grid[i, j]], ha='center', va='center', fontsize=6)
        s = (b, r, k)
        if s in reach and kept(s) != retrained(s):
            ok = retrained(s) in best_actions(Q_new, s)          # solid black if right at -4, red dashed if not
            ax1.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, lw=1.5,
                                    ec='black' if ok else 'tab:red', ls='-' if ok else '--'))
ax1.set_xticks(range(N_DECISIONS), [str(k) for k in range(N_DECISIONS, 0, -1)])
ax1.set_yticks(range(len(rows)), [f'b={b}, r={r}' for b, r in rows])
ax1.set_xlabel('decisions left k')
ax1.set_title('(a) Retrained agent; outlined: differs from kept agent', fontsize=8)

x = np.array(SEEDS)
ax2.plot(x - 0.15, k_vals, 'o', color='tab:blue', ms=3.5, label='kept (trained at −1)')
ax2.plot(x + 0.15, r_vals, 's', color='tab:orange', ms=3.5, label='retrained (trained at −4)')
ax2.axhline(out['exact_best_new'], color='black', lw=1, label='best policy for −4')
ax2.axhline(out['exact_old_best_policy_under_new'], color='0.5', ls=':', lw=1, label='best policy for −1')
ax2.set_xticks(SEEDS[::2] if len(SEEDS) > 10 else SEEDS)
ax2.set_xlabel('training seed')
ax2.set_ylabel('expected reward at −4')
ax2.legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False)
ax2.grid(alpha=0.3)
ax2.set_title(f'(b) Kept vs retrained, {len(SEEDS)} seeds', fontsize=8)
plt.tight_layout(pad=0.4, w_pad=2)
plt.savefig(RESULTS / 'fig_task4d.png', dpi=250)


# %% Save
(RESULTS / 'charge_cost.json').write_text(json.dumps(out, indent=2))
print('\nsaved results/charge_cost.json and results/fig_task4d.png')
