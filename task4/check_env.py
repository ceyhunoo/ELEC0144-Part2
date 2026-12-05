# CODE MAP of check_env.py
# Settings          imports the environment, seed for the random checks, check() helper that prints PASS / FAIL
# Reward table      one step from a chosen state for every row of the brief's table, plus the edge cases
# Request expiry    an unserved request is gone at the next decision (Wait, Charge, idle Work)
# Episode end       exactly 12 decisions without failure; the episode stops at the failing decision; a step after
#                   the end, or fresh draws without a random generator, are refused with an error
# Request draws     request rate 0.7, independent of the previous request and of the action just taken
# Battery values    which battery levels an episode can reach from a full battery
# Example episode   one hand-chosen episode that uses every row of the table, printed step by step for the report
# Result            number of failed checks
# AI use            Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder:  python check_env.py
import numpy as np
from robot_env import (RobotEnv, make_request_sequences, WORK, CHARGE, WAIT, ACTION_NAMES,
                       N_DECISIONS, P_REQUEST)

CHECK_SEED = 7          # only for the random checks below; not the training or evaluation seed
failures = []


def check(name, ok, detail=''):
    print(f'{"PASS" if ok else "FAIL"}  {name}  {detail}')
    if not ok:
        failures.append(name)


def one_step(battery, request, action, decisions_left=N_DECISIONS, charge_reward=-1.0):
    """Put the robot in the state (battery, request, decisions_left), take one action,
    return (reward, battery afterwards, done, event)."""
    env = RobotEnv(rng=np.random.default_rng(CHECK_SEED), charge_reward=charge_reward)
    env.reset()
    env.battery, env.request = battery, request
    env.decisions_left, env.t = decisions_left, N_DECISIONS - decisions_left
    _, reward, done, event = env.step(action)
    return reward, env.battery, done, event


# %% Reward table
# (battery, request, action) -> expected (reward, battery afterwards, episode ends?)
print('Reward table: one step from 12 decisions left')
cases = [
    (4, 1, WORK,   +6.0, 2, False, 'Work, request, battery 4: delivery'),
    (2, 1, WORK,   +6.0, 0, False, 'Work, request, battery 2: delivery (exactly 2 is enough)'),
    (1, 1, WORK,  -10.0, 1, True,  'Work, request, battery 1: fail, episode ends'),
    (0, 1, WORK,  -10.0, 0, True,  'Work, request, battery 0: fail, episode ends'),
    (4, 0, WORK,   -2.0, 4, False, 'Work, no request, battery 4: battery unchanged'),
    (0, 0, WORK,   -2.0, 0, False, 'Work, no request, battery 0: no failure without a request'),
    (0, 0, CHARGE, -1.0, 2, False, 'Charge, battery 0 -> 2'),
    (2, 1, CHARGE, -1.0, 4, False, 'Charge with a request, battery 2 -> 4'),
    (3, 0, CHARGE, -1.0, 4, False, 'Charge, battery 3 -> 4 (capped)'),
    (4, 0, CHARGE, -1.0, 4, False, 'Charge, battery full: stays 4, still costs -1'),
    (2, 1, WAIT,   -0.2, 2, False, 'Wait with a request'),
    (0, 0, WAIT,   -0.2, 0, False, 'Wait without a request'),
]
for b, r, a, exp_reward, exp_battery, exp_done, name in cases:
    reward, battery, done, _ = one_step(b, r, a)
    check(name, (reward, battery, done) == (exp_reward, exp_battery, exp_done),
          f'-> reward {reward:+g}, battery {battery}, done {done}')

reward, battery, done, _ = one_step(2, 0, CHARGE, charge_reward=-4.0)
check('Charge with charge_reward = -4 (4d setting)', (reward, battery, done) == (-4.0, 4, False),
      f'-> reward {reward:+g}, battery {battery}')
reward, battery, done, _ = one_step(4, 1, WORK, decisions_left=1)
check('Delivery on the last decision ends the episode', (reward, done) == (6.0, True),
      f'-> reward {reward:+g}, done {done}')


# %% Request expiry
# Replay requests 1, 0, 0, ...: if the first request were carried over, the second
# decision would still show a request.
print('\nRequest expiry: requests 1, 0, ... replayed')
for action in (WAIT, CHARGE, WORK):       # Work here serves the request (battery 4)
    env = RobotEnv()
    seq = np.zeros(N_DECISIONS, dtype=int)
    seq[0] = 1
    env.reset(seq)
    next_state, _, _, event = env.step(action)
    check(f'{ACTION_NAMES[action]} at decision 1 (request): no request at decision 2',
          next_state[1] == 0, f'-> event {event}, next state {next_state}')


# %% Episode end
print('\nEpisode end')
env = RobotEnv(rng=np.random.default_rng(CHECK_SEED))
state = env.reset()
seen_left = [state[2]]
done, n = False, 0
while not done:
    state, _, done, _ = env.step(WAIT)
    n += 1
    if not done:
        seen_left.append(state[2])
check('Always Wait: episode lasts exactly 12 decisions', n == N_DECISIONS, f'-> {n} decisions')
check('decisions_left counts 12, 11, ..., 1', seen_left == list(range(N_DECISIONS, 0, -1)),
      f'-> {seen_left}')

env = RobotEnv()
env.reset(np.ones(N_DECISIONS, dtype=int))
rewards, done = [], False
while not done:
    _, reward, done, event = env.step(WORK)
    rewards.append(reward)
check('Always Work, request every time: deliver, deliver, fail, stop',
      rewards == [6.0, 6.0, -10.0], f'-> rewards {rewards}, total {sum(rewards):+g}')

try:
    env.step(WAIT)                               # the episode above has ended
    refused = False
except RuntimeError:
    refused = True
check('A step after the episode has ended is refused', refused)
try:
    RobotEnv().reset()                           # no generator and no request sequence
    refused = False
except ValueError:
    refused = True
check('Fresh draws without a random generator are refused', refused)


# %% Request draws
# Wait never ends an episode early, so every one of the 12 requests is drawn.
print('\nRequest draws')
n_episodes = 20000
env = RobotEnv(rng=np.random.default_rng(CHECK_SEED))
fresh = np.zeros((n_episodes, N_DECISIONS), dtype=int)
for i in range(n_episodes):
    state, done, t = env.reset(), False, 0
    while not done:
        fresh[i, t] = state[1]
        state, _, done, _ = env.step(WAIT)
        t += 1
replayed = make_request_sequences(n_episodes, CHECK_SEED + 1)

for name, R in (('fresh draws', fresh), ('replayed sequences', replayed)):
    rate = R.mean()
    se = np.sqrt(P_REQUEST * (1 - P_REQUEST) / R.size)     # standard error of a proportion
    check(f'{name}: request rate close to 0.7', abs(rate - P_REQUEST) < 3 * se,
          f'-> {rate:.4f} over {R.size} draws (0.7 +/- {3 * se:.4f})')
    prev, nxt = R[:, :-1].ravel(), R[:, 1:].ravel()
    after_1, after_0 = nxt[prev == 1].mean(), nxt[prev == 0].mean()
    se_diff = np.sqrt(P_REQUEST * (1 - P_REQUEST) * (1 / (prev == 1).sum() + 1 / (prev == 0).sum()))
    check(f'{name}: request does not depend on the previous one', abs(after_1 - after_0) < 3 * se_diff,
          f'-> P(request | previous 1) = {after_1:.4f}, P(request | previous 0) = {after_0:.4f}')
    by_step = R.mean(axis=0)                                # rate at decision 1, 2, ..., 12
    se_step = np.sqrt(P_REQUEST * (1 - P_REQUEST) / n_episodes)
    check(f'{name}: same rate at every decision', np.all(np.abs(by_step - P_REQUEST) < 3 * se_step),
          f'-> {np.round(by_step, 3)}')

# Random actions: the request at the next decision must not depend on the action just taken.
rng = np.random.default_rng(CHECK_SEED + 2)
env = RobotEnv(rng=rng)
after = {WORK: [], CHARGE: [], WAIT: []}
for _ in range(n_episodes):
    state, done = env.reset(), False
    while not done:
        action = int(rng.integers(3))
        state, _, done, _ = env.step(action)
        if not done:
            after[action].append(state[1])
rates = {ACTION_NAMES[a]: np.mean(v) for a, v in after.items()}
ok = all(abs(np.mean(v) - P_REQUEST) < 3 * np.sqrt(P_REQUEST * (1 - P_REQUEST) / len(v)) for v in after.values())
check('fresh draws: request rate the same after Work, Charge and Wait', ok,
      '-> ' + ', '.join(f'{k} {v:.4f}' for k, v in rates.items()))


# %% Battery values
# Random actions for many episodes; record every battery level seen.
print('\nBattery values')
rng = np.random.default_rng(CHECK_SEED)
env = RobotEnv(rng=rng)
seen = set()
for _ in range(5000):
    state, done = env.reset(), False
    while not done:
        seen.add(state[0])
        state, _, done, _ = env.step(rng.integers(3))
check('Battery stays within 0..4', seen <= {0, 1, 2, 3, 4}, f'-> levels seen {sorted(seen)}')
print('      Start 4, Work -2, Charge +2 capped at 4: the battery can only be 4, 2 or 0.\n'
      '      Levels 1 and 3 are in the state space but never reached.')


# %% Example episode
# Hand-chosen requests and actions so that every row of the table appears once.
print('\nExample episode (for the report)')
requests = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0]
actions = [WORK, WORK, CHARGE, WORK, WAIT, CHARGE, CHARGE, WORK, WAIT, WORK, WORK, WAIT]
env = RobotEnv()
state = env.reset(requests)
total, done, k = 0.0, False, 0
print(f'{"decision":>8s}  {"state (b, r, left)":>18s}  {"action":>6s}  {"reward":>6s}  {"battery after":>13s}  event')
while not done:
    action = actions[k]
    next_state, reward, done, event = env.step(action)
    total += reward
    k += 1
    print(f'{k:8d}  {str(state):>18s}  {ACTION_NAMES[action]:>6s}  {reward:+6.1f}  {env.battery:13d}  '
          f'{event}{"  (episode ends)" if done else ""}')
    state = next_state
check('Example episode total', np.isclose(total, 6 + 6 - 1 - 2 - 0.2 - 1 - 1 + 6 - 0.2 + 6 - 10),
      f'-> {total:+.1f} after {k} decisions')


# %% Result
print(f'\n{len(failures)} check(s) failed' + (f': {failures}' if failures else ''))
