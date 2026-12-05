# CODE MAP of robot_env.py
# Settings              episode length, battery size, request chance, rewards, action numbers, evaluation sequences
# Environment           RobotEnv: reset() starts an episode, step(action) carries out one decision (Task 4a)
# Request sequences     make_request_sequences(): fixed request sequences, so two controllers can face the same requests
# Running a controller  run_episode() plays one episode with any controller; evaluate() plays many; print_summary()
#                       prints the Task 4c measures
# AI use                Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# This file only defines things; it is imported by check_env.py, rule_based.py and the Q-learning code.
import numpy as np

N_DECISIONS = 12        # decisions per episode
BATTERY_MAX = 4         # battery units; every episode starts full
P_REQUEST = 0.7         # chance of a new delivery request before each decision

WORK, CHARGE, WAIT = 0, 1, 2                 # action numbers (also the Q-table's last index)
ACTION_NAMES = ('Work', 'Charge', 'Wait')

WORK_COST = 2           # battery units used by one delivery
CHARGE_GAIN = 2         # battery units added by one charge (capped at BATTERY_MAX)

REWARD_DELIVERY = 6.0   # Work, request, battery >= 2
REWARD_FAIL = -10.0     # Work, request, battery < 2: the robot fails and the episode ends
REWARD_IDLE_WORK = -2.0 # Work, no request
REWARD_CHARGE = -1.0    # Charge (the 4d exploration changes this to -4)
REWARD_WAIT = -0.2      # Wait, request or not

# Evaluation request sequences (Task 4c). They come from their own seed, so they are
# never the random draws the agent was trained on. Q-learning training must use another seed:
# a generator seeded with 2026 and drawn one request at a time gives exactly these sequences.
N_EVAL = 10000
EVAL_SEED = 2026


# %% Environment
class RobotEnv:
    """Delivery robot with a 4-unit battery and 12 decisions per episode.

    State = (battery, request, decisions_left):
        battery         0..4 battery units
        request         1 if a delivery is requested for this decision, else 0
        decisions_left  12..1, decisions still to make, this one included
    """

    def __init__(self, rng=None, charge_reward=REWARD_CHARGE):
        # rng: NumPy random generator for fresh request draws (training).
        #      Not needed when every episode replays a fixed request sequence (evaluation).
        # charge_reward: reward for Charge; -1 in the brief, -4 in the 4d exploration.
        self.rng = rng
        self.charge_reward = charge_reward

    def reset(self, requests=None):
        """Start an episode: full battery, 12 decisions left, first request drawn.
        requests: None  -> draw every request fresh from self.rng (70% chance each)
                  array -> 12 values of 0/1, request for decision 1, 2, ..., 12 (replayed)
        Out: the first state."""
        if requests is None and self.rng is None:
            raise ValueError('fresh request draws need RobotEnv(rng=np.random.default_rng(seed)); '
                             'otherwise pass a 12-value request sequence to reset()')
        self.requests = None if requests is None else np.asarray(requests, dtype=int)
        self.battery = BATTERY_MAX
        self.decisions_left = N_DECISIONS
        self.t = 0                                  # index of the current decision, 0..11
        self.done = False
        self.request = self._draw_request()
        return self.state()

    def _draw_request(self):
        """Request for decision self.t: a fresh draw, or the stored value when replaying.
        Each draw is independent of earlier draws and of the robot's actions."""
        if self.requests is None:
            return int(self.rng.random() < P_REQUEST)
        return int(self.requests[self.t])

    def state(self):
        return (self.battery, self.request, self.decisions_left)

    def step(self, action):
        """Carry out one decision.
        In:  action, WORK / CHARGE / WAIT.
        Out: next_state (None when the episode has ended), reward, done, event.
             event names what happened: 'delivery', 'fail', 'idle work', 'charge' or 'wait'."""
        if self.done:
            raise RuntimeError('the episode has ended; call reset() first')
        b, r = self.battery, self.request
        failed = False

        if action == WORK:
            if r == 1 and b >= WORK_COST:           # delivery made
                reward, event = REWARD_DELIVERY, 'delivery'
                self.battery = b - WORK_COST
            elif r == 1:                            # request but battery < 2
                reward, event = REWARD_FAIL, 'fail'
                failed = True
            else:                                   # no request: battery unchanged
                reward, event = REWARD_IDLE_WORK, 'idle work'
        elif action == CHARGE:                      # any request is left to expire
            reward, event = self.charge_reward, 'charge'
            self.battery = min(b + CHARGE_GAIN, BATTERY_MAX)
        elif action == WAIT:                        # any request is left to expire
            reward, event = REWARD_WAIT, 'wait'
        else:
            raise ValueError(f'unknown action {action}')

        self.decisions_left -= 1                    # every action uses one decision
        self.t += 1
        done = failed or self.decisions_left == 0
        self.done = done
        if done:
            return None, reward, True, event
        # The current request has expired whether or not it was served; the next
        # decision gets its own draw.
        self.request = self._draw_request()
        return self.state(), reward, False, event


# %% Request sequences
def make_request_sequences(n_episodes, seed):
    """n_episodes x 12 array of 0/1 requests, one row per episode.
    Drawing all 12 requests at the start is the same as drawing one before each decision,
    because the draws do not depend on what the robot does. A row that ends early (failure)
    simply leaves its last values unused. Replaying the same rows gives every controller
    exactly the same requests."""
    rng = np.random.default_rng(seed)
    return (rng.random((n_episodes, N_DECISIONS)) < P_REQUEST).astype(int)


# %% Running a controller
EVENTS = ('delivery', 'fail', 'idle work', 'charge', 'wait')


def run_episode(env, controller, requests=None):
    """Play one episode.
    In:  env, a RobotEnv; controller, a function state -> action;
         requests, None for fresh draws or a 12-value 0/1 sequence to replay.
    Out: dict with the episode's total reward, number of requests seen, number of
         decisions made, and how many times each event happened."""
    state = env.reset(requests)
    totals = {'reward': 0.0, 'requests': 0, 'decisions': 0}
    totals.update({e: 0 for e in EVENTS})
    done = False
    while not done:
        totals['requests'] += state[1]
        action = controller(state)
        state, reward, done, event = env.step(action)
        totals['reward'] += reward
        totals['decisions'] += 1
        totals[event] += 1
    return totals


def evaluate(controller, sequences, charge_reward=REWARD_CHARGE):
    """Play one episode per row of sequences. No random draws happen inside, so any two
    controllers evaluated on the same sequences face the same requests.
    Out: dict of arrays, one value per episode (keys as in run_episode)."""
    env = RobotEnv(charge_reward=charge_reward)
    episodes = [run_episode(env, controller, seq) for seq in sequences]
    return {key: np.array([ep[key] for ep in episodes]) for key in episodes[0]}


def print_summary(name, results):
    """Task 4c measures, averaged over episodes. The reward's standard error
    (std / sqrt(n)) shows how much the average would move with other sequences."""
    n = len(results['reward'])
    se = results['reward'].std(ddof=1) / np.sqrt(n)
    print(f'{name}: {n} episodes')
    print(f'  average total reward      {results["reward"].mean():7.3f}  (standard error {se:.3f})')
    print(f'  deliveries per episode    {results["delivery"].mean():7.3f}')
    print(f'  charges per episode       {results["charge"].mean():7.3f}')
    print(f'  episodes ending in fail   {100 * results["fail"].mean():7.2f} %')
    print(f'  waits per episode         {results["wait"].mean():7.3f}')
    print(f'  idle works per episode    {results["idle work"].mean():7.3f}')
    print(f'  requests seen / missed    {results["requests"].mean():7.3f} / '
          f'{(results["requests"] - results["delivery"]).mean():.3f}')
