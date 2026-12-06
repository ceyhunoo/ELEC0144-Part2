# CODE MAP of q_agent.py
# Settings           Q-table shape, Q[battery, request, decisions_left - 1, action]; the training settings with
#                    their reasons (checked with settings_study.py) and the seeds
# Q-table            new_q_table(): every entry starts at 0; q_index(state): the row of a state
# Exploration        epsilon_at(i): Lecture 8's decay, eps_min + (eps_max - eps_min) exp(-decay * i)
# Action selection   choose_action(): Lecture 8's epsilon-greedy rule (greedy action with ties broken at random;
#                    with probability epsilon one of the other actions instead)
# Q-learning update  q_update(): Q <- Q + alpha (target - Q); target = r + gamma max Q(next state),
#                    or the reward alone on the step that ends the episode
# Greedy controller  greedy_controller(): the learned policy with epsilon = 0, used for evaluation
# Training           train(): episodes with fresh requests; one action and one update per decision; can record
#                    the greedy action in chosen states after every episode (used in 4d)
# AI use             Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Imported by the other task4 scripts (train_agent, settings_study, exact_check, compare, figures);
# nothing runs when this file is imported.
import numpy as np

from robot_env import RobotEnv, BATTERY_MAX, N_DECISIONS, EVAL_SEED, evaluate

N_ACTIONS = 3                                         # Work 0, Charge 1, Wait 2
Q_SHAPE = (BATTERY_MAX + 1, 2, N_DECISIONS, N_ACTIONS)  # 5 x 2 x 12 states, 3 actions

SETTINGS = {
    'n_episodes': 50000,  # at charge -1 the policy settles within about 7,000 episodes; the rest lets epsilon
                          # fall to 1.3% and updates every reachable entry at least 190 times, so the Q-values, not
                          # only the policy, come close to their true values (exact_check.py); 20,000 did worse
                          # (settings_study.py)
    'alpha': 0.1,         # step size: each update moves Q a tenth of the way to its target, so one
                          # unrepresentative random request does not overwrite the estimate (Lecture 8)
    'gamma': 1.0,         # no discount: an episode has at most 12 decisions and the robot is judged on its
                          # total reward, so a delivery at decision 12 is worth as much as one at decision 1
    'eps_max': 1.0,       # nothing is known at first: all entries are 0, so ties make the first choices uniform;
                          # near epsilon = 1 the rule then almost always takes a non-greedy action, which is
                          # fine for Q-learning: its target uses max Q(next state), not the action taken next
    'eps_min': 0.01,      # keep a little exploration to the end
    'decay': 1e-5,        # eps(i) = 0.01 + 0.99 exp(-1e-5 i): about 0.07 halfway, about 0.013 at the end
}
TRAIN_SEED = 1            # fresh requests and the agent's random choices (never EVAL_SEED = 2026)
VAL_SEED = 1000           # validation sequences: learning curve and settings_study.py
N_VAL_CURVE = 2000        # validation sequences scored every 1,000 episodes for the learning curve
assert len({TRAIN_SEED, VAL_SEED, EVAL_SEED}) == 3, 'training, validation and evaluation seeds must differ'


# %% Q-table
def new_q_table():
    """5 x 2 x 12 x 3 array of zeros: one Q-value per state and action (as in the lecture's
    worked example, every entry starts at 0)."""
    return np.zeros(Q_SHAPE)


def q_index(state):
    """Q-table row of a state (battery, request, decisions_left). decisions_left runs 12..1,
    so it is stored at index decisions_left - 1 (0..11)."""
    battery, request, decisions_left = state
    return battery, request, decisions_left - 1


# %% Exploration
def epsilon_at(i, eps_max, eps_min, decay):
    """Exploration probability at learning step i (Lecture 8, section 1.6):
    eps(i) = eps_min + (eps_max - eps_min) * exp(-decay * i)."""
    return eps_min + (eps_max - eps_min) * np.exp(-decay * i)


# %% Action selection
def choose_action(Q, state, epsilon, rng):
    """Lecture 8's epsilon-greedy rule.
    1. The greedy action is the largest Q-value of the state; if several tie, one is picked at random.
    2. Draw u from [0, 1). If u < epsilon, explore: pick one of the other two actions at random.
       Otherwise exploit: take the greedy action.
    Out: action, and True if the agent explored."""
    q = Q[q_index(state)]
    greedy = int(rng.choice(np.flatnonzero(q == q.max())))
    if rng.random() < epsilon:
        others = [a for a in range(N_ACTIONS) if a != greedy]
        return int(rng.choice(others)), True
    return greedy, False


# %% Q-learning update
def q_update(Q, state, action, reward, next_state, done, alpha, gamma):
    """One Q-learning update of the entry for (state, action); no other entry changes.
    target = reward + gamma * max_a' Q(next_state, a')   while the episode continues,
    target = reward                                       on the step that ends it (no next decision).
    Q(state, action) <- Q(state, action) + alpha * (target - Q(state, action)).
    Out: the numbers of the update, so they can be printed for the report."""
    i = q_index(state) + (action,)
    old = float(Q[i])
    best_next = 0.0 if done else float(Q[q_index(next_state)].max())
    target = reward if done else reward + gamma * best_next
    Q[i] = old + alpha * (target - old)
    return {'state': state, 'action': action, 'reward': reward, 'next_state': next_state, 'done': done,
            'old_q': old, 'best_next_q': best_next, 'target': target, 'error': target - old,
            'new_q': float(Q[i])}


# %% Greedy controller
def greedy_controller(Q):
    """The learned policy: in each state take the action with the largest Q-value (epsilon = 0).
    Ties go to the lowest action number, so the controller is deterministic. A state never met in
    training (battery 1 or 3) still has all entries 0, so it gets action 0, Work."""
    return lambda state: int(np.argmax(Q[q_index(state)]))


# %% Training
def train(n_episodes, alpha, gamma, eps_max, eps_min, decay, seed, charge_reward=-1.0,
          val_sequences=None, val_every=1000, record_episode=None, watch_states=()):
    """Tabular Q-learning in the delivery-robot environment.
    Requests are drawn fresh in every episode from a generator seeded with [seed, 0]; the agent's
    random choices use a second generator seeded with [seed, 1]. The seed must not be EVAL_SEED.
    val_sequences: request sequences on which the greedy policy is scored every val_every episodes
                   (the learning curve); they are never used for updates.
    record_episode: number of one episode whose updates are all kept, for the worked examples.
    watch_states: states whose greedy action is written into the history after every episode (4d uses
                  this to see how often the policy changes there); it draws no random numbers, so the
                  Q-table is the same with or without it.
    Out: Q-table, visit counts (updates of each entry), per-episode history, validation curve,
         recorded updates. The history counts the episodes that ended in a failure: exploring has a cost."""
    assert seed != EVAL_SEED, 'the evaluation sequences must not be used for training'
    env = RobotEnv(rng=np.random.default_rng([seed, 0]), charge_reward=charge_reward)
    rng = np.random.default_rng([seed, 1])
    Q = new_q_table()
    visits = np.zeros(Q_SHAPE, dtype=int)             # how often each entry has been updated
    step = 0                                          # learning-step index i of the epsilon schedule
    history, curve, recorded = [], [], []
    for episode in range(1, n_episodes + 1):
        state, done, total, explored = env.reset(), False, 0.0, 0
        while not done:
            epsilon = epsilon_at(step, eps_max, eps_min, decay)
            action, did_explore = choose_action(Q, state, epsilon, rng)
            next_state, reward, done, event = env.step(action)
            update = q_update(Q, state, action, reward, next_state, done, alpha, gamma)
            visits[q_index(state) + (action,)] += 1
            if episode == record_episode:
                recorded.append(dict(update, epsilon=epsilon, step=step, explored=did_explore))
            total += reward
            explored += did_explore
            step += 1
            state = next_state
        history.append({'episode': episode, 'total_reward': total, 'epsilon': epsilon, 'explored': explored,
                        'failed': int(event == 'fail')})
        for s in watch_states:
            history[-1][f'greedy {s}'] = int(np.argmax(Q[q_index(s)]))
        if val_sequences is not None and (episode % val_every == 0 or episode == 1):
            scores = evaluate(greedy_controller(Q), val_sequences, charge_reward)
            curve.append({'episode': episode, 'val_avg_reward': float(scores['reward'].mean()),
                          'val_failures': float(scores['fail'].mean())})
    return Q, visits, history, curve, recorded
