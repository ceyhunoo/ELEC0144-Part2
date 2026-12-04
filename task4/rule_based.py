# CODE MAP of rule_based.py
# Settings     imports the environment and the evaluation sequences' size and seed (robot_env.py)
# Controller   rule_based(state): the brief's three rules (Task 4c)
# Evaluate     runs the controller on the evaluation request sequences and prints the Task 4c measures
# AI use       Claude Opus 5.5 (claude.ai), default settings

# %% Settings
# Run from the task4 folder:  python rule_based.py
from robot_env import WORK, CHARGE, WAIT, N_EVAL, EVAL_SEED, make_request_sequences, evaluate, print_summary


# %% Controller
def rule_based(state):
    """The brief's rules, in the brief's order. They never overlap and cover every state.
    In: state = (battery, request, decisions_left). Out: action.
    decisions_left is not used: the rules ignore how many decisions remain."""
    battery, request, decisions_left = state
    if request == 1 and battery >= 2:
        return WORK
    if battery < 2:
        return CHARGE
    return WAIT                  # no request and battery >= 2


# %% Evaluate
# Same sequences as the Q-learning agent's evaluation, so the two can be compared directly.
if __name__ == '__main__':
    sequences = make_request_sequences(N_EVAL, EVAL_SEED)
    results = evaluate(rule_based, sequences)
    print_summary('Rule-based controller, charge reward -1', results)
