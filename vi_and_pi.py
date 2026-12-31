### MDP Value Iteration and Policy Iteration

import numpy as np
from riverswim import RiverSwim

np.set_printoptions(precision=3)

def bellman_backup(state, action, R, T, gamma, V):
    """
    Perform a single Bellman backup.

    Parameters
    ----------
    state: int
    action: int
    R: np.array (num_states, num_actions)
    T: np.array (num_states, num_actions, num_states)
    gamma: float
    V: np.array (num_states)

    Returns
    -------
    backup_val: float
    """
    bv = R[state, action] + gamma * np.dot(T[state, action], V)
    backup_val = bv.item()
    return backup_val

def policy_evaluation(policy, R, T, gamma, tol=1e-3):
    """
    Compute the value function induced by a given policy for the input MDP
    Parameters
    ----------
    policy: np.array (num_states)
    R: np.array (num_states, num_actions)
    T: np.array (num_states, num_actions, num_states)
    gamma: float
    tol: float

    Returns
    -------
    V: np.array (num_states)
    """
    num_states = R.shape[0]
    V_prev = np.zeros(num_states)
    V = np.zeros(num_states)
    max_iter = 100_000 # Maximum number of epochs
    min_iter = 10      # Minimum number of epochs
    epoch = 0
    pi = policy.astype(int)
    verbose = False
    max_iter_reached_str \
            = f"Reached maximum iteration limit of {max_iter} epochs"
    
    while epoch < min_iter or np.max(np.abs(V - V_prev)) > tol:
        V_prev = V.copy() 
        for s in range(num_states):
            V[s] = bellman_backup(s, pi[s], R, T, gamma, V_prev)
        epoch += 1
        if epoch >= max_iter:
            print(max_iter_reached_str)
            break
    
    if verbose:
        print(f"Policy evaluation ran for {epoch} epochs")
    
    return V

def policy_improvement(policy, R, T, V_policy, gamma):
    """
    Given the value function induced by a given policy, perform policy improvement
    Parameters
    ----------
    policy: np.array (num_states)
    R: np.array (num_states, num_actions)
    T: np.array (num_states, num_actions, num_states)
    V_policy: np.array (num_states)
    gamma: float

    Returns
    -------
    new_policy: np.array (num_states)
    """
    Q = R + gamma * np.tensordot(T, V_policy, axes=([2],[0]))
    new_policy = np.argmax(Q, axis=1)
    return new_policy

def policy_iteration(R, T, gamma, tol=1e-3):
    """Runs policy iteration.

    Calls the policy_evaluation() and policy_improvement() methods
    Parameters
    ----------
    R: np.array (num_states, num_actions)
    T: np.array (num_states, num_actions, num_states)
    gamma: float
    tol: float

    Returns
    -------
    V_policy: np.array (num_states)
    policy: np.array (num_states)
    """
    def policy_changed(pi1, pi2):
        return (pi1 - pi2).any()

    num_states, num_actions = R.shape
    verbose = True
    
    V_policy = np.zeros(num_states) 
    policy = np.zeros(num_states, dtype=int)
    rng = np.random.default_rng(seed=42)
    next_policy = rng.integers(0, num_actions, size=num_states)
    i = 0
    while i == 0 or policy_changed(policy, next_policy):
        policy = next_policy.copy()
        V_policy = policy_evaluation(policy, R, T, gamma)
        next_policy = policy_improvement(policy, R, T, V_policy, gamma)
        i = i + 1
    
    policy = next_policy
    if verbose:
        print(f"Policy iteration ran for {i} iterations")
    
    return V_policy, policy

def value_iteration(R, T, gamma, tol=1e-3):
    """Runs value iteration.
    Parameters
    ----------
    R: np.array (num_states, num_actions)
    T: np.array (num_states, num_actions, num_states)
    gamma: float
    tol: float

    Returns
    -------
    V: np.array (num_states)
    policy: np.array (num_states)
    """
    num_states = R.shape[0] 
    max_iter = 100_000
    verbose = True
    
    policy = np.zeros(num_states, dtype=int)
    V = np.zeros(num_states)
    V_prev = np.zeros(num_states)
    k = 0
    while k == 0 or np.max(np.abs(V - V_prev)) > tol:
        V_prev = V.copy()
        Q = R + gamma * np.tensordot(T, V, axes=([2],[0]))
        V = np.max(Q, axis=1)
        k = k + 1
        if k >= max_iter:
            print(f"Value iteration hit maximum iteration limit of {max_iter}")
            break
    
    if verbose:
        print(f"Value iteration ran for {k} iterations")

    Q_final = R + gamma * np.tensordot(T, V, axes=([2],[0]))
    policy = np.argmax(Q_final, axis=1)
    
    return V, policy


# Edit below to run policy and value iteration on different configurations
# You may change the parameters in the functions below
if __name__ == "__main__":
    SEED = 1234

    RIVER_CURRENT = 'WEAK'
    assert RIVER_CURRENT in ['WEAK', 'MEDIUM', 'STRONG']
    env = RiverSwim(RIVER_CURRENT, SEED)

    R, T = env.get_model()
    discount_factor = 0.9

    print("\n" + "-" * 25 + "\nBeginning Policy Iteration\n" + "-" * 25)

    V_pi, policy_pi = policy_iteration(R, T, gamma=discount_factor, tol=1e-3)
    print(f"Computed optimal value function = {V_pi}")
    print(f"Computed optimal policy = {[['L', 'R'][a] for a in policy_pi]}")

    print("\n" + "-" * 25 + "\nBeginning Value Iteration\n" + "-" * 25)

    V_vi, policy_vi = value_iteration(R, T, gamma=discount_factor, tol=1e-3)
    print(f"Computed optimal value function = {V_vi}")
    print(f"Computed optimal policy = {[['L', 'R'][a] for a in policy_vi]}")
