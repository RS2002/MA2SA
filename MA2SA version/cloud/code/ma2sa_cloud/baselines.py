"""Myopic rule-based baselines for the cloud / server allocation task.

Every policy has the signature policy(env) -> [(task_idx, machine_idx)] and is
allowed to propose at most one task per machine.  The environment enforces
capacity and uniqueness, so a policy only expresses a preference order.

All policies are strictly myopic: they score edges from the CURRENT state and
commit greedily, with no lookahead over future arrivals and no notion of the
queue's future value.  This is the comparison the paper needs for the
generality check.
"""

import numpy as np


def _empty(env):
    return []


MAX_EDGES = 400_000


def _greedy_from_scores(env, score, tasks=None, machines=None, one_per_machine=True):
    """Commit edges in descending score order, respecting feasibility.

    Vectorised over (task, machine) pairs with NumPy: the feasibility mask is
    built from the capacity arrays, scores are evaluated on the valid pairs
    only, and the greedy pass walks the sorted candidates.  A pure-Python
    double loop over a backlog of thousands is too slow for the larger loads.
    """
    if tasks is None:
        tasks = list(env.pending)
    if machines is None:
        machines = np.flatnonzero(env.cap_cpu > 0)
    if len(tasks) == 0 or len(machines) == 0:
        return []

    machines = np.asarray(machines, dtype=int)
    n_m = len(machines)
    cap = max(MAX_EDGES // max(n_m, 1), 256)
    if len(tasks) > cap:
        # keep the highest-priority, oldest tasks; this is a compute cap
        tasks = sorted(tasks, key=lambda j: (-env.prio[j], env.wait_age(j)))[:cap]
    tasks = np.asarray(tasks, dtype=int)

    fcpu = env.free_cpu[machines]
    fmem = env.free_mem[machines]
    ccpu = env.cpu_req[tasks][:, None]
    cmem = env.mem_req[tasks][:, None]
    ok = (fcpu[None, :] + 1e-12 >= ccpu) & (fmem[None, :] + 1e-12 >= cmem)
    ti, mi = np.nonzero(ok)
    if len(ti) == 0:
        return []

    sc = score(tasks[ti], machines[mi])
    order = np.argsort(-sc, kind="stable")
    ti, mi, sc = ti[order], mi[order], sc[order]

    used_m = np.zeros(n_m, dtype=bool)
    used_t = set()
    out = []
    for a, b in zip(ti, mi):
        if used_m[b] or tasks[a] in used_t:
            continue
        used_m[b] = True
        used_t.add(int(tasks[a]))
        out.append((int(tasks[a]), int(machines[b])))
    return out


# ------------------------------------------------------------------ rules
# Every score function is vectorised: it receives arrays (task_idx, machine_idx)
# of candidate edges and returns an array of scores of the same length.

def _leftover(env, j, i):
    return ((env.free_cpu[i] - env.cpu_req[j])
            + (env.free_mem[i] - env.mem_req[j]))


def first_fit(env):
    """Lowest-index feasible machine; tasks ordered by priority then age."""
    return _greedy_from_scores(env, score=lambda j, i: -i.astype(float))


def best_fit(env):
    """Least remaining space after placement (reduces fragmentation)."""
    return _greedy_from_scores(env, score=lambda j, i: -_leftover(env, j, i))


def worst_fit(env):
    """Most remaining space."""
    return _greedy_from_scores(
        env, score=lambda j, i: env.free_cpu[i] + env.free_mem[i])


def least_loaded(env):
    """Most free CPU fraction, ties by free memory fraction."""
    return _greedy_from_scores(
        env,
        score=lambda j, i: (env.free_cpu[i] / np.maximum(env.cap_cpu[i], 1e-12)
                            + 1e-3 * (env.free_mem[i]
                                      / np.maximum(env.cap_mem[i], 1e-12))),
    )


def priority_greedy(env):
    """Highest priority first, then best fit."""
    return _greedy_from_scores(
        env, score=lambda j, i: env.prio[j] * 1e3 - _leftover(env, j, i))


def value_density(env):
    """Value per unit of occupied capacity, then best fit."""
    return _greedy_from_scores(
        env,
        score=lambda j, i: (env.value[j]
                            / np.maximum(env.cpu_req[j] + env.mem_req[j], 1e-12)
                            - 1e-6 * _leftover(env, j, i)),
    )


def wait_fifo(env):
    """Oldest pending task first, into the machine that minimises leftover."""
    return _greedy_from_scores(
        env, score=lambda j, i: env.wait_age(j) * 1e3 - _leftover(env, j, i))


# ------------------------------------------------------- reference (not a rule)
def optimal_matching(env, max_edges=200000):
    """Maximum-weight feasible matching (Hungarian on a dense matrix, if scipy
    is available; otherwise a randomised greedy).  Used only as a reference
    line, not as a competing method."""
    tasks = list(env.pending)
    machines = np.flatnonzero(env.cap_cpu > 0)
    if not tasks or len(machines) == 0:
        return []
    if len(tasks) * len(machines) > max_edges:
        tasks = sorted(tasks, key=lambda j: -env.wait_age(j))[: max_edges // max(len(machines), 1)]
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:
        return _greedy_from_scores(
            env,
            score=lambda j, i: env.value[j] / max(env.cpu_req[j] + env.mem_req[j], 1e-12),
            tasks=tasks,
            machines=machines,
        )
    w = np.full((len(tasks), len(machines)), -1e9)
    for a, j in enumerate(tasks):
        for b, i in enumerate(machines):
            if env.fits(j, i):
                w[a, b] = -1.0 * env.value[j]  # minimise
    r, c = linear_sum_assignment(w)
    out = []
    for a, b in zip(r, c):
        if w[a, b] > -1e8:
            out.append((tasks[a], machines[b]))
    return out


# --------------------------------------------------------------- score table
# The same scores the rules above use, exposed separately so a caller that
# works on a RESTRICTED candidate list (the learned method caps candidates at
# 160 per epoch) can obtain a rule's choice over exactly those candidates.
# Using the full-backlog rule there would label 19% of machines with tasks the
# network never scores, which is unrepresentable as a supervised target.

def _s_first_fit(env, j, i):
    return -i.astype(float)


def _s_best_fit(env, j, i):
    return -_leftover(env, j, i)


def _s_worst_fit(env, j, i):
    return env.free_cpu[i] + env.free_mem[i]


def _s_least_loaded(env, j, i):
    return (env.free_cpu[i] / np.maximum(env.cap_cpu[i], 1e-12)
            + 1e-3 * (env.free_mem[i] / np.maximum(env.cap_mem[i], 1e-12)))


def _s_priority_greedy(env, j, i):
    return env.prio[j] * 1e3 - _leftover(env, j, i)


def _s_value_density(env, j, i):
    return (env.value[j] / np.maximum(env.cpu_req[j] + env.mem_req[j], 1e-12)
            - 1e-6 * _leftover(env, j, i))


def _s_wait_fifo(env, j, i):
    return env.wait_age(j) * 1e3 - _leftover(env, j, i)


RULE_SCORES = {
    "first_fit": _s_first_fit,
    "best_fit": _s_best_fit,
    "worst_fit": _s_worst_fit,
    "least_loaded": _s_least_loaded,
    "priority_greedy": _s_priority_greedy,
    "value_density": _s_value_density,
    "wait_fifo": _s_wait_fifo,
}


def restricted_rule(env, name, tasks):
    """The rule's choice over exactly the given candidate tasks."""
    # A scalar weighted sum cannot represent these strict lexicographic rules.
    if name == "spt":
        return _spt_assignments(env, tasks=tasks)
    if name == "spt_best_fit":
        return _spt_assignments(env, tasks=tasks, best_fit=True)
    # _greedy_from_scores calls score(task_idx, machine_idx); the table above
    # is written with env first so one signature serves every rule
    s = RULE_SCORES[name]
    return _greedy_from_scores(env, lambda j, i: s(env, j, i), tasks=list(tasks))


ALL_POLICIES = {
    "first_fit": first_fit,
    "best_fit": best_fit,
    "worst_fit": worst_fit,
    "least_loaded": least_loaded,
    "priority_greedy": priority_greedy,
    "value_density": value_density,
    "wait_fifo": wait_fifo,
    "optimal_matching": optimal_matching,
}


# ------------------------------------------------ strong myopic references
# The legacy names/scores below are retained for reproducibility. Their
# weighted sums do not implement strict lexicographic task ordering. This
# environment does not preempt running tasks, so ``srpt`` is not the
# preemptive shortest-remaining-processing-time policy.

def srpt(env):
    """Legacy duration/age score; not preemptive SRPT or exact SPT.

    The historical score also penalises older age; its formula is preserved.
    Use ``spt`` for strict duration/arrival/index ordering.
    """
    return _greedy_from_scores(
        env, score=lambda j, i: -env.dur[j] * 1e3 - env.wait_age(j))


def sjf_size(env):
    """Legacy resource-time/age weighted score, preserved unchanged."""
    return _greedy_from_scores(
        env, score=lambda j, i: -(env.cpu_req[j] * env.dur[j]) * 1e3 - env.wait_age(j))


ALL_POLICIES["srpt"] = srpt
ALL_POLICIES["sjf_size"] = sjf_size

RULE_SCORES["srpt"] = lambda env, j, i: -env.dur[j] * 1e3 - env.wait_age(j)
RULE_SCORES["sjf_size"] = lambda env, j, i: -(env.cpu_req[j] * env.dur[j]) * 1e3 - env.wait_age(j)


def _spt_assignments(env, tasks=None, best_fit=False):
    """Nonpreemptive list scheduling with exact task and placement tie breaks.

    Visit pending tasks by (duration, submit time, task index). Skip a task if
    no unused feasible machine exists. Each machine receives at most one new
    task per epoch, as required by the environment; proposals do not mutate it.
    No hidden backlog truncation or weighted-sum approximation is applied.
    """
    source = env.pending if tasks is None else tasks
    ordered = sorted({int(j) for j in source if j in env.pending},
                     key=lambda j: (env.dur[j], env.submit[j], j))
    available = np.flatnonzero(env.cap_cpu > 0)
    out = []
    for j in ordered:
        feasible = np.array([i for i in available if env.fits(j, i)], dtype=int)
        if not len(feasible):
            continue
        if best_fit:
            cpu_slack = env.free_cpu[feasible] - env.cpu_req[j]
            mem_slack = env.free_mem[feasible] - env.mem_req[j]
            rank = np.lexsort((feasible, mem_slack, cpu_slack))
            i = int(feasible[rank[0]])
        else:
            i = int(feasible[0])
        out.append((j, i))
        available = available[available != i]
        if not len(available):
            break
    return out


def spt(env):
    """Nonpreemptive shortest-processing-time first, then oldest arrival.

    Equal duration/arrival tasks use task index; placement uses the lowest
    feasible machine index. This is a dispatch rule, not an optimality claim
    for the multi-resource, dynamic-machine scheduling environment.
    """
    return _spt_assignments(env)


def spt_best_fit(env):
    """Strict nonpreemptive SPT with lexicographic best-fit placement.

    Tasks use (duration, submit time, task index). Feasible machines use
    (remaining CPU slack, remaining memory slack, machine index).
    """
    return _spt_assignments(env, best_fit=True)


ALL_POLICIES["spt"] = spt
ALL_POLICIES["spt_best_fit"] = spt_best_fit
