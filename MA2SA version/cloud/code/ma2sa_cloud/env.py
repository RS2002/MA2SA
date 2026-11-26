"""Epoch-based replay environment for cloud / server resource allocation.

The environment plays back a fixed arrival stream of tasks (jobs) against a
set of machines whose capacity may change over time.  At every epoch:

  * machine events up to the epoch start are applied (capacity added/removed),
  * tasks that finish are released,
  * tasks whose arrival epoch is the current one join the pending queue,
  * the policy proposes at most one NEW task per machine,
  * proposals are validated against (a) the task being pending and (b) the
    task fitting the machine's CURRENT free capacity,
  * accepted tasks occupy capacity until their duration elapses.

Design notes that matter for the paper
--------------------------------------
1. Capacity enters as EDGE FEASIBILITY, not as a global coupling constraint.
   Because a machine receives at most one new task per epoch, two tasks can
   never compete for the same machine's spare capacity inside one epoch, so
   the action is still a bipartite matching with a feasibility mask, which is
   exactly the structure the action-decomposition mechanism needs.
2. Unassigned tasks are NOT dropped.  They stay in the pending queue, so the
   no-assignment action means "keep the machine free for something that may
   arrive later".  This is the source of the non-myopic trade-off.
3. The one-task-per-machine rule is a RATE constraint, not a physical one.
   The duplicate-machine proposal diagnostic below does not measure how
   often this constraint binds: a valid matching never proposes duplicates,
   even when another task could fit on an already used machine.
"""

import heapq

import numpy as np


class CloudClusterEnv:
    # ---------------------------------------------------------------- setup
    def __init__(self, machines, tasks, epoch_s=300.0, t0=None):
        self.epoch_s = float(epoch_s)

        # Preserve input event order at equal timestamps. The trace converter
        # retains raw event order, including REMOVE/ADD transitions at a tie.
        m = machines.sort_values("time", kind="mergesort").reset_index(drop=True)
        self.machine_ids = np.sort(machines["machine_id"].unique())
        self.mid2idx = {int(x): i for i, x in enumerate(self.machine_ids)}
        self.n_machines = len(self.machine_ids)
        self._me_time = m["time"].to_numpy(dtype=float)
        self._me_mid = np.array(
            [self.mid2idx[int(x)] for x in m["machine_id"]], dtype=int
        )
        self._me_cpu = m["capacity_cpu"].to_numpy(dtype=float)
        self._me_mem = m["capacity_memory"].to_numpy(dtype=float)
        self._me_up = m["up"].to_numpy(dtype=int)
        self._n_me = len(self._me_time)

        t = tasks.sort_values("submit_time").reset_index(drop=True)
        self.task_ids = t["task_id"].to_numpy()
        self.submit = t["submit_time"].to_numpy(dtype=float)
        self.cpu_req = t["cpu_req"].to_numpy(dtype=float)
        self.mem_req = t["mem_req"].to_numpy(dtype=float)
        self.prio = t["priority"].to_numpy(dtype=float)
        self.dur = t["duration"].to_numpy(dtype=float)
        self.n_tasks = len(t)

        self.t0 = float(self.submit.min()) if t0 is None else float(t0)
        self.t_end = float((self.submit + self.dur).max())
        self.n_epochs = int(np.ceil((self.t_end - self.t0) / self.epoch_s)) + 1

        avail = np.ceil((self.submit - self.t0) / self.epoch_s).astype(int)
        avail = np.clip(avail, 0, self.n_epochs - 1)
        self.by_epoch = [[] for _ in range(self.n_epochs)]
        for j, e in enumerate(avail):
            self.by_epoch[e].append(j)

        # value of a task: priority-weighted resource-time (the work it delivers)
        self.value = self.prio * self.cpu_req * self.dur

        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        self.cap_cpu = np.zeros(self.n_machines)
        self.cap_mem = np.zeros(self.n_machines)
        self.used_cpu = np.zeros(self.n_machines)
        self.used_mem = np.zeros(self.n_machines)
        self._heap = []
        self._me_ptr = 0
        self.pending = set()
        self.assigned = np.zeros(self.n_tasks, dtype=bool)
        self.wait = np.full(self.n_tasks, np.nan)
        self.epoch = 0
        self.t = self.t0
        # per-epoch bookkeeping
        self.hist = {
            "t": [],
            "queue": [],
            "used_cpu": [],
            "cap_cpu": [],
            "used_mem": [],
            "cap_mem": [],
            "n_assigned": [],
            "n_pending_before": [],
            "n_blocked_by_rate": [],
            "observed_arrivals": [],
        }
        self._free_cpu = np.zeros(self.n_machines)
        self._free_mem = np.zeros(self.n_machines)
        return None

    # ------------------------------------------------------------- dynamics
    def begin_epoch(self):
        """Advance machine events, release finished tasks, admit new arrivals."""
        e, tau = self.epoch, self.t + 0.0
        if e >= self.n_epochs:
            return self
        while self._me_ptr < self._n_me and self._me_time[self._me_ptr] <= tau:
            i = self._me_mid[self._me_ptr]
            if self._me_up[self._me_ptr]:
                self.cap_cpu[i] = self._me_cpu[self._me_ptr]
                self.cap_mem[i] = self._me_mem[self._me_ptr]
            else:
                self.cap_cpu[i] = 0.0
                self.cap_mem[i] = 0.0
            self._me_ptr += 1
        while self._heap and self._heap[0][0] <= tau:
            _, i, c, mm = heapq.heappop(self._heap)
            self.used_cpu[i] -= c
            self.used_mem[i] -= mm
        for j in self.by_epoch[e]:
            self.pending.add(j)
            self.hist["observed_arrivals"].append(dict(
                time=float(self.submit[j]), cpu_req=float(self.cpu_req[j]),
                mem_req=float(self.mem_req[j]), duration=float(self.dur[j]),
                priority=float(self.prio[j])))
        self._free_cpu = np.maximum(self.cap_cpu - self.used_cpu, 0.0)
        self._free_mem = np.maximum(self.cap_mem - self.used_mem, 0.0)
        return self

    @property
    def free_cpu(self):
        return self._free_cpu

    @property
    def free_mem(self):
        return self._free_mem

    def fits(self, j, i):
        # NOTE on machines that leave mid-episode: a machine event with up=0
        # sets its capacity to zero, but tasks already running on it are NOT
        # killed and are NOT migrated.  They keep occupying capacity until
        # they finish, so the reported utilisation can exceed 1.0 for that
        # machine during the remaining lifetime of those tasks.  New
        # placements are blocked immediately because cap_cpu == 0.
        return (
            self._free_cpu[i] + 1e-12 >= self.cpu_req[j]
            and self._free_mem[i] + 1e-12 >= self.mem_req[j]
            and self.cap_cpu[i] > 0
        )

    def wait_age(self, j):
        """Age of a pending task in epochs.  Cheap and used by the rule baselines."""
        return (self.t - self.submit[j]) / self.epoch_s

    def apply(self, assignments):
        """Apply a list of (task_idx, machine_idx) proposals for this epoch."""
        tau = self.t
        taken_m = set()
        n_done = 0
        n_blocked = 0
        for j, i in assignments:
            if j not in self.pending or self.assigned[j]:
                continue
            if i in taken_m:
                n_blocked += 1
                continue
            if not self.fits(j, i):
                continue
            self.pending.discard(j)
            self.assigned[j] = True
            self.wait[j] = tau - self.submit[j]
            c, mm = self.cpu_req[j], self.mem_req[j]
            self.used_cpu[i] += c
            self.used_mem[i] += mm
            self._free_cpu[i] -= c
            self._free_mem[i] -= mm
            heapq.heappush(self._heap, (tau + self.dur[j], i, c, mm))
            taken_m.add(i)
            n_done += 1
        self.hist["t"].append(tau)
        self.hist["queue"].append(len(self.pending))
        self.hist["used_cpu"].append(float(self.used_cpu.sum()))
        self.hist["cap_cpu"].append(float(self.cap_cpu.sum()))
        self.hist["used_mem"].append(float(self.used_mem.sum()))
        self.hist["cap_mem"].append(float(self.cap_mem.sum()))
        self.hist["n_assigned"].append(n_done)
        self.hist["n_blocked_by_rate"].append(n_blocked)
        self.epoch += 1
        self.t = self.t0 + self.epoch * self.epoch_s
        return self.done

    @property
    def done(self):
        return self.epoch >= self.n_epochs

    def finalize(self):
        """Close the episode: give the remaining tasks their final age so the
        waiting metrics include tasks that were never served."""
        left = np.array(sorted(self.pending), dtype=int)
        if len(left):
            self.wait[left] = self.t - self.submit[left]
        return self

    # -------------------------------------------------------------- metrics
    def metrics(self, waiting_penalty=0.0):
        """Report waits and admission diagnostics; call after ``finalize``.

        Historical ``*_slowdown`` keys mean waiting time / service duration,
        not the usual turnaround time / service duration. The explicit
        all-task key includes pending tasks' ages at the terminal horizon;
        it is NaN until every task has a finite wait (normally finalize).
        ``rate_constraint_binding`` is a compatibility alias for duplicate
        machine proposals / (accepted + duplicate-machine proposals), not
        a measurement of whether the admission-rate constraint is binding.
        """
        w = self.wait[self.assigned]
        # tasks that were never assigned carry their age at the end of the
        # horizon; reporting them separately prevents a policy that abandons
        # more work from looking faster on the assigned-only average.
        w_all = self.wait[np.isfinite(self.wait)]
        d = np.where(self.dur[self.assigned] > 0, self.dur[self.assigned], np.nan)
        slowdown = w / d
        d_all = np.where(self.dur > 0, self.dur, np.nan)
        wait_over_duration_all = self.wait / d_all
        h = self.hist
        cap_cpu = np.array(h["cap_cpu"])
        used_cpu = np.array(h["used_cpu"])
        cap_mem = np.array(h["cap_mem"])
        used_mem = np.array(h["used_mem"])
        cpu_util = used_cpu.sum() / max(cap_cpu.sum(), 1e-12)
        mem_util = used_mem.sum() / max(cap_mem.sum(), 1e-12)
        queue = np.array(h["queue"], dtype=float)

        # waiting cost: age (in epochs) of every unassigned task, accumulated
        n_lost = int((~self.assigned).sum())
        total_wait_cost = float(np.nansum(self.wait[self.assigned]) / self.epoch_s)
        reward = float(np.nansum(self.value[self.assigned])) - waiting_penalty * total_wait_cost

        duplicate_frac = float(np.sum(h["n_blocked_by_rate"])) / max(
            np.sum(h["n_assigned"]) + np.sum(h["n_blocked_by_rate"]), 1
        )

        return {
            "n_tasks": self.n_tasks,
            "n_assigned": int(self.assigned.sum()),
            "incomplete_frac": n_lost / max(self.n_tasks, 1),
            "mean_wait_s": float(np.nanmean(w)) if len(w) else float("nan"),
            "median_wait_s": float(np.nanmedian(w)) if len(w) else float("nan"),
            "p95_wait_s": float(np.nanpercentile(w, 95)) if len(w) else float("nan"),
            "mean_slowdown": float(np.nanmean(slowdown)) if len(w) else float("nan"),
            "p95_slowdown": float(np.nanpercentile(slowdown, 95)) if len(w) else float("nan"),
            "mean_wait_over_duration_incl_pending": (
                float(np.mean(wait_over_duration_all)) if self.n_tasks else float("nan")
            ),
            "cpu_util": float(cpu_util),
            "mem_util": float(mem_util),
            "mean_wait_incl_pending_s": float(np.mean(w_all)) if len(w_all) else float("nan"),
            "p95_wait_incl_pending_s": float(np.percentile(w_all, 95)) if len(w_all) else float("nan"),
            "mean_queue": float(queue.mean()) if len(queue) else float("nan"),
            "max_queue": float(queue.max()) if len(queue) else float("nan"),
            "duplicate_machine_proposal_frac": duplicate_frac,
            "rate_constraint_binding": duplicate_frac,
            "reward": reward,
            "total_value": float(np.nansum(self.value[self.assigned])),
        }


def run_episode(env, policy):
    """Drive one episode with a policy of the form policy(env) -> [(task, machine)]."""
    env.reset()
    while not env.done:
        env.begin_epoch()
        if env.done:
            break
        env.apply(policy(env))
    env.finalize()
    return env
