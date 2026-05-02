"""Search algorithms for the pocket cube.

Three solvers, all returning ``SearchResult``:

- ``bfs_from_start``: uninformed forward BFS, the "no heuristic" baseline.
- ``optimal_solve``: greedy on V*, using the BFS-from-goal table as oracle.
  Produces optimal solutions in optimal time.
- ``bwas``: Batch Weighted A* with a neural-network heuristic.

The goal state is the solved cube. Its canonical state id is 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush

import numpy as np
import torch
import torch.nn as nn

import cube


GOAL_ID = 0


@dataclass
class SearchResult:
    actions: list[int]                   # the action sequence solving the cube
    nodes_expanded: int                  # number of states whose children were generated
    nodes_generated: int                 # total children generated
    length: int = field(init=False)

    def __post_init__(self):
        self.length = len(self.actions)


def _reconstruct(parents: dict[int, tuple[int, int]], goal_id: int) -> list[int]:
    actions: list[int] = []
    sid = goal_id
    while sid in parents:
        psid, a = parents[sid]
        actions.append(a)
        sid = psid
    actions.reverse()
    return actions


def bfs_from_start(start: np.ndarray, max_expansions: int | None = None) -> SearchResult | None:
    """Uninformed BFS forward from ``start`` until the solved state is reached."""
    start_id = int(cube.state_id(start))
    if start_id == GOAL_ID:
        return SearchResult(actions=[], nodes_expanded=0, nodes_generated=0)

    g_scores = {start_id: 0}
    parents: dict[int, tuple[int, int]] = {}
    frontier = [(start.copy(), start_id)]
    nodes_expanded = 0
    nodes_generated = 0

    while frontier:
        next_frontier: list[tuple[np.ndarray, int]] = []
        for state, sid in frontier:
            nodes_expanded += 1
            if max_expansions is not None and nodes_expanded > max_expansions:
                return None
            for a in range(cube.NUM_ACTIONS):
                child = state[cube.MOVE_TABLE[a]]
                cid = int(cube.state_id(child))
                nodes_generated += 1
                if cid in g_scores:
                    continue
                g_scores[cid] = g_scores[sid] + 1
                parents[cid] = (sid, a)
                if cid == GOAL_ID:
                    return SearchResult(
                        actions=_reconstruct(parents, cid),
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated,
                    )
                next_frontier.append((child, cid))
        frontier = next_frontier
    return None


def optimal_solve(start: np.ndarray, distances: np.ndarray) -> SearchResult:
    """Optimal policy via V*: at each step, pick the child with smallest V*.
    Always finds an optimal solution; nodes_expanded equals solution length."""
    actions: list[int] = []
    state = start.copy()
    nodes_generated = 0
    while not cube.is_solved(state):
        best_a = -1
        best_v = 256
        best_child: np.ndarray | None = None
        for a in range(cube.NUM_ACTIONS):
            child = state[cube.MOVE_TABLE[a]]
            v = int(distances[int(cube.state_id(child))])
            nodes_generated += 1
            if v < best_v:
                best_v = v
                best_a = a
                best_child = child
        assert best_child is not None
        actions.append(best_a)
        state = best_child
    return SearchResult(
        actions=actions,
        nodes_expanded=len(actions),
        nodes_generated=nodes_generated,
    )


HeuristicFn = "callable[[np.ndarray], np.ndarray]"


def make_nn_heuristic(net: nn.Module, device: torch.device):
    """Build a heuristic callable that evaluates ``net`` on a batch of states."""
    def h(states: np.ndarray) -> np.ndarray:
        inputs = torch.from_numpy(cube.batch_to_one_hot(states)).to(device)
        net.eval()
        with torch.no_grad():
            return net(inputs).cpu().numpy()
    return h


def make_vstar_heuristic(distances: np.ndarray):
    """Perfect heuristic for testing: returns exact V* via the lookup table."""
    def h(states: np.ndarray) -> np.ndarray:
        ids = cube.state_ids_batch(states)
        return distances[ids].astype(np.float32)
    return h


def bwas(
    start: np.ndarray,
    heuristic_fn,
    lam: float = 0.6,
    batch_n: int = 100,
    max_nodes: int = 200_000,
) -> SearchResult | None:
    """Batch Weighted A* with a pluggable heuristic.

    ``heuristic_fn(states)`` takes an ``(N, 24)`` array and returns an
    ``(N,)`` array of cost-to-go estimates. Pops the ``batch_n``
    lowest-f nodes per iteration; expands them all; evaluates the
    heuristic on every child in one batched call. Priority is
    ``f = lam * g + h``."""

    start_id = int(cube.state_id(start))
    if start_id == GOAL_ID:
        return SearchResult(actions=[], nodes_expanded=0, nodes_generated=0)

    h_start = float(heuristic_fn(start.reshape(1, -1))[0])

    g_scores = {start_id: 0}
    parents: dict[int, tuple[int, int]] = {}
    closed: set[int] = set()
    open_heap: list[tuple[float, int, int]] = []  # (f, tiebreaker, sid)
    state_by_id: dict[int, np.ndarray] = {start_id: start.copy()}

    counter = 0
    heappush(open_heap, (lam * 0.0 + h_start, counter, start_id))

    nodes_expanded = 0
    nodes_generated = 0

    while open_heap and nodes_expanded < max_nodes:
        # Pop up to batch_n unique not-yet-closed nodes.
        batch_ids: list[int] = []
        while open_heap and len(batch_ids) < batch_n:
            _, _, sid = heappop(open_heap)
            if sid in closed:
                continue
            closed.add(sid)
            batch_ids.append(sid)

        if not batch_ids:
            break

        # The goal might be popped here if it was pushed earlier without
        # immediate-return (defensive; there is also an early-return below).
        for sid in batch_ids:
            if sid == GOAL_ID:
                return SearchResult(
                    actions=_reconstruct(parents, sid),
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                )

        states = np.stack([state_by_id[sid] for sid in batch_ids])  # (B, 24)
        children = cube.expand_all(states)                          # (B*6, 24)
        child_ids = cube.state_ids_batch(children)                  # (B*6,)
        h_children = heuristic_fn(children)                          # (B*6,)

        nodes_expanded += len(batch_ids)
        nodes_generated += len(batch_ids) * cube.NUM_ACTIONS

        for i, parent_sid in enumerate(batch_ids):
            parent_g = g_scores[parent_sid]
            for a in range(cube.NUM_ACTIONS):
                idx = i * cube.NUM_ACTIONS + a
                child_id = int(child_ids[idx])
                if child_id in closed:
                    continue
                child_g = parent_g + 1
                if child_id in g_scores and g_scores[child_id] <= child_g:
                    continue
                g_scores[child_id] = child_g
                parents[child_id] = (parent_sid, a)
                if child_id == GOAL_ID:
                    return SearchResult(
                        actions=_reconstruct(parents, child_id),
                        nodes_expanded=nodes_expanded,
                        nodes_generated=nodes_generated,
                    )
                state_by_id[child_id] = children[idx].copy()
                h_val = 0.0 if child_id == GOAL_ID else float(h_children[idx])
                f = lam * child_g + h_val
                counter += 1
                heappush(open_heap, (f, counter, child_id))

    return None
