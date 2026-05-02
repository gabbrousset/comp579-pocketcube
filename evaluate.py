"""Evaluation harness: compare solvers on a per-scramble-depth test set."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

import cube
import search


@dataclass
class SolveRecord:
    solver: str
    depth: int                # scramble depth (1..14)
    optimal: int              # V*(start)
    solved: bool
    length: int               # solution length (0 if not solved)
    nodes_expanded: int
    seconds: float
    h_predicted: float = float("nan")  # heuristic prediction at start (for DAVI only)
    seed: int = 0                       # eval seed (for multi-seed runs)


def _make_test_set(rng: np.random.Generator, per_depth: int, max_depth: int):
    """Test states at every scramble depth from 1 to ``max_depth``."""
    out: list[tuple[int, np.ndarray]] = []
    for d in range(1, max_depth + 1):
        for _ in range(per_depth):
            s, _ = cube.random_scramble(rng, d)
            out.append((d, s))
    return out


def evaluate(
    distances: np.ndarray,
    net: nn.Module | None,
    device: torch.device | None,
    per_depth: int = 30,
    max_depth: int = 14,
    bwas_lambda: float = 0.6,
    bwas_batch_n: int = 10,
    bwas_max_nodes: int = 100_000,
    bfs_max_expansions: int = 1_000_000,
    seed: int = 1234,
    extra_nets: dict[str, nn.Module] | None = None,
    bwas_lambdas: list[float] | None = None,
) -> list[SolveRecord]:
    """Run all configured solvers on the test set and return one
    ``SolveRecord`` per (state, solver) pair.

    If ``bwas_lambdas`` is given, BWAS is run once per λ value with a
    distinct ``solver`` label; the canonical ``davi_bwas`` label still
    refers to ``bwas_lambda``.
    """
    rng = np.random.default_rng(seed)
    test_states = _make_test_set(rng, per_depth, max_depth)
    records: list[SolveRecord] = []
    lambdas_to_run = bwas_lambdas if bwas_lambdas is not None else [bwas_lambda]

    print(f"Evaluating on {len(test_states)} test states ({per_depth} per depth, depth <= {max_depth}), seed {seed}")

    for i, (depth, start) in enumerate(test_states):
        opt_dist = int(distances[int(cube.state_id(start))])

        # Optimal-policy oracle.
        t0 = time.perf_counter()
        opt_res = search.optimal_solve(start, distances)
        records.append(SolveRecord(
            solver="optimal", depth=depth, optimal=opt_dist,
            solved=True, length=opt_res.length,
            nodes_expanded=opt_res.nodes_expanded,
            seconds=time.perf_counter() - t0,
            seed=seed,
        ))

        # Uninformed BFS-from-start (skip when scramble depth too high).
        if depth <= 9:
            t0 = time.perf_counter()
            bfs_res = search.bfs_from_start(start, max_expansions=bfs_max_expansions)
            records.append(SolveRecord(
                solver="bfs", depth=depth, optimal=opt_dist,
                solved=bfs_res is not None,
                length=bfs_res.length if bfs_res else 0,
                nodes_expanded=bfs_res.nodes_expanded if bfs_res else bfs_max_expansions,
                seconds=time.perf_counter() - t0,
                seed=seed,
            ))

        # DAVI + BWAS, plus any extra nets (e.g. supervised baseline).
        candidates: list[tuple[str, nn.Module]] = []
        if net is not None and device is not None:
            candidates.append(("davi_bwas", net))
        if extra_nets is not None and device is not None:
            for name, n in extra_nets.items():
                candidates.append((name, n))
        for solver_name, n in candidates:
            heuristic = search.make_nn_heuristic(n, device)
            h_pred = float(heuristic(start.reshape(1, -1))[0])
            for lam in lambdas_to_run:
                # When ablating over lambda, suffix the solver label with the value.
                label = solver_name if len(lambdas_to_run) == 1 else f"{solver_name}_lam{lam:g}"
                t0 = time.perf_counter()
                bwas_res = search.bwas(
                    start, heuristic,
                    lam=lam, batch_n=bwas_batch_n, max_nodes=bwas_max_nodes,
                )
                records.append(SolveRecord(
                    solver=label, depth=depth, optimal=opt_dist,
                    solved=bwas_res is not None,
                    length=bwas_res.length if bwas_res else 0,
                    nodes_expanded=bwas_res.nodes_expanded if bwas_res else bwas_max_nodes,
                    seconds=time.perf_counter() - t0,
                    h_predicted=h_pred,
                    seed=seed,
                ))

        if (i + 1) % max(1, len(test_states) // 10) == 0:
            print(f"  {i + 1:>4}/{len(test_states)}", flush=True)

    return records


def summarize(records: list[SolveRecord]) -> dict:
    """Per-solver, per-depth summary. When records span multiple seeds, also
    reports the standard deviation of per-state metrics across seeds (i.e.,
    the spread of per-seed averages, computed by first averaging within each
    seed and then taking the std across seeds)."""
    by_solver: dict[str, dict] = {}
    for r in records:
        by_solver.setdefault(r.solver, {}).setdefault(r.depth, []).append(r)

    summary: dict = {}
    for solver, by_depth in by_solver.items():
        summary[solver] = {}
        for depth, rs in by_depth.items():
            solved = [r for r in rs if r.solved]
            seeds = sorted({r.seed for r in rs})
            entry = {
                "n": len(rs),
                "n_solved": len(solved),
                "n_seeds": len(seeds),
                "solve_rate": len(solved) / len(rs),
                "mean_length": float(np.mean([r.length for r in solved])) if solved else float("nan"),
                "mean_optimal": float(np.mean([r.optimal for r in rs])),
                "mean_excess": float(np.mean([r.length - r.optimal for r in solved])) if solved else float("nan"),
                "mean_nodes": float(np.mean([r.nodes_expanded for r in solved])) if solved else float("nan"),
                "mean_seconds": float(np.mean([r.seconds for r in solved])) if solved else float("nan"),
            }
            if len(seeds) > 1:
                # Compute per-seed averages, then std across seeds.
                per_seed_nodes = []
                per_seed_excess = []
                per_seed_solve = []
                for s in seeds:
                    rs_s = [r for r in rs if r.seed == s]
                    sv_s = [r for r in rs_s if r.solved]
                    per_seed_solve.append(len(sv_s) / len(rs_s))
                    per_seed_nodes.append(
                        float(np.mean([r.nodes_expanded for r in sv_s])) if sv_s else float("nan")
                    )
                    per_seed_excess.append(
                        float(np.mean([r.length - r.optimal for r in sv_s])) if sv_s else float("nan")
                    )
                entry["std_solve_rate"] = float(np.std(per_seed_solve, ddof=0))
                entry["std_nodes"] = float(np.nanstd(per_seed_nodes, ddof=0))
                entry["std_excess"] = float(np.nanstd(per_seed_excess, ddof=0))
            summary[solver][depth] = entry
    return summary


def records_to_npz(records: list[SolveRecord]):
    """Convert records to a structured array friendly for np.savez."""
    if not records:
        return {}
    keys = list(asdict(records[0]).keys())
    return {k: np.array([asdict(r)[k] for r in records]) for k in keys}
