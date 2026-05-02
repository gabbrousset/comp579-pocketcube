"""Supervised baseline.

Same network architecture as DAVI, trained as plain regression on
``(state, V*(state))`` pairs from the BFS table. MSE loss, no Bellman
target, no target network. The point: measure how well the network can
learn V* when handed the right answer, as an upper bound for DAVI. The
gap (DAVI MAE 0.83 vs supervised 0.74) is the cost of bootstrapping.

This baseline is unique to the 2x2: the 3x3 state space has 4.3e19
states, so there is no V* table to label against.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import cube
from davi import CubeNet, sample_scrambled_batch, select_device


@dataclass
class SupervisedConfig:
    iterations: int = 20_000
    batch_size: int = 10_000
    lr: float = 1e-3
    eval_every: int = 1000
    eval_samples: int = 5000
    seed: int = 0
    max_scramble: int = 15


def _evaluate(
    net: nn.Module,
    distances: np.ndarray,
    id_to_stickers: np.ndarray,
    rng: np.random.Generator,
    n_samples: int,
    device: torch.device,
) -> dict[str, float]:
    sample_ids = rng.choice(len(distances), size=n_samples, replace=False)
    sample_states = id_to_stickers[sample_ids]
    sample_truth = distances[sample_ids].astype(np.float32)
    inputs = torch.from_numpy(cube.batch_to_one_hot(sample_states)).to(device)
    net.eval()
    with torch.no_grad():
        preds = net(inputs).cpu().numpy()
    err = preds - sample_truth
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


def train(
    config: SupervisedConfig,
    distances: np.ndarray,
    id_to_stickers: np.ndarray,
    device: torch.device | None = None,
    log_path: Path | None = None,
) -> tuple[CubeNet, list[dict]]:
    """Train the supervised baseline on the same reverse-scramble distribution
    DAVI uses, with V* labels looked up from the precomputed table."""
    if device is None:
        device = select_device()
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)

    net = CubeNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)
    history: list[dict] = []
    log_lines: list[str] = []

    print(f"Training supervised on {device} for {config.iterations:,} iterations, batch {config.batch_size:,}")
    for it in range(config.iterations):
        states, _ = sample_scrambled_batch(rng, config.batch_size, config.max_scramble)
        truth = distances[cube.state_ids_batch(states)].astype(np.float32)
        inputs = torch.from_numpy(cube.batch_to_one_hot(states)).to(device)
        targets = torch.from_numpy(truth).to(device)

        net.train()
        preds = net(inputs)
        loss = ((preds - targets) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (it + 1) % config.eval_every == 0 or it == 0:
            loss_val = float(loss.detach().cpu())
            entry = {"iter": it + 1, "loss": loss_val}
            entry.update(_evaluate(net, distances, id_to_stickers, rng, config.eval_samples, device))
            history.append(entry)
            line = f"it {it+1:>6,} | loss {loss_val:.4f} | mae {entry['mae']:.3f} | rmse {entry['rmse']:.3f}"
            print(line, flush=True)
            log_lines.append(line)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("\n".join(log_lines) + "\n")

    return net, history


def load_checkpoint(path: Path, device: torch.device | None = None) -> CubeNet:
    if device is None:
        device = select_device()
    net = CubeNet().to(device)
    net.load_state_dict(torch.load(path, map_location=device))
    net.eval()
    return net
