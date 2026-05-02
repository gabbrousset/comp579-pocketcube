# Solving the Pocket Cube with DAVI

COMP-579 project, Gabriel Caballero

live demo: <https://cubing.gabbrousset.dev/rl>

## dir

- `notebook.ipynb`: the entry point, with narrative and plots.
- `cube.py`: pocket cube environment (state, moves, V* hashing).
- `davi.py`: network architecture and DAVI training loop.
- `supervised.py`: supervised regression baseline on (state, V*) pairs.
- `search.py`: BFS, BWAS, optimal-policy oracle.
- `evaluate.py`: per-depth multi-seed evaluation harness.
- `plotting.py`: matplotlib helpers used by the notebook.
- `vstar.npz`: precomputed V* table (the BFS-from-goal cost-to-go).
- `davi_checkpoint.pt`, `supervised_checkpoint.pt`: trained networks.

## run

```
pip install -r requirements.txt
jupyter lab notebook.ipynb
```

end-to-end runtime on a fresh kernel with the cached V* table and checkpoints is around 2 minutes.

set `RETRAIN = True` in the DAVI cell to retrain from scratch (about 30 minutes on an Apple M1 GPU)

set `RUN_SANITY_CHECK = True` to verify the cube environment reaches all 3,674,160 states (about 3 minutes).

## attribution

- the cube state representation, the 6-action move tables, and the orientation-permutation hashing in `cube.py` are ported from [MeepMoop/py222](https://github.com/MeepMoop/py222) (MIT license), restricted to the 6 quarter-turn moves that fix the DLB corner cubie
- DAVI follows Algorithm 1 of Agostinelli et al. 2019 (DeepCubeA, *Nature Machine Intelligence*), the training loop in `davi.py` is written from scratch in PyTorch
- BWAS follows the description in the same paper (the Methods section)
