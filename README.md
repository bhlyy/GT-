# Rewriting the Energy Landscape: Gauge Transformation for DRL Combinatorial Optimization

Code for the paper *Rewriting the Energy Landscape: Efficient Multi-Trajectory Exploration for Combinatorial Optimization via Gauge Transformations*.

Gauge Transformation (GT) is a training-free post-processing step for DRL solvers on Ising-formulated problems. After the solver returns a solution, GT flips the signs of the Ising weights so that this solution maps back to the all `-1` start state, lets the solver search again on the transformed graph, and maps the result back with the inverse transformation. Each step leaves the Ising energy unchanged, so GT gives the solver a new starting point at the same energy level.

## Repository layout

```
OptiGNN/                     framework (envs, GNN models, DQN agent, metrics, baselines)
  explorer/gauge_transform.py    GT: climbing and exploration modes, Greedy-GT
  baseline/common/               greedy approximation algorithms
  baseline/heuristic/            SA for each problem; maxcut_heuristics.py has HCA / SA / ACA
  baseline/solver/gurobi/        Gurobi models for MaxCut, MVC, NPP
  config/*.yaml                  per-problem hyperparameters (graph sizes, GNN, DQN)
  paths.py                       project-relative paths for models, results and logs
  settings.py                    verbose / plot switches and device selection
experiments/
  run.py                         command-line entry point for training and all experiments
  problems.py                    problem definitions (env, metric, baselines, checkpoint loading)
  verification.py                experiment implementations; each writes an xlsx to results/
pretrainedmodels/<Problem>/      checkpoints (model_step_*.pt) and training logs (vc.csv, loss.csv)
tests/                           scripts for the other problems in OptiGNN (MIS, MDC, SCP, TSP, ...)
results/                         experiment outputs
```

## Installation

Python 3.9 or newer. Install PyTorch and `torch-scatter` for your CUDA version first, then the rest:

```bash
pip install -r requirements.txt
```

The Gurobi experiment needs `gurobipy` and a valid Gurobi licence. Everything else runs without it.

## Usage

Run all commands from the project root. The device defaults to `cuda:0` when available and `cpu` otherwise; use `--device` to override it.

```bash
python experiments/run.py --problem {maxcut,mvc,npp} --exp <experiment> [options]
```

| `--exp` | What it does | Output in `results/` |
|---|---|---|
| `train` | Train CONQUER with the settings in `OptiGNN/config/<Problem>.yaml` | checkpoints in `pretrainedmodels/<Problem>/` |
| `compare` | DQN vs DQN-GT, plus the baselines in `--baselines`, for each size in `--sizes` | `<Problem>_compare.xlsx` |
| `exploration` | GT-Climbing vs GT-Exploration with `n_iter = fraction × n` | `<Problem>_exploration.xlsx` |
| `greedy-gt` | Greedy vs Greedy-GT | `<Problem>_greedy_gt.xlsx` |
| `gurobi` | Gurobi reference solution (`--time-limit`, default 7200 s) | `<Problem>_gurobi_<n_min>-<n_max>.xlsx` |
| `heuristics` | DQN-GT vs HCA / SA / ACA from the same initial solution (MaxCut only) | `MaxCut_heuristics_n<n>.xlsx` |
| `trace` | Objective value after each GT cycle on one graph | `<Problem>_gt_trace_n<n>.xlsx` |
| `one` | Solve one graph and print the solutions | console |

Common options:

- `--sizes 20 100 100-200`: a single number means a fixed size; `a-b` means sizes drawn from that range.
- `--n-graphs N`: number of test graphs per size.
- `--baselines greedy sa`: baselines to run in `compare` and `one`.
- `--model-dir "MaxCut - 100-200"`: load checkpoints from another folder in `pretrainedmodels/`.
- `--step S`: load a specific checkpoint. By default the best step in `vc.csv` is used.
- `--verbose`: print per-iteration GT and SA output.
- `--plot` / `--save-plots`: show plots, or save them and the SA iteration traces to `results/figures/`.

Training logs for TensorBoard are written to `logs/`.

## Reproducing the paper

| Paper item | Command |
|---|---|
| Table 3, DQN and DQN-GT rows (also gives Greedy and SA with `--baselines`) | `python experiments/run.py --problem maxcut --exp compare --sizes 20 100 --baselines greedy sa` (repeat with `mvc`, `npp`) |
| Table 3, Greedy-GT rows | `python experiments/run.py --problem maxcut --exp greedy-gt --sizes 20 100` |
| Table 3, Gurobi rows | `python experiments/run.py --problem maxcut --exp gurobi --sizes 20 100` |
| Table 5, generalization | `python experiments/run.py --problem maxcut --exp compare --model-dir "MaxCut - 100-200" --sizes 100-200 200-400 400-600` (one run per training folder) |
| Table 6, GT iterations vs scale | `python experiments/run.py --problem maxcut --exp compare --sizes 20-100 100-200 200-300 300-400 400-500` |
| Table 7, exploration mode | `python experiments/run.py --problem maxcut --exp exploration --sizes 20 100 200` |
| Table 8 and Fig. 6, heuristics | `python experiments/run.py --problem maxcut --exp heuristics --sizes 200` |
| Fig. 4, GT energy curve | `python experiments/run.py --problem maxcut --exp trace --sizes 50` |

Results tables report the average objective value `v`. The ratio `R` used in the paper is `v / v_Gurobi`, and `I_q` is the difference in `R` with and without GT.

POMO and POMO-GT results in Table 3 come from a separate POMO code base and are not included here. The real-world Gset experiments (Table 4) need the Gset graph files, which are not included either.


## License

MIT, see [LICENSE](LICENSE).
