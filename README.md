# Predictable Is Not Controllable: reconstruction-free graph world models under node interventions

Code, run records and analysis scripts for the paper

> *Predictable Is Not Controllable: Reconstruction-Free Graph World Models under Node Interventions.* Anonymous submission under review at Transactions on Machine Learning Research (TMLR), 2026.
>
> This repository is an anonymized copy provided for peer review. Author names, affiliations and citation metadata have been removed.

The manuscript PDF will be added here once the current revision is compiled. The LaTeX source is distributed separately.

## What the study does

We train one message-passing world model on graph dynamical systems in which an agent can clamp nodes (the do-operator). The objectives differ only in the loss:

* JEPA with SIGReg (the LeJEPA / LeWorldModel regulariser), stop-gradient, EMA target network or VICReg;
* reconstruction with a 4-step or 8-step training window;
* a hybrid of SIGReg JEPA and reconstruction;
* the losses of three related methods in the same architecture: C-SWM (contrastive; negatives from the batch or from the same trajectory), the effect-matching loss of Do-JEPA (uses counterfactual rollouts), and a state-supervised model in the style of TD-MPC (uses state labels);
* each JEPA with an optional inverse-dynamics (ID) head.

We measure how accurately the models predict intervention effects on unclamped nodes, how well a CEM planner can reach goals in their latent space, and how much task-irrelevant *nuisance* ends up in the latent. The nuisance consists of extra observation channels whose variance, predictability (AR(1) coefficient), dimension and mixing we control; it can also be shared by all nodes or driven by the actions (a controllable distractor). There are five synthetic dynamics families (tanh and softsign recurrent networks, linear, SIS epidemic, Michaelis–Menten gene regulation), two systems on real networks (a metapopulation epidemic on the OpenFlights air network; Kuramoto phase dynamics on the IEEE 118-bus, PEGASE 89-bus and IEEE 300-bus grids), and a small real-data check on the Norman et al. (2019) Perturb-seq screen.

## Main findings

Planning error is the remaining distance to the goal divided by the initial distance (lower is better). The planner reaches 0.17 with the true simulator and 1.40 with random actions.

| Tuned models, family A, clean data (10 seeds) | effect R², h=8 | planning error |
|---|---|---|
| Reconstruction, H=8 | 0.97 | 0.24 |
| JEPA, EMA target | 0.98 | 0.24 |
| JEPA, SIGReg λ=10 | 0.88 | 0.35 |
| JEPA, SIGReg λ=1 | 0.21 | 0.92 |
| JEPA, SIGReg + inverse dynamics | 0.97 | 0.23 |
| **JEPA, EMA + inverse dynamics** | **0.99** | **0.19** |
| C-SWM, batch negatives | 0.00 | 0.81 |
| C-SWM, same-trajectory negatives | 0.99 | 0.20 |
| Do-JEPA effect loss (counterfactual data) | 0.90 | 0.34 |
| State-supervised (state labels) | 1.00 | 0.19 |

1. **Reconstruction with a long window is a strong baseline.** Most of the earlier JEPA advantage came from a 4-step reconstruction window.
2. **A whitened JEPA keeps what is predictable, not what is relevant.** For linear models this is a theorem: the encoder takes the top eigenvectors of the predictable covariance, i.e. it does slow feature analysis. In the deep models, white nuisance stays out of the SIGReg latent. Slow or fixed nuisance gets in, and spare latent dimensions fill up with it.
3. **SIGReg has a narrow working range** on this problem: λ ≤ 1 collapses, and λ = 0.1–0.3 is worse than no regulariser.
4. **Latent planning fails when nuisance dominates latent distances, not when nuisance can merely be decoded.** Across 3,639 models, the label-free action sensitivity and the nuisance share of latent distances track planning failure (Spearman −0.76 and 0.54; 0.74 among models trained with nuisance). Nuisance R² does not (0.12).
5. **An inverse-dynamics head repairs planning when the actions do not move the nuisance.** EMA + ID plans within 0.02–0.08 of the true simulator in all 15 combinations of dynamics family and nuisance type, and also under 16 or 64 nuisance channels per node, where every objective without ID fails. The label-free controllable-subspace cost does not repair planning.
6. **Inverse dynamics, theory.** With a linear ID term the exact optimum mixes slow nuisance into the state below a threshold weight (0.18, 0.69, 1.87 for ρ_ν = 0.9, 0.95, 0.99; the coordinate-aligned analysis gives 0.14, 0.33, 0.49) and prefers a controllable distractor at every weight. Gradient descent on linear models finds these mixed codes.
7. **A strong, fast controllable distractor removes the benefit of ID** (EMA JEPA 0.46 without, 0.50 with), as the theory predicts; a slowly responding one does not (0.55 → 0.26).
8. **C-SWM depends on its negatives.** With batch negatives it learns nothing about actions; with negatives from the same trajectory it matches EMA + ID in most settings, but fails under 64 channels of white noise per node, where ID still works.
9. **Real networks.** On the power grids (trained on 20-bus pieces, tested on full grids of up to 300 buses) and the air network (trained on the Americas, tested on the rest of the world) the ranking holds. Under slow nuisance, reconstruction and the EMA JEPA fail to plan (0.70–1.56), while EMA + ID plans at 0.35 (grid) and 0.22 (air).
10. **Real data (negative result).** On held-out double perturbations of the Norman screen, no model approaches the additive baseline (top-20 DE Pearson 0.97, against at most 0.66 for any learned model).

The negative results are reported in full in the paper.

## Installation

Tested with Python 3.11, PyTorch 2.7 (CUDA 12.6), NumPy 2.4, SciPy 1.17, pandas 3.0, NetworkX 3.6, Matplotlib 3.11 and h5py 3.16.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All commands below run from the repository root. A GPU is optional. A default run takes about 80 s on one H100 and about 4 minutes on one CPU core.

## Reproducing the paper

### Figures and tables from the released run records

`results/` contains one JSON record per trained model (4,066 runs on synthetic systems and real networks, including 180 tuning runs, and 315 Norman record files: 300 trained models plus the non-learned baselines), plus the aggregated CSVs. To regenerate every figure, table and the `numbers.tex` macro file:

```bash
python -m gjwm.aggregate results              # results/runs.csv, results/roll.csv
python -m gjwm.paper_figs results out/        # out/figures/*.pdf, out/tables/*.tex, out/numbers.tex
python -m gjwm.stats results                  # plain-text summaries per experiment
```

### Re-running the experiments

Each experiment is a list of jobs. A job is skipped if its result file already exists, so any number of workers can share one list. To re-run from scratch, point `--out` to an empty directory.

```bash
python -m gjwm.run --exp E0_main --list                       # number of jobs
bash scripts/run_local.sh E0_main 8                           # 8 local worker processes
sbatch --partition=<yours> slurm/pool.sh E0_main 28           # 4 GPUs x 28 processes (CUDA MPS)
```

| Experiment | Jobs | Paper |
|---|---|---|
| `E1_tune` | 180 | hyperparameter tuning on seeds 100–102 → `results/tuned_hp.json` (Table 6) |
| `E0_tuned` | 120 | main comparison at tuned hyperparameters (Table 1, Figs. 3–4) |
| `E0_main`, `E0_long` | 120 each | default width; 3000 training steps (Tables 4–5) |
| `E2_nuis` | 585 | nuisance dose–response, more channels, mixing (Fig. 6, Table 8) |
| `E3_reg` | 300 | SIGReg weight, stop-gradient, EMA, VICReg (Fig. 5, Table 7) |
| `E4_families`, `E4b_ema` | 345 + 75 | five dynamics families, training topologies (Fig. 8) |
| `E5_scale` | 81 | S/M/L scale study (Table 11) |
| `E6_extra` | 315 | capacity control and fixed nuisance (Tables 8, 10) |
| `E7_dz` | 300 | latent width (Fig. 5) |
| `E8_remedy`, `E9_id`, `E10_dim` | 60 + 340 + 60 | inverse dynamics: families, ablations, nuisance (Figs. 3, 8; Tables 8–9) |
| `E11_drive` | 160 | action-driven (controllable) distractor (Fig. 9, Table 13) |
| `E12_shared` | 70 | nuisance shared by all nodes (Table 14) |
| `E13_base` | 600 | C-SWM, Do-JEPA effect loss, state-supervised: main comparison, nuisance, families (Tables 1, 12) |
| `E14_real` | 220 | air-travel epidemic and power grids (Table 2); needs `data/nets/` |
| `E15_tn` | 120 | C-SWM with same-trajectory negatives on the distractor, shared and high-dimensional nuisance (Tables 8, 13, 14) |

Seeds fix the training graphs, trajectories, initialisation and evaluation sets. On the same hardware, runs are deterministic: configurations that appear in several experiments give identical results. Across hardware they are not bit-identical. A CPU re-run of a synthetic GPU job (family A) reproduced all reported metrics to within 0.002. A CPU re-run of a reconstruction job on the air network diverged from the first batch (loss 0.7524 vs. 0.7502) and ended with a planning error of 0.255 vs. 0.232 on GPU, inside the seed-to-seed spread (0.25 ± 0.02); its effect and state accuracies, which are ill-conditioned on that network, differed far more. Expect agreement at the level of the seed spread, not exact numbers, on other hardware.

### Norman Perturb-seq screen

```bash
bash scripts/get_data.sh                 # downloads ~0.7 GB, checks md5, writes data/norman/norman_prep.npz
sbatch slurm/real_pool.sh 8 2000         # or: python -m gjwm.real --data data/norman/norman_prep.npz --out results/R_norman
```

The data come from scPerturb (Zenodo record 7041849, `NormanWeissman2019_filtered.h5ad`) and the Gene Ontology Consortium (`goa_human.gaf.gz`). Please cite Norman et al. (2019) and scPerturb if you use them.

### Real networks

```bash
bash scripts/get_data.sh                 # also downloads OpenFlights and MATPOWER files to data/nets/
```

The network files are read from `data/nets/` (override with the environment variable `GJWM_NETS`). OpenFlights data are under the Open Database License; MATPOWER case files are distributed with MATPOWER under its BSD-style licence. Please cite OpenFlights, MATPOWER (Zimmerman et al., 2011) and, for the 89-bus case, Josz et al. (2016).

### Linear analysis

```bash
python -m gjwm.linear_theory             # results/linear_theory.json (Fig. 1, Propositions 1-2)
python -m gjwm.linear_theory id          # results/linear_theory_id.json (Fig. 2, Proposition 3)
```

`results/linear_theory_id_global.json` holds the global two-dimensional population optimum used to check Proposition 3(b).

## Repository layout

```
gjwm/
  sim.py            dynamics families, graph generators, nuisance observation model (incl. shared and action-driven), datasets
  nets.py           OpenFlights and MATPOWER loaders, subnetwork sampling
  models.py         message-passing encoder/predictor; JEPA/EMA/VICReg/reconstruction/hybrid/C-SWM/Do-JEPA/state-supervised losses; SIGReg; inverse dynamics
  evaluate.py       probes, effect/state accuracy, label-free diagnostics, nuisance share, CEM planning
  run.py            experiment registry and job runner
  aggregate.py      JSON records -> runs.csv (one row per model) and roll.csv (one row per model, eval graph, horizon)
  paper_figs.py     all figures and LaTeX tables of the paper
  stats.py          text summaries
  linear_theory.py  numerical checks of Propositions 1-3
  prep_norman.py    Norman screen preprocessing and GO graph
  real.py           models, baselines and metrics on the Norman screen
results/            per-run JSON records, runs.csv, roll.csv, R_norman_all.csv, tuned_hp.json, linear_theory.json
literature/         literature review notes, search log (arXiv API queries), verified BibTeX, retrieval scripts
slurm/, scripts/    cluster and local launchers, data download
paper/              manuscript PDF (added after compilation)
```

Key columns of `results/runs.csv`: `exp`, `label` (model and settings), `seed`, `fam`, `nuis` (σ_ν), `rho` (ρ_ν), `nuis_d`, `dz`, `h` (hidden width), `plan_model_err_med` (planning error, latent cost), `plan_ctrl_err_med` (controllable-subspace cost), `plan_probe_err_med` (probe cost), `nuis_r2_ho` (nuisance R²), `nuis_sens` (nuisance share of latent distance) and `lf_*` (label-free diagnostics). `results/roll.csv` holds `eff_r2` and `state_r2` (frame probe), the `_rp` variants (rollout probe) and `act_sens`, per evaluation graph (`eval`) and horizon (`hz`).

## Caveats

* The dynamics are simulated, also on the real networks (up to 300 nodes), and node states are one-dimensional. The M/L models in the scale study were not tuned and use 3 seeds.
* The baselines re-implement the core loss of each method in our architecture; for Do-JEPA only the effect-matching term is implemented.
* Effect accuracy on the air network is ill-conditioned (effects on unclamped nodes are tiny), so only planning is reported there.
* Effect and state accuracy are read out through a quadratic ridge probe. For reconstruction models with a 4-step window, a probe fitted on rolled-out latents gives higher state accuracy than the frame probe used in the main tables (both are in `roll.csv`).
* Most cited 2026 works are preprints, and their descriptions in the paper are based on abstracts. `literature/lit_review.md` records what was checked and how.

## Citation

```bibtex
@article{anonymous2026predictable,
  title   = {Predictable Is Not Controllable: Reconstruction-Free Graph World Models under Node Interventions},
  author  = {Anonymous},
  journal = {Manuscript submitted to Transactions on Machine Learning Research},
  year    = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Run records and figures: CC BY 4.0. The Norman screen and GO annotations are subject to their own licences and are not redistributed here.
