# Machine and environment of the shipped runs

All six benchmark JSON suites in `data/runs/` were produced by deterministic controlled classical simulations executed single-threaded on an Apple M4 host (`arm64`, 10 cores, 16 GB unified memory, macOS). Stochastic trajectories use explicit SplitMix64-seeded `NumPy` `PCG64` generators in `float64`/`complex128` precision.

## Verified software environment (Table S5, Panel B)

| Component | Package | Version | Role |
|---|---|---|---|
| Runtime & numerics | Python / `numpy` / `scipy` | `3.11.9` / `2.4.6` / `1.17.1` | Linear algebra, sparse `eigsh`, `scipy.optimize.milp`, Wilcoxon–Holm |
| Simulated annealing | `dwave-neal` | `0.6.0` | Single-threaded C++ geometric-schedule SA |
| Minor embedding | `minorminer` / `dwave-networkx` | `0.2.23` / `0.8.19` | Pegasus $`P_{16}`$ / Zephyr $`Z_{15}`$ graphs, heuristic and `busclique` embedding |
| Gate routing | `qiskit` | `2.6.2` | SABRE routing on 57-qubit Heavy-Hex and 2D Grid topologies |
| Exact MILP | `highspy` (`HiGHS`) | `1.16.0` | Exact mixed-integer ground-truth reference |
| Auxiliary I/O & plots | `pandas` / `openpyxl` / `cvxpy` / `matplotlib` | `3.1.1` / `3.1.5` / `1.9.4` / `3.11.2` | Raw POS ingestion, QP projection fallback, vector APS PDFs |

## Shipped benchmark suites (`data/runs/`)

| File (`data/runs/`) | Size | Paper scope | CLI generator (`python -I ...`) | Primary top-level records |
|---|---|---|---|---|
| `pos_datasets.json` | `5.7 KB` | Sec. II.B, SM Sec. S2, Table S1 | `experiments/prepare_pos_matrices.py` | `datasets` (4 primary Dominick's categories + 3 external sign-audit panels) |
| `walsh_encodings.json` | `90 KB` | Sec. III, Fig. 2(a,c), SM Secs. S3 & S6, Table S2 (Panels B–C), Fig. S1, Table S6 | `experiments/run_benchmarks.py --suite encodings` | `walsh_bound_audit`, `universal_surjective_k3_to_k32`, `nonuniform_pos_ladders`, `permutation_cones`, `minorminer_m12_sweep`, `adaptive_mixed_archive` |
| `dominicks_l20_cells.json` | `372 KB` | Sec. III, Table I, Fig. 2(b), SM Secs. S3 & S6, Table S2 (Panel A), Fig. S2(b), Table S6 | `experiments/run_benchmarks.py --suite encodings` | `k357_pooled_n540`, `k8_pooled_n180`, `canned_soup_m20_k8_l20`, `wilcoxon_holm_18cell_k357`, `wilcoxon_holm_pooled_family5`, `cells_l20` |
| `noisefloor_barriers.json` | `231 KB` | Sec. IV, Figs. 3–4, SM Secs. S1.2, S3.3 & S6, Table S2 (Panel D), Fig. S2, Table S6 | `experiments/run_benchmarks.py --suite noisefloor` and `--suite barriers` | `noisefloor_36_regimes`, `spectral_barriers`, `secondary_controls` |
| `admm_embedding.json` | `138 KB` | Sec. V, Table II, Figs. 5–6, SM Secs. S4 & S6, Table S3, Table S6 | `experiments/run_benchmarks.py --suite admm` and `--suite embedding` | `tournament_2s_n100`, `tournament_5s_n60`, `noiseless_control_2s_n30`, `pegasus_topology_m24`, `embedding_cliff`, `p16_chain_break_scaling`, `chain_break_decoder_sweep`, `dominicks_m15_embedding` |
| `qaoa_heavyhex.json` | `356 KB` | Sec. VI, Figs. 7–9, SM Secs. S5 & S6, Table S4, Fig. S3, Table S6 | `experiments/run_benchmarks.py --suite qaoa` | `dw_xy_subspace_invariance`, `single_sku_dla_k4`, `gradient_masking_m3_k4`, `dc_noise_crossover_m3_k4_p2`, `heavy_hex_m3_n30`, `heavy_hex_m4_readout_zne_n12`, `fractional_lp_m3_n30`, `fractional_lp_m4_n15` |

## Simulation schedules and hyperparameters (Table S5, Panel A)

- **Analog quantization and noise model:** $`L = 20`$ discrete coupling levels (with $`L \in \{10, 20, 40\}`$ in the 36-regime noise-floor sweep), default Gaussian control perturbations $`\sigma_h = 0.05`$, $`\sigma_J = 0.02`$, penalty floor $`1.05\,C_{\min, i}`$, and ceiling guard $`0.90\,\alpha_{\max}^{\mathrm{enc}}`$.
- **Simulated annealing schedules (`dwave-neal`, geometric):** $`16 \times 250`$ reads $`\times`$ sweeps for Dominick's $`L = 20`$ ($`30`$ runs/cell), $`16 \times 900`$ for 12 nonuniform POS grids, $`48 \times 500`$ for Adaptive Mixed ($`M \le 64`$, $`\alpha_F = 1.0`$), and $`14 \times 600`$ for the 36-regime noise-floor validation.
- **Exact Metropolis spectroscopy:** Exact $`2^N \times 2^N`$ symmetrized transition matrix $`S_{\beta_{\mathrm{obj}}}`$ diagonalized via `scipy.sparse.linalg.eigsh` (`which="LA"`, $`\mathrm{tol} = 10^{-11}`$, 15,000 max iterations; 10 runs per regime).
- **Two-block ADMM tournament and minor embedding:** Equal single-threaded CPU wall-clock budgets $`t \in \{2.0, 5.0\}\,\mathrm{s}`$ with preprocessing deducted ($`\rho_0 = 0.45 \times \mathrm{scale}`$, $`\rho_{\mathrm{up}} = 1.12`$, $`\rho_{\mathrm{down}} = 0.94`$, bounds $`[0.30, 6.0]`$, $`0.015\,\mathrm{s}`$ inner SA slice, `L-BFGS-B` dual projection; `Tabu` tenure 7, `Swap-SA` 3,000 steps/restart). Embedding cliff sweeps use `minorminer` (15 trials, $`15\,\mathrm{s}`$ timeout) and deterministic `busclique` on $`P_{16}`$ / $`Z_{15}`$ at densities $`d \in \{0.08, 0.12\}`$ and $`\alpha_F \in [0.5, 2.0]`$.
- **Gate-model Heavy-Hex QAOA, ZNE, and fractional-LP:** `Qiskit` SABRE routing on a 57-qubit IBM Heavy-Hex lattice, `L-BFGS-B` optimization (4 restarts, 60 iterations per depth $`p \in \{1, 2\}`$, warm-start regularization $`\varepsilon = 0.25`$), and Rao-Blackwellized 15-Pauli two-qubit CX depolarizing trajectories ($`n_{\mathrm{traj}} = 400`$ at $`M = 3`$, $`120`$ at $`M = 4`$; $`p_{2q} \in [1, 5] \times 10^{-3}`$, $`p_{\mathrm{ro}} = 0.015`$, $`p_{1q} = 0`$, no idle $`T_1/T_2`$).
