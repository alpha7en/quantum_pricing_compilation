# quantum_pricing_compilation

[![DOI](https://zenodo.org/badge/1488258343.svg)](https://doi.org/10.5281/zenodo.24970559)

Replication package and Python library (`qprice_compile`) for *"Hardware-Aware Quantum Compilation for Mixed-Sign Multilevel Retail Pricing"* (P. Chuklanov, 2026).

The repository implements exact Walsh–Hadamard truncation audits and universal penalty-free surjective codes on the product simplex $`\Delta_K^M`$, an analytical analog noise-floor theory and exact Metropolis spectral-gap spectroscopy, sparse two-block alternating direction method of multipliers (ADMM) with Pegasus $`P_{16}`$ / Zephyr $`Z_{15}`$ minor-embedding and chain-break diagnostics, and gate-model QAOA compilation with encoding-native domain-wall $`XY`$ mixers, 57-qubit IBM Heavy-Hex SABRE routing, Richardson $`1{\times}/3{\times}`$ zero-noise extrapolation (ZNE), and strictly fractional-LP benchmarks on empirical Dominick's Finer Foods scanner panels. Classical exact solvers (`HiGHS`) and double-precision CPU metaheuristics (`Tabu`, `Swap-SA`) remain superior across all tested scales; the codebase studies hardware-aware compilation laws and failure boundaries rather than claiming quantum speedup.

## Quick start

```bash
pip install -e ".[experiments]"
```

All analytical checks, paper tables, and vector figures run directly from the repository root with `python -I` using only the shipped aggregates in `data/runs/`:

```bash
python -I experiments/checks/analytical_identities.py
python -I experiments/tables/table01_encodings.py
python -I experiments/figures/fig02_walsh_compression.py
```

Direct library usage comparing a penalty-free surjective code (`Surj-Adj`, $`C_p \equiv 0`$) against a penalized domain-wall encoding on a mixed-sign multilevel pricing instance:

```python
from qprice_compile import (
    encode_domain_wall,
    encode_surjective,
    generate_bilinear_pricing_instance,
    surj_adj_codebook,
    verify_walsh_bound_exact,
)

inst = generate_bilinear_pricing_instance(M=4, K=5, halo_frac=0.45, seed=2026)
cb = surj_adj_codebook(K=5)
surj = encode_surjective(inst, cb, name="surj_adj", levels=20)
dw = encode_domain_wall(inst, penalty_mode="1flip", safety=1.05, levels=20)
audit = verify_walsh_bound_exact(inst, cb)
# surj.n_qubits == 12 (vs. dw.n_qubits == 16), surj.penalty == 0.0
# surj.dr_metrics["dr_signal"] == 14.74 (vs. dw.dr_metrics["dr_signal"] == 73.52)
# audit["bound_holds"] is True (profit_loss <= bound_2_l1, Eq. (5))
```

## Encoding and compilation hierarchy (Sections II–VI)

| Family | Regime / Section | Qubits per SKU | Constraint handling | Headline metric (paper) |
|---|---|---|---|---|
| `Surj-Adj` / `Surj-Lin` | Analog $`L = 20`$ (Sec. III, Table I) | $`\lceil \log_2 K \rceil`$ | Penalty-free ($`C_p \equiv 0`$) | $`\Pi/\Pi^* = 0.909 \pm 0.080`$ / $`0.879 \pm 0.092`$, `100.0%` feas. |
| `DW` (global / `DW-NF`) | Analog $`L = 20`$ (Secs. III–IV, Table I) | $`K - 1`$ | Quadratic chain penalty | $`\Pi/\Pi^* = 0.714 \pm 0.187`$ / $`0.703 \pm 0.271`$, `100.0%` / `91.9%` feas. |
| `OH` (`OH-NF` / raw) | Analog $`L = 20`$ (Secs. III–IV, Table I) | $`K`$ | Quadratic simplex penalty | $`\Pi/\Pi^* = 0.502 \pm 0.385`$ / $`0.371 \pm 0.379`$, `67.6%` / `72.8%` feas. |
| `Two-block ADMM` | Global constraints (Sec. V, Table II) | $`1`$ (binary) | Sparse dual splitting (`716` edges) | `3.88%` gap vs. `48.57%` (`AL-QUBO`) at $`t = 2.0\,\mathrm{s}`$ ($`L = 20`$) |
| `DW-XY` vs. `Two-spin WS-LP` | Gate-model QAOA (Sec. VI, Table S4) | $`K - 1`$ vs. $`\lceil \log_2 K \rceil`$ | Invariant subspace vs. warm start | `0` leakage (`DW-XY`); up to $`5.18\times`$ fewer Heavy-Hex CNOTs (`WS-LP`) |
| `HiGHS`, `Tabu`, `Swap-SA` | Classical CPU controls (Secs. V–VI) | — | Unquantized `float64` ($`C_p = 0`$) | `0.07%` (`Tabu`), `0.48%` (`Swap-SA`) at $`t = 2.0\,\mathrm{s}`$; exact MILP in $`4.7\text{--}15.2\,\mathrm{ms}`$ |

## Repository map

| Path | Contents |
|---|---|
| `qprice_compile/pos_data.py` | Derived Dominick's matrix loader, dense OLS and sparse OMP cross-elasticity estimators, structural halo/frustration/effective-rank metrics (Sec. II.B, SM Sec. S2) |
| `qprice_compile/encodings.py` | Ising/QUBO mappings, exact Walsh–Hadamard truncation bound, universal surjective codebooks (`Surj-Adj`, `Surj-Lin`), `DW`/`OH` encoders, $`S_8/B_3`$ and $`S_{16}/B_4`$ permutation cones, $`L`$-level quantization (Secs. II–III, Eqs. (1)–(6), SM Sec. S1.1) |
| `qprice_compile/noisefloor.py` | Analytical analog noise-floor theory ($`\alpha_{\mathrm{NF}}^*`$, $`\alpha_{\max}^{\mathrm{enc}}`$), exact $`N = 13`$ carry-bit minimax barrier profiles, exact $`2^N`$ Metropolis spectral-gap spectroscopy (Sec. IV, Eqs. (7)–(8), SM Eqs. (S4)–(S12)) |
| `qprice_compile/admm_embedding.py` | Sparse two-block ADMM (`L-BFGS-B` dual projection, McCormick LP warm start), 3-block ADMM self-locking verifier, `AL-QUBO`/`Unbal-QUBO`/`Slack-QUBO`, `Tabu`/`Swap-SA`, Pegasus $`P_{16}`$ / Zephyr $`Z_{15}`$ `minorminer` and `busclique` embedding, chain-break decoders (Sec. V, Eq. (9), SM Eqs. (S13)–(S16)) |
| `qprice_compile/qaoa_routing.py` | Invariant domain-wall $`XY`$ mixer, single-CNOT $`R_Y`$ decomposition, single-SKU dynamical Lie algebra (DLA), IBM 57-qubit Heavy-Hex SABRE routing, Rao-Blackwellized CX depolarizing trajectories, Richardson $`1{\times}/3{\times}`$ ZNE, strictly fractional-LP benchmarks, counterdiabatic crossover (Sec. VI, Eq. (10), SM Eqs. (S17)–(S19)) |
| `qprice_compile/stats.py` | Two-sided paired Wilcoxon signed-rank tests, Holm–Bonferroni familywise corrections, matched-pairs rank-biserial effect sizes, and pooled/cell aggregation (SM Sec. S6, Table S6) |
| `data/dominicks_matrices.npz` | Derived numerical cross-elasticity and margin matrices for four Kilts Dominick's categories (Beer, Canned Soup, Orange Juice, Tuna) and Beer scaling slices $`M \in \{50, 75, 100\}`$ (zero raw POS records) |
| `data/runs/` | Six JSON benchmark suites reproducing every table and figure; hardware, versions, and schedules documented in `data/runs/MACHINE.md` |
| `experiments/prepare_pos_matrices.py` | Rebuilds `data/dominicks_matrices.npz` and `data/runs/pos_datasets.json` from locally downloaded public POS source files |
| `experiments/run_benchmarks.py` | End-to-end benchmark CLI executing fresh simulation suites into a target `--out-dir` (`--suite encodings\|noisefloor\|barriers\|admm\|embedding\|qaoa\|all`, `--quick`, `--seed`) |
| `experiments/checks/analytical_identities.py` | Numerical verification of all Main Text Eqs. (1)–(10) and Supplemental Material Eqs. (S1)–(S19) theorems, bounds, symmetries, and circuit identities |
| `experiments/tables/`, `experiments/figures/` | Read-only scripts reproducing Tables I–II, Tables S1–S6, Figs. 1–9, and Figs. S1–S3 (26 standalone vector PDFs in `experiments/figures/out/`) from `data/runs/` |

## Reproducing the paper

Every table and figure script reads only `data/runs/` (plus `qprice_compile` for deterministic schematic/topology layouts) and runs in seconds. Figure scripts write standalone APS vector PDF subpanels (`fig01_compilation_physics.pdf` through `figS3b_heavyhex_m3_vs_m4.pdf`, 26 PDFs in total) into `experiments/figures/out/`.

| Paper item | Section | Shipped suite (`data/runs/`) | Reproduction command (`python -I ...`) |
|---|---|---|---|
| Analytical identities & bounds | Main Eqs. (1)–(10); SM Eqs. (S1)–(S19) | — | `python -I experiments/checks/analytical_identities.py` |
| Table I | Sec. III | `dominicks_l20_cells.json` | `python -I experiments/tables/table01_encodings.py` |
| Table II | Sec. V | `admm_embedding.json` | `python -I experiments/tables/table02_admm.py` |
| Table S1 | SM Sec. S2 | `pos_datasets.json` | `python -I experiments/tables/tableS1_datasets.py` |
| Table S2 | SM Sec. S3 | `dominicks_l20_cells.json`, `walsh_encodings.json`, `noisefloor_barriers.json` | `python -I experiments/tables/tableS2_encodings.py` |
| Table S3 | SM Sec. S4 | `admm_embedding.json` | `python -I experiments/tables/tableS3_admm_ext.py` |
| Table S4 | SM Sec. S5 | `qaoa_heavyhex.json` | `python -I experiments/tables/tableS4_qaoa_fraclp.py` |
| Table S5 | SM Sec. S6 | `MACHINE.md` / runtime registry | `python -I experiments/tables/tableS5_schedules.py` |
| Table S6 | SM Sec. S6 | `dominicks_l20_cells.json`, `walsh_encodings.json`, `noisefloor_barriers.json`, `admm_embedding.json`, `qaoa_heavyhex.json` | `python -I experiments/tables/tableS6_holm_registry.py` |
| Fig. 1 (1 panel) | Sec. II | — | `python -I experiments/figures/fig01_compilation_physics.py` |
| Fig. 2 (3 panels) | Sec. III | `walsh_encodings.json`, `dominicks_l20_cells.json` | `python -I experiments/figures/fig02_walsh_compression.py` |
| Fig. 3 (2 panels) | Sec. IV | `noisefloor_barriers.json` | `python -I experiments/figures/fig03_noisefloor.py` |
| Fig. 4 (2 panels) | Sec. IV | `noisefloor_barriers.json` | `python -I experiments/figures/fig04_barriers_spectrum.py` |
| Fig. 5 (2 panels) | Sec. V | `admm_embedding.json` | `python -I experiments/figures/fig05_pegasus_admm.py` |
| Fig. 6 (2 panels) | Sec. V | `admm_embedding.json` | `python -I experiments/figures/fig06_admm_chainbreak.py` |
| Fig. 7 (3 panels) | Sec. VI | `qaoa_heavyhex.json` | `python -I experiments/figures/fig07_dwxy.py` |
| Fig. 8 (3 panels) | Sec. VI | `qaoa_heavyhex.json` | `python -I experiments/figures/fig08_heavyhex.py` |
| Fig. 9 (2 panels) | Sec. VI | `qaoa_heavyhex.json` | `python -I experiments/figures/fig09_fraclp_dc.py` |
| Figs. S1–S3 (6 panels) | SM Secs. S3 & S5 | `walsh_encodings.json`, `noisefloor_barriers.json`, `qaoa_heavyhex.json` | `python -I experiments/figures/figS1_to_S3_supplement.py` |

To run a fast end-to-end smoke check or fresh full benchmark sweeps into a separate output directory (leaving the shipped archival paper aggregates in `data/runs/` untouched), or to rebuild `data/dominicks_matrices.npz` and `data/runs/pos_datasets.json` from locally downloaded raw POS files (see `THIRD_PARTY.md`):

```bash
python -I experiments/run_benchmarks.py --suite all --quick --out-dir /tmp/qprice_smoke
python -I experiments/run_benchmarks.py --suite all --out-dir /tmp/qprice_runs
python -I experiments/prepare_pos_matrices.py --raw-dir /path/to/raw_pos_data
```

## Citing

Please cite the accompanying paper:

> P. Chuklanov, "Hardware-Aware Quantum Compilation for Mixed-Sign Multilevel Retail Pricing," 2026.

For the software and derived data package itself, cite `quantum_pricing_compilation` 1.0.0 (2026), [doi:10.5281/zenodo.24970560](https://doi.org/10.5281/zenodo.24970560) (version 1.0.0) or [doi:10.5281/zenodo.24970559](https://doi.org/10.5281/zenodo.24970559) (all versions). Machine-readable citation metadata is provided in `CITATION.cff` and `.zenodo.json`.

## License

Source code is licensed under `MIT` (`LICENSE`). Derived numerical POS matrices and benchmark run outputs under `data/` are licensed under `CC BY-NC 4.0` (`data/LICENSE`). Upstream POS dataset terms and third-party Python package licenses are documented in `THIRD_PARTY.md`.
