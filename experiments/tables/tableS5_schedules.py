"""Table S5: Simulation schedules, noise parameters, wall-clock budgets, and
verified software versions for all benchmarks in the Main Text and Supplemental
Material (Supplemental Material Sec. S6.1, Table S5).

Usage:
    python -I experiments/tables/tableS5_schedules.py [--latex]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.tables.common import (
    load_run_json,
    parse_latex_flag,
    print_aligned_table,
)


def _shipped_env_versions() -> dict[str, str]:
    text = (_REPO_ROOT / "data" / "runs" / "MACHINE.md").read_text(encoding="utf-8")
    versions: dict[str, str] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        pkg_cell, ver_cell = cells[1], cells[2]
        ver_tokens = re.findall(r"`([^`]+)`", ver_cell)
        if "Python" in pkg_cell and len(ver_tokens) == 3:
            versions["python"], versions["numpy"], versions["scipy"] = ver_tokens
        elif "dwave-neal" in pkg_cell and ver_tokens:
            versions["dwave-neal"] = ver_tokens[0]
        elif "minorminer" in pkg_cell and len(ver_tokens) == 2:
            versions["minorminer"], versions["dwave-networkx"] = ver_tokens
        elif "qiskit" in pkg_cell and ver_tokens:
            versions["qiskit"] = ver_tokens[0]
        elif "highspy" in pkg_cell and ver_tokens:
            versions["highspy"] = ver_tokens[0]
    return versions


def _verify_run_metadata() -> dict[str, int | float]:
    dom = load_run_json("dominicks_l20_cells.json")
    walsh = load_run_json("walsh_encodings.json")
    nf = load_run_json("noisefloor_barriers.json")
    admm = load_run_json("admm_embedding.json")
    qaoa = load_run_json("qaoa_heavyhex.json")

    return {
        "dom_seeds": int(dom["meta"]["seeds_per_cell"]),
        "nonunif_cases": int(walsh["nonuniform_pos_ladders"]["summary"]["n_cases"]),
        "nf_regimes": int(nf["meta"]["noisefloor_n_regimes_per_encoding"]),
        "spec_n": int(nf["spectral_barriers"]["slack_budget_n13_b7"]["n_instances"]),
        "admm_2s": int(admm["tournament_2s_n100"]["n_instances"]),
        "admm_5s": int(admm["tournament_5s_n60"]["n_instances"]),
        "admm_ctrl": int(admm["noiseless_control_2s_n30"]["n_instances"]),
        "cliff_trials": int(admm["embedding_cliff"]["n_trials"]),
        "cliff_timeout": int(round(admm["embedding_cliff"]["timeout_s"])),
        "cb_n": int(admm["chain_break_decoder_sweep"]["n_instances"]),
        "hh_m3": int(qaoa["heavy_hex_m3_n30"]["n_instances"]),
        "hh_m4": int(qaoa["heavy_hex_m4_readout_zne_n12"]["n_instances"]),
        "flp_m3": int(qaoa["fractional_lp_m3_n30"]["ensemble"]["n_instances"]),
        "flp_m4": int(qaoa["fractional_lp_m4_n15"]["n_instances"]),
    }


def main() -> None:
    latex = parse_latex_flag()
    meta = _verify_run_metadata()

    env = _shipped_env_versions()
    py_ver = env["python"]
    v_np = env["numpy"]
    v_sp = env["scipy"]
    v_neal = env["dwave-neal"]
    v_mm = env["minorminer"]
    v_dnx = env["dwave-networkx"]
    v_qk = env["qiskit"]
    v_hi = env["highspy"]

    if latex:
        panel_a_rows = [
            [r"Dominick's $L=20$ ($K \in \{3,5,7,8\}$)", r"\texttt{dwave-neal} (geom.)", r"$16\times 250$ reads$\times$sweeps", r"$L=20$, $\sigma_h=0.05$, $\sigma_J=0.02$", f"${meta['dom_seeds']}$/cell"],
            [f"Nonuniform POS (${meta['nonunif_cases']}$ grids)", r"\texttt{dwave-neal} (geom.)", r"$16\times 900$ reads$\times$sweeps", r"$L=20$, $\sigma_h=0.05$, $\sigma_J=0.02$", f"${meta['nonunif_cases']}$ grids"],
            [r"Adaptive Mixed ($M \le 64$)", r"\texttt{dwave-neal} + $P_{16}/Z_{15}$", r"$48\times 500$ reads$\times$sweeps", r"$L=20$, $\alpha_F=1.0$", "$180$"],
            [f"${meta['nf_regimes']}$-regime noise-floor", r"\texttt{dwave-neal} (geom.)", r"$14\times 600$ reads$\times$sweeps", r"$L \in \{10,20,40\}$, $3$ $(\sigma_h,\sigma_J)$", f"${meta['nf_regimes']}$ cells"],
            ["Metropolis spectroscopy", r"\texttt{SciPy} \texttt{eigsh}", r"Exact $2^N$ matrix $S_{\beta_{\mathrm{obj}}}$", r"Exact ($\beta_{\mathrm{obj}}$ sweep)", f"${meta['spec_n']}$/reg."],
            ["Two-block ADMM tournament", r"\texttt{dwave-neal} + LP dual", r"$t \in \{2.0,5.0\}\text{ s}$ (preproc.\ ded.)", "$L=20$ and noiseless", f"${meta['admm_2s']}/{meta['admm_5s']}/{meta['admm_ctrl']}$"],
            [r"Embedding cliff ($P_{16}/Z_{15}$)", r"\texttt{minorminer} / \texttt{busclique}", f"${meta['cliff_trials']}$ trials, ${meta['cliff_timeout']}\\text{{ s}}$ timeout", r"$d \in \{0.08,0.12\}$, $\alpha_F \in [0.5,2.0]$", f"${meta['cb_n']}$/config."],
            [r"Heavy-Hex QAOA \& ZNE", r"\texttt{Qiskit} SABRE + MC", r"$1{\times}/3{\times}$ fold ($n_{\mathrm{traj}}=400/120$)", r"2q-CX, $p_{2q}\in[1,5]{\times}10^{-3}$, $p_{\mathrm{ro}}=0.015$", f"${meta['hh_m3']}/{meta['hh_m4']}$"],
            [r"Fractional-LP ($M \in \{3,4\}$)", "Exact statevector", r"$p \in \{1,2\}$, $\varepsilon=0.25$, $N_{\mathrm{shots}}=64/256$", r"Noiseless (+ $p_{2q}$ for DC)", f"${meta['flp_m3']}/{meta['flp_m4']}$"],
        ]
        panel_b_rows = [
            ["Runtime", "Python / NumPy / SciPy", f"\\texttt{{{py_ver}}} / \\texttt{{{v_np}}} / \\texttt{{{v_sp}}}", r"Linear algebra, \texttt{eigsh}, Wilcoxon--Holm", r"\cite{wilcoxon1945signedrank,holm1979bonferroni}"],
            [r"Sim.\ annealing", r"\texttt{dwave-neal}", f"\\texttt{{{v_neal}}}", "Single-threaded C++ SA", r"\cite{kirkpatrick1983annealing}"],
            ["Embedding", r"\texttt{minorminer} / \texttt{dwave-nx}", f"\\texttt{{{v_mm}}} / \\texttt{{{v_dnx}}}", r"$P_{16}/Z_{15}$ graphs, \texttt{busclique}", r"\cite{cai2014minorminer,boothby2016busclique}"],
            ["Gate routing", r"\texttt{qiskit}", f"\\texttt{{{v_qk}}}", r"SABRE routing on $57$-qubit Heavy-Hex", r"\cite{li2019sabre,chamberland2020heavyhex}"],
            ["Exact MILP", r"\texttt{highspy} (\texttt{HiGHS})", f"\\texttt{{{v_hi}}}", "Exact ground-truth reference", r"\cite{huangfu2018highs}"],
        ]
        print("% Panel A: Annealing schedules, wall-clock budgets, and simulation protocols")
        for row in panel_a_rows:
            print(" & ".join(row) + r" \\")
        print(r"\midrule")
        print("% Panel B: Reproducible software environment (verified package versions)")
        for row in panel_b_rows:
            print(" & ".join(row) + r" \\")
    else:
        panel_a_rows = [
            ["Dominick's L=20 (K in {3,5,7,8})", "dwave-neal (geom.)", "16 x 250 reads x sweeps", "L=20, sigma_h=0.05, sigma_J=0.02", f"{meta['dom_seeds']}/cell"],
            [f"Nonuniform POS ({meta['nonunif_cases']} grids)", "dwave-neal (geom.)", "16 x 900 reads x sweeps", "L=20, sigma_h=0.05, sigma_J=0.02", f"{meta['nonunif_cases']} grids"],
            ["Adaptive Mixed (M <= 64)", "dwave-neal + P_16/Z_15", "48 x 500 reads x sweeps", "L=20, alpha_F=1.0", "180"],
            [f"{meta['nf_regimes']}-regime noise-floor", "dwave-neal (geom.)", "14 x 600 reads x sweeps", "L in {10,20,40}, 3 (sigma_h, sigma_J)", f"{meta['nf_regimes']} cells"],
            ["Metropolis spectroscopy", "SciPy eigsh", "Exact 2^N matrix S_{beta_obj}", "Exact (beta_obj sweep)", f"{meta['spec_n']}/reg."],
            ["Two-block ADMM tournament", "dwave-neal + LP dual", "t in {2.0, 5.0} s (preproc. ded.)", "L=20 and noiseless", f"{meta['admm_2s']}/{meta['admm_5s']}/{meta['admm_ctrl']}"],
            ["Embedding cliff (P_16/Z_15)", "minorminer / busclique", f"{meta['cliff_trials']} trials, {meta['cliff_timeout']} s timeout", "d in {0.08, 0.12}, alpha_F in [0.5, 2.0]", f"{meta['cb_n']}/config."],
            ["Heavy-Hex QAOA & ZNE", "Qiskit SABRE + MC", "1x/3x fold (n_traj=400/120)", "2q-CX, p_2q in [1,5]e-3, p_ro=0.015", f"{meta['hh_m3']}/{meta['hh_m4']}"],
            ["Fractional-LP (M in {3,4})", "Exact statevector", "p in {1,2}, eps=0.25, N_shots=64/256", "Noiseless (+ p_2q for DC)", f"{meta['flp_m3']}/{meta['flp_m4']}"],
        ]
        panel_b_rows = [
            ["Runtime", "Python / NumPy / SciPy", f"{py_ver} / {v_np} / {v_sp}", "Linear algebra, eigsh, Wilcoxon-Holm"],
            ["Sim. annealing", "dwave-neal", v_neal, "Single-threaded C++ SA"],
            ["Embedding", "minorminer / dwave-nx", f"{v_mm} / {v_dnx}", "P_16/Z_15 graphs, busclique"],
            ["Gate routing", "qiskit", v_qk, "SABRE routing on 57-qubit Heavy-Hex"],
            ["Exact MILP", "highspy (HiGHS)", v_hi, "Exact ground-truth reference"],
        ]
        print("Panel A: Annealing schedules, wall-clock budgets, and simulation protocols")
        print_aligned_table(
            ["Benchmark", "Sampler / Backend", "Schedule / Budget", "Noise model", "Runs"],
            panel_a_rows,
            align=["<", "<", "<", "<", ">"],
        )
        print()
        print("Panel B: Reproducible software environment (verified package versions)")
        print_aligned_table(
            ["Component", "Package", "Version", "Role"],
            panel_b_rows,
            align=["<", "<", "<", "<"],
        )


if __name__ == "__main__":
    main()
