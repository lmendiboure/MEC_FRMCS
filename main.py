# rail_eval/main.py
# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

from .config import (
    OUT_DIR, AGG_CSV_DIR, AGG_FIG_DIR, DENSITIES, SPEEDS, POLICIES,
    R_REPEATS, SEED0, BOOTSTRAP_B, PARETO_K_VALUES
)
from .sim import run_scenario
from .viz import (
    plot_ts, plot_box, plot_cdf,
    plot_cpu_ram, plot_servers_on_ts,
    plot_energy_breakdown, plot_cpu_breakdown,
    plot_energy_index_with_ci, plot_violin_e_per_ho,
    plot_pareto_prop, plot_cpu_ram_use_vs_demand,
    plot_powered_capacity_and_efficiency,
    plot_context_split, plot_context_cumulative,
    plot_utilization_use_violin, plot_servers_on_hist,
    plot_e_static_per_cap
)

def set_seed(s): 
    np.random.seed(s); random.seed(s)

def ci95_bootstrap(arr, B=1000):
    a = np.asarray(arr, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0: 
        return (np.nan, np.nan)
    idx = np.random.randint(0, a.size, size=(B, a.size))
    means = a[idx].mean(axis=1)
    return (np.percentile(means, 2.5), np.percentile(means, 97.5))

def run_prop_with_k(d, v, scen_csv_dir, k_mult, seed):
    # NOTE: on ne passe plus k_sleep_override ici (contrôleur actuel fixe K),
    # garde la structure si tu souhaites le réactiver plus tard.
    res = run_scenario("PROP", d, v, scen_csv_dir)
    df = res["df"]
    return df["E_total"].mean(), df["servers_on"].mean()

def _ensure_dir(d):
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)

def main():
    _ensure_dir(AGG_CSV_DIR); _ensure_dir(AGG_FIG_DIR)
    all_rows = []

    # =========================
    #  Boucle scénarios
    # =========================
    for d in DENSITIES:
        for v in SPEEDS:
            scenario_tag = f"d{d}_v{v}"
            scen_dir = os.path.join(OUT_DIR, scenario_tag)
            scen_csv_dir = os.path.join(scen_dir, "csv")
            scen_fig_dir = os.path.join(scen_dir, "figs")
            _ensure_dir(scen_csv_dir); _ensure_dir(scen_fig_dir)

            print(f"[RUN] scenario {scenario_tag} with {R_REPEATS} repeats")
            per_pol_concat = {p: [] for p in POLICIES}
            dbg_frames = []

            # -------- multi-runs --------
            for r in range(R_REPEATS):
                set_seed(SEED0 + r)
                for pol in POLICIES:
                    res = run_scenario(pol, d, v, scen_csv_dir)
                    df, df_dbg = res["df"], res["df_dbg"]
                    per_pol_concat[pol].append(df)
                    dbg_frames.append(df_dbg)

            # concat per policy over repeats
            per_pol_mean = {p: pd.concat(per_pol_concat[p], ignore_index=True) for p in POLICIES}

            # write scenario CSVs (aggregated over repeats)
            for p in POLICIES:
                per_pol_mean[p].to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_{p}.csv"), index=False)

            # ALL (concat policies)
            df_scn = pd.concat([per_pol_mean[p] for p in POLICIES], ignore_index=True)
            df_scn.to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_ALL.csv"), index=False)

            # -------- figures par scénario --------
            plot_ts(df_scn, scenario_tag, scen_fig_dir)
            plot_box(df_scn, scenario_tag, scen_fig_dir)                  # énergie (box)
            plot_cdf(df_scn, scenario_tag, scen_fig_dir)                  # CDF énergie

            plot_cpu_ram(df_scn, scenario_tag, scen_fig_dir)              # USE
            plot_cpu_ram_use_vs_demand(df_scn, scenario_tag, scen_fig_dir)# USE vs DEMAND

            plot_servers_on_ts(df_scn, scenario_tag, scen_fig_dir)
            plot_servers_on_hist(df_scn, scenario_tag, scen_fig_dir)

            plot_energy_breakdown(df_scn, scenario_tag, scen_fig_dir)
            plot_cpu_breakdown(df_scn, scenario_tag, scen_fig_dir)

            plot_powered_capacity_and_efficiency(df_scn, scenario_tag, scen_fig_dir)
            plot_utilization_use_violin(df_scn, scenario_tag, scen_fig_dir)
            plot_e_static_per_cap(df_scn, scenario_tag, scen_fig_dir)

            plot_context_split(df_scn, scenario_tag, scen_fig_dir)
            plot_context_cumulative(df_scn, scenario_tag, scen_fig_dir)

            plot_energy_index_with_ci(df_scn, baseline="BL2",
                                      scenario_tag=scenario_tag, scen_fig_dir=scen_fig_dir,
                                      B=BOOTSTRAP_B)

            # E per HO
            df_dbg_all = pd.concat(dbg_frames, ignore_index=True)
            df_ho = df_dbg_all.groupby(["policy","slot"])["handovers"].sum().reset_index()
            df_plus = df_scn.merge(df_ho, on=["policy","slot"], how="left").fillna(0)
            df_plus["E_per_CPU"] = df_plus["E_total"] / df_plus["CPU"].clip(lower=1e-9)
            df_plus["E_per_HO"]  = df_plus["E_total"] / df_plus["handovers"].clip(lower=1)
            df_plus.to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_ALL_plus.csv"), index=False)
            plot_violin_e_per_ho(df_plus, scenario_tag, scen_fig_dir)

            # -------- résumé pour agrégation --------
            for pol in POLICIES:
                dfp = per_pol_mean[pol]
                e_vals = dfp["E_total"].values
                lo, hi = ci95_bootstrap(e_vals, B=BOOTSTRAP_B)
                all_rows.append({
                    "scenario": scenario_tag, "policy": pol, "density": d, "speed_kmh": v,
                    "E_mean": e_vals.mean(), "E_mean_lo": lo, "E_mean_hi": hi,
                    "E_p95": np.percentile(e_vals, 95),
                    "E_ctx_mean": dfp["E_ctx"].mean(),
                    "CPU_mean": dfp["CPU"].mean(), "RAM_mean": dfp["RAM"].mean(),
                    "CPU_demand_mean": dfp["CPU_demand"].mean(), "RAM_demand_mean": dfp["RAM_demand"].mean(),
                    "CPU_run_mean": dfp["CPU_run"].mean(), "CPU_dup_mean": dfp["CPU_dup"].mean(),
                    "RAM_run_mean": dfp["RAM_run"].mean(), "RAM_dup_mean": dfp["RAM_dup"].mean(),
                    "SrvOn_mean": dfp["servers_on"].mean()
                })

            # -------- Pareto PROP (optionnel) --------
            # pareto_pts = []
            # for k_mult in PARETO_K_VALUES:
            #     set_seed(SEED0 + 999 + k_mult)
            #     e_mean, s_mean = run_prop_with_k(d, v, scen_csv_dir, k_mult, SEED0 + 999 + k_mult)
            #     pareto_pts.append((k_mult, e_mean, s_mean))
            # plot_pareto_prop(pareto_pts, scenario_tag, scen_fig_dir)

    # =========================
    #  Agrégations globales
    # =========================
    df_sum = pd.DataFrame(all_rows)
    _ensure_dir(AGG_CSV_DIR)
    df_sum.to_csv(os.path.join(AGG_CSV_DIR, "metrics_summary.csv"), index=False)

    # Charger tous les _ALL.csv (per-slot, toutes politiques & scénarios)
    df_all = []
    for scen in sorted(os.listdir(OUT_DIR)):
        scen_csv_dir = os.path.join(OUT_DIR, scen, "csv")
        if os.path.isdir(scen_csv_dir):
            p = os.path.join(scen_csv_dir, f"{scen}_ALL.csv")
            if os.path.exists(p):
                try:
                    df_all.append(pd.read_csv(p))
                except Exception:
                    pass
    df_all = pd.concat(df_all, ignore_index=True) if df_all else None

    # Figures globales à partir de df_all (quand dispo)
    if df_all is not None and not df_all.empty:
        # CDF & Box énergie agrégés
        plot_cdf(df_all, "AGG", AGG_FIG_DIR)
        plot_box(df_all, "AGG", AGG_FIG_DIR)

        # CPU/RAM USE global
        plot_cpu_ram(df_all, "AGG", AGG_FIG_DIR)

        # Energy index vs BL2 global
        plot_energy_index_with_ci(df_all, baseline="BL2", scenario_tag="AGG",
                                  scen_fig_dir=AGG_FIG_DIR, B=BOOTSTRAP_B)

    # Pivots + barres groupées E_mean
    if not df_sum.empty:
        pivot_mean = df_sum.pivot_table(index=["density","speed_kmh"], columns="policy", values="E_mean")
        pivot_p95  = df_sum.pivot_table(index=["density","speed_kmh"], columns="policy", values="E_p95")
        pivot_srv  = df_sum.pivot_table(index=["density","speed_kmh"], columns="policy", values="SrvOn_mean")
        pivot_mean.to_csv(os.path.join(AGG_CSV_DIR, "AGG_pivot_Emean.csv"))
        pivot_p95.to_csv(os.path.join(AGG_CSV_DIR, "AGG_pivot_Ep95.csv"))
        pivot_srv.to_csv(os.path.join(AGG_CSV_DIR, "AGG_pivot_SrvOn.csv"))

        # Barres groupées E_mean par policy, facette densité
        densities = sorted(df_sum["density"].unique())
        speeds = sorted(df_sum["speed_kmh"].unique())
        policies = sorted(df_sum["policy"].unique())
        for dd in densities:
            subset = df_sum[df_sum["density"] == dd]
            plt.figure()
            x = np.arange(len(speeds)); w = 0.18
            for pi, pol in enumerate(policies):
                vals = []
                for vv in speeds:
                    ssel = subset[(subset["policy"] == pol) & (subset["speed_kmh"] == vv)]["E_mean"]
                    vals.append(ssel.mean() if not ssel.empty else np.nan)
                plt.bar(x + (pi - len(policies)/2)*w + w/2, vals, width=w, label=pol)
            plt.xticks(x, speeds); plt.xlabel("Speed [km/h]"); plt.ylabel("E_mean [J/slot]")
            plt.title(f"E_mean vs speed — density={dd}")
            plt.legend()
            plt.savefig(os.path.join(AGG_FIG_DIR, f"AGG_bar_Emean_d{dd}.png"), bbox_inches="tight")
            plt.close()

        # CPU/RAM mean bars par densité (globales)
        for dd in densities:
            subset = df_sum[df_sum["density"] == dd]
            plt.figure()
            x = np.arange(len(speeds)); w = 0.18
            for metric, title, fname in [
                ("CPU_mean", "CPU mean per slot — grouped by speed", f"AGG_bar_CPU_d{dd}.png"),
                ("RAM_mean", "RAM mean per slot — grouped by speed", f"AGG_bar_RAM_d{dd}.png"),
            ]:
                for pi, pol in enumerate(policies):
                    vals = []
                    for vv in speeds:
                        ssel = subset[(subset["policy"] == pol) & (subset["speed_kmh"] == vv)][metric]
                        vals.append(ssel.mean() if not ssel.empty else np.nan)
                    plt.bar(x + (pi - len(policies)/2)*w + w/2, vals, width=w, label=pol if metric=="CPU_mean" else None)
                plt.xticks(x, speeds); plt.xlabel("Speed [km/h]"); plt.ylabel(metric)
                plt.title(f"{title} — density={dd}")
                if metric == "CPU_mean":
                    plt.legend()
                plt.savefig(os.path.join(AGG_FIG_DIR, fname), bbox_inches="tight")
                plt.clf()
            plt.close()

    print(f"\nDone.\nPer-scenario: {OUT_DIR}/<scenario>/(csv|figs)\nAggregates:  {AGG_FIG_DIR}\n")

if __name__ == "__main__":
    main()

