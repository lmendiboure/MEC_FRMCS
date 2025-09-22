# rail_eval/viz.py
# -*- coding: utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt

# ---------- Helpers ----------

def _safe_mean(arr):
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        return 0.0
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else 0.0

def _ensure_dir(d):
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)

# ---------- Time series (mean ± 95% CI) ----------

def plot_ts(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        m = df_scn[df_scn["policy"] == pol]
        grp = m.groupby("slot")["E_total"]
        mean = grp.mean()
        std = grp.std(ddof=1).fillna(0.0)
        n = grp.count().clip(lower=1)
        x = mean.index.values
        mean_v = mean.values
        ci = 1.96 * (std.values / np.sqrt(n.values))
        lo = mean_v - ci
        hi = mean_v + ci
        plt.plot(x, mean_v, label=pol)
        plt.fill_between(x, lo, hi, alpha=0.15)
    plt.xlabel("Slot"); plt.ylabel("Energy per slot [J]")
    plt.title(f"Energy time series (mean±95% CI) — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_ts_energy.png"), bbox_inches="tight")
    plt.close()

# ---------- CDF ----------

def plot_cdf(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        vals = np.asarray(df_scn[df_scn["policy"] == pol]["E_total"].values, dtype=float)
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            continue
        vals.sort()
        y = np.linspace(0, 1, vals.size)
        plt.plot(vals, y, label=pol)
    plt.xlabel("Energy per slot [J]"); plt.ylabel("CDF")
    plt.title(f"CDF of energy — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_cdf_energy.png"), bbox_inches="tight")
    plt.close()

# ---------- Boxplots énergie (par solution) ----------

def plot_box(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    data = [df_scn[df_scn["policy"] == p]["E_total"].values for p in policies]
    plt.figure()
    plt.boxplot(data, labels=policies, showfliers=False)
    plt.ylabel("Energy per slot [J]")
    plt.title(f"Energy distribution — {scenario_tag}")
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_box_energy.png"), bbox_inches="tight")
    plt.close()

# ---------- Duplication / Contexte hists ----------

def plot_dup_hist(dup_map, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    plotted = False
    for pol, arrays in dup_map.items():
        arr = np.asarray(arrays, dtype=float)
        if arr.size > 0:
            plt.hist(arr, bins=20, histtype="step", label=pol, density=True)
            plotted = True
    if not plotted:
        plt.close(); return
    plt.xlabel("Duplication window [s]")
    plt.ylabel("Density")
    plt.title(f"Duplication durations — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_hist_dup.png"), bbox_inches="tight")
    plt.close()

def plot_ctx_hist(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    drawn = False
    for pol in sorted(df_scn["policy"].unique()):
        vals = np.asarray(df_scn[df_scn["policy"] == pol]["E_ctx"].values, dtype=float)
        if np.nansum(vals) > 0:
            plt.hist(vals[~np.isnan(vals)], bins=30, histtype="step", label=pol, density=True)
            drawn = True
    if not drawn:
        plt.close(); return
    plt.xlabel("Context energy per slot [J]")
    plt.ylabel("Density")
    plt.title(f"Migration/Dup context energy — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_hist_ctx.png"), bbox_inches="tight")
    plt.close()

# ---------- CPU/RAM & dérivés ----------

def plot_cpu_ram(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    cpu = [df_scn[df_scn["policy"] == p]["CPU"].mean() for p in policies]
    ram = [df_scn[df_scn["policy"] == p]["RAM"].mean() for p in policies]
    x = np.arange(len(policies)); w = 0.35
    plt.figure()
    plt.bar(x - w/2, cpu, width=w, label="CPU use")
    plt.bar(x + w/2, ram, width=w, label="RAM use")
    plt.xticks(x, policies); plt.ylabel("Average per slot")
    plt.title(f"Average CPU/RAM (USE) — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_bar_cpuram.png"), bbox_inches="tight")
    plt.close()

def plot_cpu_ram_use_vs_demand(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    cpu_use = [df_scn[df_scn["policy"] == p]["CPU"].mean() for p in policies]
    cpu_dem = [df_scn[df_scn["policy"] == p]["CPU_demand"].mean() for p in policies]
    ram_use = [df_scn[df_scn["policy"] == p]["RAM"].mean() for p in policies]
    ram_dem = [df_scn[df_scn["policy"] == p]["RAM_demand"].mean() for p in policies]
    x = np.arange(len(policies)); w = 0.2
    plt.figure()
    plt.bar(x - w,   cpu_use, width=w, label="CPU USE")
    plt.bar(x,       cpu_dem, width=w, label="CPU DEMAND")
    plt.bar(x + w,   ram_use, width=w, label="RAM USE")
    plt.bar(x + 2*w, ram_dem, width=w, label="RAM DEMAND")
    plt.xticks(x, policies); plt.ylabel("Average per slot")
    plt.title(f"USE vs DEMAND — {scenario_tag}"); plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_bar_use_vs_demand.png"), bbox_inches="tight")
    plt.close()

def plot_cpu_breakdown(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    cpu_run = np.array([df_scn[df_scn["policy"] == p]["CPU_run"].mean() for p in policies])
    cpu_dup = np.array([df_scn[df_scn["policy"] == p]["CPU_dup"].mean() for p in policies])
    tot = np.clip(cpu_run + cpu_dup, 1e-9, None)
    perc_dup = 100.0 * cpu_dup / tot
    x = np.arange(len(policies)); w = 0.6
    plt.figure()
    plt.bar(x, cpu_run, width=w, label="CPU_run")
    plt.bar(x, cpu_dup, width=w, bottom=cpu_run, label="CPU_dup")
    for i, (ru, du, pc) in enumerate(zip(cpu_run, cpu_dup, perc_dup)):
        y = ru + du
        plt.text(i, y * 1.01, f"{pc:.1f}% dup", ha="center", va="bottom", fontsize=9)
    plt.xticks(x, policies); plt.ylabel("Mean CPU per slot (DEMAND)")
    plt.title(f"CPU breakdown (run/dup) — {scenario_tag}")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_stack_cpu.png"), bbox_inches="tight")
    plt.close()

# ---------- Serveurs ON ----------

def plot_servers_on_ts(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        grp = df_scn[df_scn["policy"] == pol].groupby("slot")["servers_on"]
        plt.plot(grp.mean().index.values, grp.mean().values, label=pol)
    plt.xlabel("Slot"); plt.ylabel("Servers ON")
    plt.title(f"Servers ON per slot — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_ts_serverson.png"), bbox_inches="tight")
    plt.close()

def plot_servers_on_hist(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    for p in sorted(df_scn["policy"].unique()):
        vals = df_scn[df_scn["policy"] == p]["servers_on"].values
        plt.hist(vals, bins=30, histtype="step", density=True, label=p)
    plt.xlabel("Servers ON"); plt.ylabel("Density")
    plt.title(f"Servers ON histogram — {scenario_tag}")
    plt.legend()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_hist_serverson.png"), bbox_inches="tight")
    plt.close()

# ---------- BS occupancy heatmap ----------

def plot_bs_heatmap(occ, scenario_tag, scen_fig_dir, pol_tag="ALL"):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    plt.imshow(np.asarray(occ).T, aspect="auto", origin="lower")
    plt.xlabel("Slot"); plt.ylabel("BS index")
    plt.title(f"BS occupancy — {scenario_tag} — {pol_tag}")
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_heatmap_bs_{pol_tag}.png"), bbox_inches="tight")
    plt.close()

# ---------- Énergie breakdown & index ----------

def plot_energy_breakdown(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    E = []
    for p in policies:
        m = df_scn[df_scn["policy"] == p]
        E.append((m["E_static"].mean(), m["E_dyn"].mean(), m["E_ctx"].mean()))
    E = np.array(E); x = np.arange(len(policies)); w = 0.6
    plt.figure()
    plt.bar(x, E[:, 0], width=w, label="E_static")
    plt.bar(x, E[:, 1], width=w, bottom=E[:, 0], label="E_dyn")
    plt.bar(x, E[:, 2], width=w, bottom=E[:, 0] + E[:, 1], label="E_ctx")
    plt.xticks(x, policies); plt.ylabel("Mean energy per slot [J]")
    plt.title(f"Energy breakdown — {scenario_tag}")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_stack_energy.png"), bbox_inches="tight")
    plt.close()

def plot_energy_index_with_ci(df_scn, baseline, scenario_tag, scen_fig_dir, B=1000):
    _ensure_dir(scen_fig_dir)
    base_vals = df_scn[df_scn["policy"] == baseline]["E_total"].values
    base_vals = base_vals[~np.isnan(base_vals)]
    base_mean = base_vals.mean() if base_vals.size else np.nan
    policies = sorted(df_scn["policy"].unique())
    idx_vals, lo_err, hi_err = [], [], []
    for p in policies:
        vals = df_scn[df_scn["policy"] == p]["E_total"].values
        vals = vals[~np.isnan(vals)]
        if not vals.size or not base_vals.size or not np.isfinite(base_mean) or base_mean <= 0:
            idx_vals.append(np.nan); lo_err.append(0); hi_err.append(0); continue
        m = vals.mean() / base_mean
        bs = []
        for _ in range(B):
            s1 = np.random.choice(vals, size=len(vals), replace=True)
            s0 = np.random.choice(base_vals, size=len(base_vals), replace=True)
            mean0 = s0.mean()
            bs.append((s1.mean() / mean0) if mean0 > 0 else np.nan)
        lo_ci, hi_ci = np.nanpercentile(bs, [2.5, 97.5])
        idx_vals.append(m); lo_err.append(m - lo_ci); hi_err.append(hi_ci - m)
    x = np.arange(len(policies))
    plt.figure()
    plt.errorbar(x, idx_vals, yerr=[lo_err, hi_err], fmt='o', capsize=5)
    plt.axhline(1.0, linestyle='--')
    plt.xticks(x, policies); plt.ylabel(f'Energy index vs {baseline}')
    plt.title(f'Normalized energy (mean±95% CI) — {scenario_tag}')
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_energy_index_{baseline}.png"), bbox_inches="tight")
    plt.close()

# ---------- E per HO ----------

def plot_violin_e_per_ho(df_plus, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    data = [df_plus[df_plus["policy"] == p]["E_per_HO"].values for p in sorted(df_plus["policy"].unique())]
    if not any(len(d) for d in data):
        plt.close(); return
    plt.violinplot(data, showmeans=True)
    plt.xticks(np.arange(1, len(data) + 1), sorted(df_plus["policy"].unique()))
    plt.ylabel("Energy per HO [J/HO]")
    plt.title(f"E per handover — {scenario_tag}")
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_violin_e_per_ho.png"), bbox_inches="tight")
    plt.close()

# ---------- Capacité & contexte & util ----------

def plot_powered_capacity_and_efficiency(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    cap = [df_scn[df_scn["policy"] == p]["CPU_cap_on"].mean() for p in policies]
    eff = []
    for p in policies:
        sub = df_scn[df_scn["policy"] == p]
        num = sub["CPU_demand"].mean()
        den = max(sub["CPU_cap_on"].mean(), 1e-9)
        eff.append(num / den)
    x = np.arange(len(policies)); w = 0.35
    plt.figure()
    plt.bar(x - w/2, cap, width=w, label="Powered CPU capacity")
    plt.bar(x + w/2, eff, width=w, label="CPU_demand / cap_on")
    plt.xticks(x, policies); plt.ylabel("Capacity | Ratio")
    plt.title(f"Powered capacity & utilization — {scenario_tag}")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_bar_capacity_eff.png"), bbox_inches="tight")
    plt.close()

def plot_context_split(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    drawn = False
    for pol in sorted(df_scn["policy"].unique()):
        vals = np.asarray(df_scn[df_scn["policy"] == pol]["E_sw"].values, dtype=float)
        if np.nansum(vals) > 0:
            plt.hist(vals[~np.isnan(vals)], bins=30, histtype="step", density=True, label=f"{pol} E_sw")
            drawn = True
    if drawn:
        plt.xlabel("E_sw per slot [J]"); plt.ylabel("Density")
        plt.title(f"Wake-up energy histogram — {scenario_tag}")
        plt.legend(); plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_hist_Esw.png"), bbox_inches="tight")
    plt.close()

    plt.figure()
    drawn = False
    for pol in sorted(df_scn["policy"].unique()):
        vals = np.asarray(df_scn[df_scn["policy"] == pol]["E_ctx_mob"].values, dtype=float)
        if np.nansum(vals) > 0:
            plt.hist(vals[~np.isnan(vals)], bins=30, histtype="step", density=True, label=f"{pol} E_ctx_mob")
            drawn = True
    if drawn:
        plt.xlabel("E_ctx_mob per slot [J]"); plt.ylabel("Density")
        plt.title(f"Migration/Dup context histogram — {scenario_tag}")
        plt.legend(); plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_hist_Ectxmob.png"), bbox_inches="tight")
    plt.close()

def plot_context_cumulative(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        m = df_scn[df_scn["policy"] == pol].sort_values("slot")
        y = np.cumsum(m["E_sw"].values + m["E_ctx_mob"].values)
        plt.plot(m["slot"].values, y, label=pol)
    plt.xlabel("Slot"); plt.ylabel("Cumulative context energy [J]")
    plt.title(f"Cumulative E_context — {scenario_tag}")
    plt.legend(); plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_ts_Ectx_cum.png"), bbox_inches="tight")
    plt.close()

def plot_utilization_use_violin(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    data = [df_scn[df_scn["policy"] == p]["Util_USE"].replace([np.inf, -np.inf], np.nan).dropna().values
            for p in policies]
    if not any(len(d) for d in data):
        return
    plt.figure(); plt.violinplot(data, showmeans=True)
    plt.xticks(np.arange(1, len(data) + 1), policies)
    plt.ylabel("Utilization = CPU_USE / cap_on")
    plt.title(f"Powered utilization (USE/cap_on) — {scenario_tag}")
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_violin_util_use.png"), bbox_inches="tight")
    plt.close()

def plot_e_static_per_cap(df_scn, scenario_tag, scen_fig_dir):
    _ensure_dir(scen_fig_dir)
    policies = sorted(df_scn["policy"].unique())
    vals = [df_scn[df_scn["policy"] == p]["E_static_per_cap"].replace([np.inf, -np.inf], np.nan).mean()
            for p in policies]
    x = np.arange(len(policies))
    plt.figure(); plt.bar(x, vals)
    plt.xticks(x, policies)
    plt.ylabel("Static energy per powered CPU-capacity [J/(slot·vCPU)]")
    plt.title(f"E_static per powered capacity — {scenario_tag}")
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_bar_Estatic_per_cap.png"), bbox_inches="tight")
    plt.close()

# ---------- Pareto PROP ----------

def plot_pareto_prop(pareto_pts, scenario_tag, scen_fig_dir):
    """
    Courbe Pareto: (Servers ON mean, Energy mean) pour différents k (break-even).
    pareto_pts: [(k_value, E_mean, SrvOn_mean), ...]
    """
    _ensure_dir(scen_fig_dir)
    if not pareto_pts:
        return
    pts = sorted(pareto_pts, key=lambda x: x[0])
    ks = [p[0] for p in pts]
    E = [p[1] for p in pts]
    S = [p[2] for p in pts]
    plt.figure()
    plt.plot(S, E, marker='o')
    for i, k in enumerate(ks):
        plt.annotate(f"k={k}", (S[i], E[i]), textcoords="offset points", xytext=(6, 6))
    plt.xlabel("Servers ON (mean)"); plt.ylabel("Energy (mean J/slot)")
    plt.title(f"PROP Pareto vs break-even multiplier — {scenario_tag}")
    plt.savefig(os.path.join(scen_fig_dir, f"{scenario_tag}_pareto_prop.png"), bbox_inches="tight")
    plt.close()

