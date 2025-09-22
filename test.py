# rail_eval.py (ETA windowed + BL3 prewarm + PROP forecast sleep + longer & clustered scenarios)
# Politiques:
#  - BL1 : Duplication ETA (fenêtrée) pour TOUTES classes; pas de veille
#  - BL2 : Duplication ETA prioritaire (crit/perf); pas de veille
#  - BL3 : Duplication ETA pour TOUTES, mais bus en PREWARM (stand-by); pas de veille serveurs
#  - PROP: Duplication ETA prioritaire + consolidation coût/bénéfice + veille services + veille serveurs (break-even + forecast)
#
# Sorties (classées):
#   out/<scenario>/csv/*                (par politique + ALL + dup_counts + debug)
#   out/<scenario>/figs/*               (figures par scénario)
#   out/agg/csv/metrics_summary.csv     (résumé multi-scenarios)
#   out/agg/csv/AGG_pivot_*.csv
#   out/agg/figs/*                      (figures agrégées)
#
# Dépendances: numpy, pandas, matplotlib (pas de seaborn)

import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------
# Paramètres généraux & scénario
# ----------------------
RNG_SEED = 42
np.random.seed(RNG_SEED)
random.seed(RNG_SEED)

OUT_DIR = "./out"
AGG_CSV_DIR = os.path.join(OUT_DIR, "agg", "csv")
AGG_FIG_DIR = os.path.join(OUT_DIR, "agg", "figs")
os.makedirs(AGG_CSV_DIR, exist_ok=True)
os.makedirs(AGG_FIG_DIR, exist_ok=True)

# Timeline (durée allongée)
SLOTS = 720                 # nombre de slots simulés (~fenêtre d'observation)
DELTA_T = 1.0               # durée d'un slot (s)
KMH_TO_MS = 1000/3600

# Topologie radio (ligne 1D, gNB réguliers) — taille cellule et N_BS conservés
N_BS = 20
TRACK_LENGTH_M = 20_000     # 20 km
BS_POS = np.linspace(0, TRACK_LENGTH_M, N_BS)
CELL_RADIUS = TRACK_LENGTH_M / (2*N_BS) * 1.2  # recouvrement léger

# Serveurs (tiers MEC et DE; CLOUD non utilisé ici)
TIERS = ["MEC", "DE"]
SERVERS_PER_TIER = {"MEC": N_BS, "DE": 3}

# Capacités serveur (réalistes pour pousser CPU/RAM)
SERVER_CAP = {
    "MEC": {"cpu": 64, "ram": 256, "sto": 2000},
    "DE":  {"cpu": 96, "ram": 384, "sto": 4000},
}

# Puissance serveurs (W) et coûts transitions
P_ACT = {"MEC": 280, "DE": 350}
P_SLP = {"MEC": 40,  "DE": 60}
E_SW  = {"MEC": 800, "DE": 1000}  # J (énergie réveil) — plus “dur” pour rendre le forecast utile
TAU_IDLE = 6.0                    # slots min d'inactivité avant veille “myope” (utilisée pour DE)

# Apps
APP_CATALOG = [
    {"name":"ETCS-CTRL", "cls":"crit", "layer":"MEC", "cpu":4.0, "ram":8.0,  "dup_budget":6.0},
    {"name":"ATO-LOOP",  "cls":"crit", "layer":"MEC", "cpu":5.0, "ram":6.0,  "dup_budget":5.0},
    {"name":"CCTV-AN",   "cls":"perf", "layer":"MEC", "cpu":6.0, "ram":10.0, "dup_budget":6.0},
    {"name":"DIAG-AN",   "cls":"perf", "layer":"DE",  "cpu":8.0, "ram":12.0, "dup_budget":5.0},
    {"name":"WIFI-GW",   "cls":"bus",  "layer":"DE",  "cpu":2.0, "ram":4.0,  "dup_budget":0.0},
    {"name":"INFOTAIN",  "cls":"bus",  "layer":"DE",  "cpu":3.0, "ram":6.0,  "dup_budget":0.0},
    {"name":"IOT-MON",   "cls":"bus",  "layer":"MEC", "cpu":1.0, "ram":2.0,  "dup_budget":0.0},
]

# Énergie dynamique
ALPHA_CPU = 2.5
ALPHA_RAM = 0.6
ALPHA_DUP_CPU = 2.0
ALPHA_DUP_RAM = 0.5
P_STB = 0.3           # J/slot par instance en stand-by

# Coût contexte (J par session)
E_CTX = {"crit": 20.0, "perf": 16.0, "bus": 10.0}

# Sessions par train (moyennes + jitter)
SESSIONS_MEAN = {
    "ETCS-CTRL": 1,
    "ATO-LOOP" : 1,
    "CCTV-AN"  : 3,
    "DIAG-AN"  : 2,
    "WIFI-GW"  : 20,  # léger downscale pour que la statique pèse
    "INFOTAIN" : 15,
    "IOT-MON"  : 50,
}
SESSIONS_JITTER = 0.25  # ±25 %

# --- Options avancées ---
# Duplication partielle "bus" (pour BL2/PROP si densité élevée) — peut rester True, impact limité
ALLOW_BUS_PARTIAL_DUP = True
BUS_DUP_APPS = {"WIFI-GW"}
BUS_DUP_DENSITY_TH = 4
BUS_DUP_WINDOW_S = 2.0

# PROP consolidation
PROP_HORIZON_CONSOL_SLOTS = 24   # horizon estimé pour bénéfice de veille

# ----------------------
# Utilitaires
# ----------------------
def nearest_bs(x):
    idx = int(np.argmin(np.abs(BS_POS - x)))
    return idx, BS_POS[idx]

def kmh_to_ms(v):
    return v * KMH_TO_MS

def within_cell(x, bs_index):
    return abs(x - BS_POS[bs_index]) <= CELL_RADIUS

def app_row_by_name(name: str) -> Dict[str, Any]:
    return next(a for a in APP_CATALOG if a["name"] == name)

# ----------------------
# Train
# ----------------------
@dataclass
class Train:
    x: float
    v_ms: float
    direction: int           # +1 or -1
    sessions: Dict[str, int]
    serving_bs: int = 0

    def step(self, dt: float):
        self.x += self.direction * self.v_ms * dt
        if self.x < 0:
            self.x = -self.x
            self.direction = +1
        elif self.x > TRACK_LENGTH_M:
            self.x = 2*TRACK_LENGTH_M - self.x
            self.direction = -1

# ----------------------
# Server
# ----------------------
@dataclass
class Server:
    tier: str
    index: int
    cpu_cap: float
    ram_cap: float
    sto_cap: float
    cpu_used: float = 0.0
    ram_used: float = 0.0
    run: Dict[str, int] = field(default_factory=dict)
    dup: Dict[str, int] = field(default_factory=dict)
    stb: Dict[str, int] = field(default_factory=dict)
    idle_timer: float = 0.0
    power_on: bool = True
    recently_used: int = -1

    def reset_slot(self):
        self.cpu_used = 0.0
        self.ram_used = 0.0
        self.run.clear()
        self.dup.clear()
        self.stb.clear()

# ----------------------
# Controller
# ----------------------
class Controller:
    def __init__(self, policy_name: str, density: int):
        self.policy = policy_name
        self.current_density = density

        # stats énergie
        self.energy_static = []
        self.energy_dyn = []
        self.energy_ctx = []
        self.energy_total = []
        # stats d’usage
        self.cpu_use = []
        self.ram_use = []
        # duplication & migration
        self.dup_durations = []           # durées de duplications lancées (s)
        self.ctx_events_buffer = []       # coûts contexte du slot
        self.bs_occupancy = np.zeros((SLOTS, N_BS), dtype=float)
        self.dup_count_slot: List[Dict[str,int]] = []
        # serveurs allumés
        self.servers_on = []

        # État persistant
        self.session_host: Dict[Tuple[int, str], Tuple[str, int]] = {}
        self.dup_left: Dict[Tuple[int, str], Dict[Tuple[str, int], int]] = {}
        self.prewarm_left: Dict[Tuple[int, str], Dict[Tuple[str, int], int]] = {}
        self.horizon_consol_slots = PROP_HORIZON_CONSOL_SLOTS

        # Debug
        self.debug = {
            "handovers": [], "eta_leq_window": [], "mecs_idle": [],
            "mecs_idle_forecast": [], "dup_triggers": [], "dup_active": []
        }

    # Placement initial
    def initial_place(self, trains: List[Train], servers: Dict[str, List[Server]]):
        for r_id, r in enumerate(trains):
            for app, nb in r.sessions.items():
                if nb <= 0:
                    continue
                row = app_row_by_name(app)
                preferred_tier = row["layer"]
                if preferred_tier == "MEC":
                    order = list(range(len(servers["MEC"])))
                    if 0 <= r.serving_bs < len(order):
                        order.remove(r.serving_bs)
                        order = [r.serving_bs] + order
                    candidates = [("MEC", i) for i in order] + [("DE", i) for i in range(len(servers["DE"]))]
                else:
                    candidates = [("DE", i) for i in range(len(servers["DE"]))] + \
                                 [("MEC", i) for i in ([r.serving_bs] + [j for j in range(len(servers["MEC"])) if j!=r.serving_bs])]
                placed = False
                for tier, idx in candidates:
                    sv = servers[tier][idx]
                    if (sv.cpu_used + row["cpu"]*nb <= sv.cpu_cap) and (sv.ram_used + row["ram"]*nb <= sv.ram_cap):
                        sv.cpu_used += row["cpu"]*nb
                        sv.ram_used += row["ram"]*nb
                        sv.run[app] = sv.run.get(app, 0) + nb
                        self.session_host[(r_id, app)] = (tier, idx)
                        sv.recently_used = 0
                        placed = True
                        break
                if not placed:
                    self.session_host[(r_id, app)] = ("DE", 0)

    # Forecast inactivité MEC (slots jusqu'à arrivée prochain train)
    def forecast_idle_slots_for_mec(self, bs_idx: int, trains: List[Train]) -> int:
        best_eta = float("inf")
        bs_x = BS_POS[bs_idx]
        for r in trains:
            if within_cell(r.x, bs_idx):
                return 0
            dist = abs(r.x - bs_x) - CELL_RADIUS
            if dist <= 0:
                return 0
            v = max(r.v_ms, 1e-6)
            eta_s = dist / v
            if eta_s < best_eta:
                best_eta = eta_s
        if best_eta == float("inf"):
            return 20  # arbitraire: cellule calme
        return int(best_eta // DELTA_T)

    # Tagging + update (ETA-based)
    def tag_and_update(self, trains: List[Train], dt: float,
                       dup_fixed_window: float, adaptive: bool,
                       dup_only_prioritary: bool, do_service_stb: bool):
        # décrément duplications / prewarms actives
        for store in (self.dup_left, self.prewarm_left):
            for key in list(store.keys()):
                targets = store[key]
                for tgt in list(targets.keys()):
                    targets[tgt] -= 1
                    if targets[tgt] <= 0:
                        del targets[tgt]
                if not targets:
                    del store[key]

        dup_trig = 0
        eta_hit = 0

        for r_id, r in enumerate(trains):
            # ETA vers bord de cellule
            _, bs_x = nearest_bs(r.x)
            dist_center = abs(r.x - bs_x)
            dist_edge = max(0.0, CELL_RADIUS - dist_center)
            v = max(r.v_ms, 1e-6)
            eta = dist_edge / v  # s
            next_bs, _ = nearest_bs(r.x + r.direction * r.v_ms * dt)
            will_leave = not within_cell(r.x + r.direction * r.v_ms * dt, r.serving_bs)

            for app, nb in r.sessions.items():
                if nb <= 0:
                    continue
                row = app_row_by_name(app)
                cls, layer = row["cls"], row["layer"]
                old_host = self.session_host.get((r_id, app), None)

                # Fenêtre cible
                timer_s = row["dup_budget"] if adaptive else dup_fixed_window

                # Règles de duplication ETA
                do_dup = True
                if dup_only_prioritary and (cls == "bus"):
                    do_dup = ALLOW_BUS_PARTIAL_DUP and (app in BUS_DUP_APPS) and \
                             (self.current_density >= BUS_DUP_DENSITY_TH)
                    if do_dup and adaptive:
                        timer_s = min(timer_s or BUS_DUP_WINDOW_S, BUS_DUP_WINDOW_S)

                if timer_s and timer_s > 0.0 and eta <= timer_s:
                    eta_hit += 1
                    dup_trig += 1
                    slots_left = max(1, int(round(timer_s / DELTA_T))) + 2
                    tgt = ("MEC", min(next_bs, SERVERS_PER_TIER["MEC"]-1)) if layer=="MEC" \
                          else ("DE", (r_id + next_bs) % SERVERS_PER_TIER["DE"])
                    dkey = (r_id, app)

                    if do_service_stb and cls == "bus":
                        # BL3: prewarm en standby plutôt que duplicat actif
                        active = self.prewarm_left.get(dkey, {})
                        if tgt not in active:
                            active[tgt] = slots_left
                            self.prewarm_left[dkey] = active
                    else:
                        # duplicat actif: coût contexte à la création
                        active = self.dup_left.get(dkey, {})
                        if tgt not in active:
                            self.ctx_events_buffer.append(E_CTX[cls] * nb)
                            self.dup_durations.append(timer_s)
                            active[tgt] = slots_left
                            self.dup_left[dkey] = active

                # Migration business immédiate à la sortie
                if will_leave and cls == "bus":
                    new_host = ("MEC", min(next_bs, SERVERS_PER_TIER["MEC"]-1)) if layer=="MEC" \
                               else ("DE", (r_id + next_bs) % SERVERS_PER_TIER["DE"])
                    if old_host != new_host:
                        self.ctx_events_buffer.append(E_CTX[cls] * nb)
                        self.session_host[(r_id, app)] = new_host

                # Handover logique pour crit/perf si duplication active et sortie
                if will_leave and cls in ("crit","perf"):
                    dkey = (r_id, app)
                    active = self.dup_left.get(dkey, {})
                    if active:
                        pref = ("MEC", min(next_bs, SERVERS_PER_TIER["MEC"]-1)) if layer=="MEC" \
                               else ("DE", (r_id + next_bs) % SERVERS_PER_TIER["DE"])
                        if pref in active and old_host != pref:
                            self.session_host[(r_id, app)] = pref

        active_dups = sum(len(v) for v in self.dup_left.values())
        self.debug["dup_triggers"].append(dup_trig)
        self.debug["eta_leq_window"].append(eta_hit)
        self.debug["dup_active"].append(active_dups)

    # Reconstruire charges du slot
    def build_server_loads(self, k_slot: int, servers: Dict[str, List[Server]], trains: List[Train],
                           do_service_standby: bool):
        for tier in TIERS:
            for sv in servers[tier]:
                sv.reset_slot()

        for (r_id, app), (tier, idx) in self.session_host.items():
            nb = trains[r_id].sessions[app]
            row = app_row_by_name(app)
            sv = servers[tier][idx]
            sv.run[app] = sv.run.get(app, 0) + nb
            sv.cpu_used += row["cpu"] * nb
            sv.ram_used += row["ram"] * nb
            sv.recently_used = k_slot

        # duplications actives
        for (r_id, app), targets in self.dup_left.items():
            nb = trains[r_id].sessions[app]
            row = app_row_by_name(app)
            for (tier, idx), _left in targets.items():
                sv = servers[tier][idx]
                sv.dup[app] = sv.dup.get(app, 0) + nb
                sv.cpu_used += row["cpu"] * nb
                sv.ram_used += row["ram"] * nb
                sv.recently_used = k_slot

        # prewarm (stand-by) actifs
        for (r_id, app), targets in self.prewarm_left.items():
            for (tier, idx), _left in targets.items():
                servers[tier][idx].stb[app] = 1  # coût léger (P_STB), pas de CPU/RAM

        # stand-by ciblé (services bus) sur serveurs “chauds”
        if do_service_standby:
            hot_ttl = 5
            for tier in TIERS:
                for sv in servers[tier]:
                    recently_hot = (sv.recently_used >= 0) and (k_slot - sv.recently_used <= hot_ttl)
                    if recently_hot and not sv.run and not sv.dup:
                        for arow in APP_CATALOG:
                            if arow["cls"] == "bus":
                                sv.stb[arow["name"]] = 1
                                break

        # stats duplications (compte une fois par (train,app))
        dup_by_cls = {"crit":0, "perf":0, "bus":0}
        for (r_id, app), targets in self.dup_left.items():
            if targets:
                dup_by_cls[app_row_by_name(app)["cls"]] += 1
        dup_by_cls["total"] = sum(dup_by_cls.values())
        self.dup_count_slot.append(dup_by_cls)

        # MECs vides (après placement)
        mecs_idle = sum(1 for sv in servers["MEC"] if not (sv.run or sv.dup))
        self.debug["mecs_idle"].append(mecs_idle)

        return servers

    # Consolidation coût/bénéfice (PROP)
    def consolidate(self, servers: Dict[str, List[Server]], trains: List[Train]):
        for tier in TIERS:
            svs = servers[tier]
            for sv in svs:
                util = (sv.cpu_used / sv.cpu_cap) if sv.cpu_cap > 0 else 0.0
                if util == 0.0 or util >= 0.35:  # <35% => candidat
                    continue
                targets = sorted(svs, key=lambda s: (s.cpu_used / (s.cpu_cap+1e-9)), reverse=True)
                for tsv in targets:
                    if tsv is sv:
                        continue
                    if (tsv.cpu_used + sv.cpu_used <= tsv.cpu_cap) and (tsv.ram_used + sv.ram_used <= tsv.ram_cap):
                        cost_ctx = 0.0
                        affected = []
                        for (r_id, app), host in self.session_host.items():
                            if host == (tier, sv.index):
                                nb = trains[r_id].sessions[app]
                                cls = app_row_by_name(app)["cls"]
                                cost_ctx += E_CTX[cls] * nb
                                affected.append((r_id, app, nb))
                        if cost_ctx == 0.0:
                            continue
                        benefit = (P_ACT[tier] - P_SLP[tier]) * self.horizon_consol_slots * DELTA_T
                        if benefit > cost_ctx:
                            for (r_id, app, _nb) in affected:
                                self.session_host[(r_id, app)] = (tier, tsv.index)
                            for app, nb in sv.run.items():
                                tsv.run[app] = tsv.run.get(app, 0) + nb
                            for app, nb in sv.dup.items():
                                tsv.dup[app] = tsv.dup.get(app, 0) + nb
                            tsv.cpu_used += sv.cpu_used
                            tsv.ram_used += sv.ram_used
                            self.ctx_events_buffer.append(cost_ctx)
                            sv.reset_slot()
                            break

    # Veille serveurs (PROP: forecast MEC, DE: règle simple)
    def power_state(self, servers: Dict[str, List[Server]], trains: List[Train]):
        idle_forecast_cnt = 0
        for tier in TIERS:
            for sv in servers[tier]:
                has_payload = bool(sv.run or sv.dup)
                if not has_payload:
                    sv.idle_timer += DELTA_T
                else:
                    sv.idle_timer = 0.0

                if not has_payload:
                    if tier == "MEC":
                        T_idle_forecast = self.forecast_idle_slots_for_mec(sv.index, trains)
                        if (P_ACT[tier] - P_SLP[tier]) * T_idle_forecast > E_SW[tier]:
                            sv.power_on = False
                            idle_forecast_cnt += 1
                        else:
                            sv.power_on = True
                    else:
                        # DE: myope
                        can_sleep = (sv.idle_timer >= TAU_IDLE) and ((P_ACT[tier]-P_SLP[tier]) * sv.idle_timer > E_SW[tier])
                        sv.power_on = not can_sleep and True or False
                else:
                    sv.power_on = True
        self.debug["mecs_idle_forecast"].append(idle_forecast_cnt)

    # Énergie + ressources
    def energy_accounting(self, servers: Dict[str, List[Server]]):
        e_stat = e_dyn = e_ctx = 0.0
        cpu = ram = 0.0
        on = 0
        for tier in TIERS:
            for sv in servers[tier]:
                if sv.power_on:
                    on += 1
                e_stat += (P_ACT[tier] if sv.power_on else P_SLP[tier]) * DELTA_T
                for app, nb in sv.run.items():
                    row = app_row_by_name(app)
                    e_dyn += nb * (ALPHA_CPU*row["cpu"] + ALPHA_RAM*row["ram"]) * DELTA_T
                for app, nb in sv.dup.items():
                    row = app_row_by_name(app)
                    e_dyn += nb * (ALPHA_DUP_CPU*row["cpu"] + ALPHA_DUP_RAM*row["ram"]) * DELTA_T
                for app, nb in sv.stb.items():
                    e_dyn += nb * P_STB * DELTA_T
                cpu += sv.cpu_used
                ram += sv.ram_used
        slot_ctx = sum(self.ctx_events_buffer) if self.ctx_events_buffer else 0.0
        e_ctx += slot_ctx
        self.ctx_events_buffer.clear()
        self.energy_static.append(e_stat)
        self.energy_dyn.append(e_dyn)
        self.energy_ctx.append(e_ctx)
        self.energy_total.append(e_stat + e_dyn + e_ctx)
        self.cpu_use.append(cpu)
        self.ram_use.append(ram)
        self.servers_on.append(on)

    def record_occupancy(self, slot_idx: int, trains: List[Train]):
        counts = np.zeros(N_BS, dtype=int)
        for r in trains:
            counts[r.serving_bs] += 1
        self.bs_occupancy[slot_idx, :] = counts

# ----------------------
# Génération trains & serveurs (placement clusterisé)
# ----------------------
def gen_trains(density_per_bs: int, v_kmh: float) -> List[Train]:
    """
    Place ~density_per_bs*N_BS trains, mais avec tirage clusterisé (non uniforme).
    - K clusters gaussiens, centres uniformes sur la ligne, sigma relatif.
    """
    n_trains = density_per_bs * N_BS
    K = 3                         # nb de clusters
    sigma = TRACK_LENGTH_M / 18   # écart-type des clusters
    centers = np.sort(np.random.uniform(0, TRACK_LENGTH_M, size=K))
    weights = np.random.dirichlet(np.ones(K))  # mélange non uniforme

    def sample_pos():
        k = np.random.choice(K, p=weights)
        x = np.random.normal(centers[k], sigma)
        return float(np.clip(x, 0, TRACK_LENGTH_M))

    trains = []
    for i in range(n_trains):
        x0 = sample_pos()
        v = kmh_to_ms(v_kmh)
        direction = 1 if (i % 2 == 0) else -1
        sess = {}
        for row in APP_CATALOG:
            m = SESSIONS_MEAN[row["name"]]
            jitter = 1.0 + np.random.uniform(-SESSIONS_JITTER, SESSIONS_JITTER)
            val = max(0, int(round(m * jitter)))
            sess[row["name"]] = val
        t = Train(x=x0, v_ms=v, direction=direction, sessions=sess)
        idx,_ = nearest_bs(x0)
        t.serving_bs = idx
        trains.append(t)
    return trains

def make_servers():
    servers = {tier: [] for tier in TIERS}
    for tier in TIERS:
        n = SERVERS_PER_TIER[tier]
        for i in range(n):
            servers[tier].append(Server(
                tier=tier, index=i,
                cpu_cap=SERVER_CAP[tier]["cpu"],
                ram_cap=SERVER_CAP[tier]["ram"],
                sto_cap=SERVER_CAP[tier]["sto"]
            ))
    return servers

# ----------------------
# Visualisation
# ----------------------
def plot_ts(df_scn, scenario_tag, scen_fig_dir):
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        m = df_scn[df_scn["policy"]==pol]
        plt.plot(m["slot"], m["E_total"], label=pol)
    plt.xlabel("Slot")
    plt.ylabel("Energy per slot [J]")
    plt.title(f"Energy time series — {scenario_tag}")
    plt.legend()
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_ts_energy.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_box(df_scn, scenario_tag, scen_fig_dir):
    data = [df_scn[df_scn["policy"]==pol]["E_total"].values
            for pol in sorted(df_scn["policy"].unique())]
    labels = sorted(df_scn["policy"].unique())
    plt.figure()
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.ylabel("Energy per slot [J]")
    plt.title(f"Energy distribution — {scenario_tag}")
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_box_energy.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_cdf(df_scn, scenario_tag, scen_fig_dir):
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        vals = np.sort(df_scn[df_scn["policy"]==pol]["E_total"].values)
        y = np.linspace(0,1,len(vals))
        plt.plot(vals, y, label=pol)
    plt.xlabel("Energy per slot [J]")
    plt.ylabel("CDF")
    plt.title(f"CDF of energy — {scenario_tag}")
    plt.legend()
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_cdf_energy.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_dup_hist(dup_map, scenario_tag, scen_fig_dir):
    plt.figure()
    for pol, arr in dup_map.items():
        if arr.size>0:
            plt.hist(arr, bins=20, histtype="step", label=pol, density=True)
    plt.xlabel("Duplication window [s]")
    plt.ylabel("Density")
    plt.title(f"Duplication durations — {scenario_tag}")
    plt.legend()
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_hist_dup.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_ctx_hist(df_scn, scenario_tag, scen_fig_dir):
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        vals = df_scn[df_scn["policy"]==pol]["E_ctx"].values
        if np.sum(vals)>0:
            plt.hist(vals, bins=30, histtype="step", label=pol, density=True)
    plt.xlabel("Context energy per slot [J]")
    plt.ylabel("Density")
    plt.title(f"Migration/Dup context energy — {scenario_tag}")
    plt.legend()
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_hist_ctx.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_bs_heatmap(occ, scenario_tag, pol, scen_fig_dir):
    plt.figure()
    plt.imshow(occ.T, aspect="auto", origin="lower")
    plt.xlabel("Slot")
    plt.ylabel("BS index")
    plt.title(f"BS occupancy — {scenario_tag} — {pol}")
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_heatmap_bs_{pol}.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_cpu_ram(df_scn, scenario_tag, scen_fig_dir):
    policies = sorted(df_scn["policy"].unique())
    cpu = [df_scn[df_scn["policy"]==p]["CPU"].mean() for p in policies]
    ram = [df_scn[df_scn["policy"]==p]["RAM"].mean() for p in policies]
    x = np.arange(len(policies))
    w = 0.35
    plt.figure()
    plt.bar(x-w/2, cpu, width=w, label="CPU")
    plt.bar(x+w/2, ram, width=w, label="RAM")
    plt.xticks(x, policies)
    plt.ylabel("Average usage per slot")
    plt.title(f"Average CPU/RAM usage — {scenario_tag}")
    plt.legend()
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_bar_cpuram.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

def plot_servers_on_ts(df_scn, scenario_tag, scen_fig_dir):
    plt.figure()
    for pol in sorted(df_scn["policy"].unique()):
        m = df_scn[df_scn["policy"]==pol]
        plt.plot(m["slot"], m["servers_on"], label=pol)
    plt.xlabel("Slot")
    plt.ylabel("Servers ON")
    plt.title(f"Servers ON per slot — {scenario_tag}")
    plt.legend()
    fn = os.path.join(scen_fig_dir, f"{scenario_tag}_ts_serverson.png")
    plt.savefig(fn, bbox_inches="tight")
    plt.close()

# ----------------------
# Run d’un scénario/politique
# ----------------------
def run_scenario(policy: str, density: int, v_kmh: float) -> Dict[str, Any]:
    trains = gen_trains(density, v_kmh)
    ctrl = Controller(policy, density)
    servers = make_servers()

    # réglages par politique
    if policy == "BL1":
        dup_fixed = 4.0; adaptive = False; dup_only_prio = False
        do_service_stb = False; do_server_sleep = False; do_consolidate = False
    elif policy == "BL2":
        dup_fixed = 0.0; adaptive = True; dup_only_prio = True
        do_service_stb = False; do_server_sleep = False; do_consolidate = False
    elif policy == "BL3":
        dup_fixed = 4.0; adaptive = False; dup_only_prio = False
        do_service_stb = True; do_server_sleep = False; do_consolidate = False
    elif policy == "PROP":
        dup_fixed = 0.0; adaptive = True; dup_only_prio = True
        do_service_stb = True; do_server_sleep = True; do_consolidate = True
    else:
        raise ValueError(policy)

    # placement initial
    ctrl.initial_place(trains, servers)

    for k in range(SLOTS):
        # mobilité
        for r in trains:
            r.step(DELTA_T)

        # debug: handovers potentiels (prochains BS)
        handovers = 0
        for r in trains:
            nxt = nearest_bs(r.x + r.direction * r.v_ms * DELTA_T)[0]
            if nxt != r.serving_bs:
                handovers += 1
        ctrl.debug["handovers"].append(handovers)

        # Dup ETA / Prewarm (selon policy)
        ctrl.tag_and_update(
            trains, DELTA_T,
            dup_fixed_window=dup_fixed,
            adaptive=adaptive,
            dup_only_prioritary=dup_only_prio,
            do_service_stb=do_service_stb
        )

        # reconstruit charges du slot
        servers = ctrl.build_server_loads(k, servers, trains, do_service_standby=do_service_stb)

        # consolidation
        if do_consolidate:
            ctrl.consolidate(servers, trains)

        # power state
        if do_server_sleep:
            ctrl.power_state(servers, trains)
        else:
            for tier in TIERS:
                for sv in servers[tier]:
                    sv.power_on = True
            ctrl.debug["mecs_idle_forecast"].append(0)


        # stats
        ctrl.record_occupancy(k, trains)
        ctrl.energy_accounting(servers)

    df = pd.DataFrame({
        "slot": np.arange(SLOTS),
        "E_static": ctrl.energy_static,
        "E_dyn": ctrl.energy_dyn,
        "E_ctx": ctrl.energy_ctx,
        "E_total": ctrl.energy_total,
        "CPU": ctrl.cpu_use,
        "RAM": ctrl.ram_use,
        "servers_on": ctrl.servers_on,
        "policy": policy,
        "density": density,
        "speed_kmh": v_kmh
    })

    # counters duplications par slot
    df_dup = pd.DataFrame(ctrl.dup_count_slot)
    df_dup["slot"] = np.arange(SLOTS)
    df_dup["policy"] = policy
    df_dup["density"] = density
    df_dup["speed_kmh"] = v_kmh

    # debug frame
    
   
    for k, lst in ctrl.debug.items():
    	if len(lst) < SLOTS:
        	ctrl.debug[k].extend([0] * (SLOTS - len(lst)))
    	elif len(lst) > SLOTS:
        	ctrl.debug[k] = ctrl.debug[k][:SLOTS]
        
    df_dbg = pd.DataFrame(ctrl.debug)
    df_dbg["slot"] = np.arange(SLOTS)
    df_dbg["policy"] = policy
    df_dbg["density"] = density
    df_dbg["speed_kmh"] = v_kmh

    return {
        "df": df,
        "df_dup": df_dup,
        "df_dbg": df_dbg,
        "dup_durations": np.array(ctrl.dup_durations) if len(ctrl.dup_durations)>0 else np.array([]),
        "bs_occupancy": ctrl.bs_occupancy
    }

# ----------------------
# Main multi-scenarios
# ----------------------
def main():
    densities = [2,4,5]       # trains par BS
    speeds = [30,50,80]       # km/h (inchangé)
    policies = ["BL1","BL2","BL3","PROP"]

    all_rows = []
    for d in densities:
        for v in speeds:
            scenario_tag = f"d{d}_v{v}"
            scen_dir = os.path.join(OUT_DIR, scenario_tag)
            scen_csv_dir = os.path.join(scen_dir, "csv")
            scen_fig_dir = os.path.join(scen_dir, "figs")
            os.makedirs(scen_csv_dir, exist_ok=True)
            os.makedirs(scen_fig_dir, exist_ok=True)

            print(f"[RUN] scenario {scenario_tag}")
            per_pol = {}
            dup_map = {}
            dup_counter_frames = []
            dbg_frames = []

            for pol in policies:
                res = run_scenario(pol, d, v)
                df = res["df"]
                df_dup = res["df_dup"]
                df_dbg = res["df_dbg"]
                df.to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_{pol}.csv"), index=False)
                df_dup.to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_{pol}_dup_counts.csv"), index=False)
                df_dbg.to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_{pol}_debug.csv"), index=False)
                per_pol[pol] = res
                dup_map[pol] = res["dup_durations"]
                dup_counter_frames.append(df_dup)
                dbg_frames.append(df_dbg)

            # concat pour ce scénario
            df_scn = pd.concat([per_pol[p]["df"] for p in policies], ignore_index=True)
            df_scn.to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_ALL.csv"), index=False)

            # figures par scénario
            plot_ts(df_scn, scenario_tag, scen_fig_dir)
            plot_box(df_scn, scenario_tag, scen_fig_dir)
            plot_cdf(df_scn, scenario_tag, scen_fig_dir)
            plot_dup_hist(dup_map, scenario_tag, scen_fig_dir)
            plot_ctx_hist(df_scn, scenario_tag, scen_fig_dir)
            plot_cpu_ram(df_scn, scenario_tag, scen_fig_dir)
            plot_servers_on_ts(df_scn, scenario_tag, scen_fig_dir)
            for pol in policies:
                plot_bs_heatmap(per_pol[pol]["bs_occupancy"], scenario_tag, pol, scen_fig_dir)

            # résumé pour agrégation
            for pol in policies:
                dfp = per_pol[pol]["df"]
                row = {
                    "scenario": scenario_tag,
                    "policy": pol,
                    "density": d,
                    "speed_kmh": v,
                    "E_mean": dfp["E_total"].mean(),
                    "E_p95": np.percentile(dfp["E_total"], 95),
                    "E_ctx_mean": dfp["E_ctx"].mean(),
                    "CPU_mean": dfp["CPU"].mean(),
                    "RAM_mean": dfp["RAM"].mean(),
                    "SrvOn_mean": dfp["servers_on"].mean()
                }
                all_rows.append(row)

            # sauvegarde des compteurs concat
            pd.concat(dup_counter_frames, ignore_index=True)\
              .to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_dup_counts_ALL.csv"), index=False)
            pd.concat(dbg_frames, ignore_index=True)\
              .to_csv(os.path.join(scen_csv_dir, f"{scenario_tag}_debug_ALL.csv"), index=False)

    # -------- Agrégation globale --------
    df_sum = pd.DataFrame(all_rows)
    df_sum.to_csv(os.path.join(AGG_CSV_DIR, "metrics_summary.csv"), index=False)

    # Charger tous les _ALL.csv par scénario
    df_all = []
    for scen in os.listdir(OUT_DIR):
        scen_csv_dir = os.path.join(OUT_DIR, scen, "csv")
        if os.path.isdir(scen_csv_dir):
            for f in os.listdir(scen_csv_dir):
                if f.endswith("_ALL.csv") and not f.endswith("dup_counts_ALL.csv"):
                    df_all.append(pd.read_csv(os.path.join(scen_csv_dir, f)))
    df_all = pd.concat(df_all, ignore_index=True)

    # CDF global
    plt.figure()
    for pol in sorted(df_all["policy"].unique()):
        vals = np.sort(df_all[df_all["policy"]==pol]["E_total"].values)
        y = np.linspace(0,1,len(vals))
        plt.plot(vals, y, label=pol)
    plt.xlabel("Energy per slot [J]")
    plt.ylabel("CDF")
    plt.title("CDF of energy — aggregated over all scenarios")
    plt.legend()
    plt.savefig(os.path.join(AGG_FIG_DIR, "AGG_cdf_energy.png"), bbox_inches="tight")
    plt.close()

    # Box global
    plt.figure()
    data = [df_all[df_all["policy"]==pol]["E_total"].values for pol in sorted(df_all["policy"].unique())]
    labels = sorted(df_all["policy"].unique())
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.ylabel("Energy per slot [J]")
    plt.title("Energy distribution — aggregated")
    plt.savefig(os.path.join(AGG_FIG_DIR, "AGG_box_energy.png"), bbox_inches="tight")
    plt.close()

    # CPU/RAM global
    plot_cpu_ram(df_all, "AGG", AGG_FIG_DIR)

    # Pivots comparaisons
    pivot_mean = df_sum.pivot_table(index=["density","speed_kmh"], columns="policy", values="E_mean")
    pivot_p95  = df_sum.pivot_table(index=["density","speed_kmh"], columns="policy", values="E_p95")
    pivot_srv  = df_sum.pivot_table(index=["density","speed_kmh"], columns="policy", values="SrvOn_mean")
    pivot_mean.to_csv(os.path.join(AGG_CSV_DIR, "AGG_pivot_Emean.csv"))
    pivot_p95.to_csv(os.path.join(AGG_CSV_DIR, "AGG_pivot_Ep95.csv"))
    pivot_srv.to_csv(os.path.join(AGG_CSV_DIR, "AGG_pivot_SrvOn.csv"))

    # Heatmaps E_mean par policy
    densities = sorted(df_sum["density"].unique())
    speeds = sorted(df_sum["speed_kmh"].unique())
    policies = sorted(df_sum["policy"].unique())

    for pol in policies:
        Z = np.zeros((len(densities), len(speeds)))
        for i,d in enumerate(densities):
            for j,v in enumerate(speeds):
                val = df_sum[(df_sum["density"]==d) & (df_sum["speed_kmh"]==v) & (df_sum["policy"]==pol)]["E_mean"]
                Z[i,j] = val.mean() if not val.empty else np.nan
        plt.figure()
        plt.imshow(Z, aspect="auto", origin="lower")
        plt.xticks(range(len(speeds)), speeds)
        plt.yticks(range(len(densities)), densities)
        plt.xlabel("Speed [km/h]")
        plt.ylabel("Trains per BS")
        plt.title(f"E_mean heatmap — {pol}")
        plt.colorbar(label="J/slot")
        plt.savefig(os.path.join(AGG_FIG_DIR, f"AGG_heatmap_Emean_{pol}.png"), bbox_inches="tight")
        plt.close()

    # Barres groupées E_mean par policy, facette densité
    for d in densities:
        subset = df_sum[df_sum["density"]==d]
        plt.figure()
        x = np.arange(len(speeds))
        w = 0.18
        for pi, pol in enumerate(policies):
            vals = [subset[(subset["policy"]==pol) & (subset["speed_kmh"]==v)]["E_mean"].mean() for v in speeds]
            plt.bar(x + (pi - len(policies)/2)*w + w/2, vals, width=w, label=pol)
        plt.xticks(x, speeds)
        plt.xlabel("Speed [km/h]")
        plt.ylabel("E_mean [J/slot]")
        plt.title(f"E_mean vs speed — density={d}")
        plt.legend()
        plt.savefig(os.path.join(AGG_FIG_DIR, f"AGG_bar_Emean_d{d}.png"), bbox_inches="tight")
        plt.close()

    print(f"\nDone.\nPer-scenario: {OUT_DIR}/<scenario>/(csv|figs)\nAggregates:  {os.path.join(OUT_DIR,'agg')}\n")

# ----------------------
# Entrée
# ----------------------
if __name__ == "__main__":
    main()

