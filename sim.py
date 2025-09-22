# rail_eval/sim.py
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional

from .config import (
    SLOTS, DELTA_T, N_BS, TRACK_LENGTH_M,
    TIERS, SERVER_CAP, SERVERS_PER_TIER,
    APP_CATALOG, SESSIONS_MEAN, SESSIONS_JITTER
)
from .utils import nearest_bs, kmh_to_ms
from .models import Train, Server
from .controller import Controller


# ----------------------
# Génération des trains
# ----------------------
def gen_trains(density_per_bs: int, v_kmh: float) -> List[Train]:
    """
    Place ~density_per_bs trains par BS initialement, vitesse constante.
    Positions initiales non uniformes (mélange gaussien) pour varier l’occupation.
    """
    n_trains = density_per_bs * N_BS

    # mélange gaussien simple (3 lobes) pour casser l'uniformité
    K = 3
    sigma = TRACK_LENGTH_M / 18.0
    centers = np.sort(np.random.uniform(0, TRACK_LENGTH_M, size=K))
    weights = np.random.dirichlet(np.ones(K))

    def sample_pos():
        k = np.random.choice(K, p=weights)
        x = np.random.normal(centers[k], sigma)
        return float(np.clip(x, 0.0, TRACK_LENGTH_M))

    trains: List[Train] = []
    v_ms = kmh_to_ms(v_kmh)

    for i in range(n_trains):
        x0 = sample_pos()
        direction = 1 if (i % 2 == 0) else -1

        # sessions par app (jitter)
        sess = {}
        for row in APP_CATALOG:
            m = SESSIONS_MEAN[row["name"]]
            jitter = 1.0 + np.random.uniform(-SESSIONS_JITTER, SESSIONS_JITTER)
            val = max(0, int(round(m * jitter)))
            sess[row["name"]] = val

        t = Train(x=x0, v_ms=v_ms, direction=direction, sessions=sess)
        idx, _ = nearest_bs(x0)
        t.serving_bs = idx
        trains.append(t)

    return trains


# ----------------------
# Création des serveurs
# ----------------------
def make_servers() -> Dict[str, List[Server]]:
    servers: Dict[str, List[Server]] = {tier: [] for tier in TIERS}
    for tier in TIERS:
        n = SERVERS_PER_TIER[tier]
        for i in range(n):
            servers[tier].append(Server(
                tier=tier,
                index=i,
                cpu_cap=SERVER_CAP[tier]["cpu"],
                ram_cap=SERVER_CAP[tier]["ram"],
                sto_cap=SERVER_CAP[tier]["sto"]
            ))
    return servers


# ----------------------
# Fallback ultra simple (si pas de contrôleur avancé)
# ----------------------
def simple_rebuild_loads(servers: Dict[str, List[Server]], trains: List[Train]) -> None:
    """
    Reconstruit run/dup/stb par slot de manière minimaliste : tout en RUN, pas de DUP.
    Sert de secours si Controller n'expose pas build_server_loads().
    """
    # reset
    for tier in TIERS:
        for sv in servers[tier]:
            if hasattr(sv, "reset_slot"):
                sv.reset_slot()
            else:
                sv.cpu_used = 0.0
                sv.ram_used = 0.0
                sv.run = {}
                sv.dup = {}
                sv.stb = {}

    # run: placer sur MEC proche si app layer==MEC, sinon DE round-robin
    de_rr = 0
    for r in trains:
        for app, nb in r.sessions.items():
            if nb <= 0:
                continue

            # on met tout en RUN dans ce fallback
            row = next(a for a in APP_CATALOG if a["name"] == app)
            cpu_add = row["cpu"] * nb
            ram_add = row["ram"] * nb

            if row["layer"] == "MEC":
                idx = r.serving_bs if 0 <= r.serving_bs < len(servers["MEC"]) else 0
                sv = servers["MEC"][idx]
            else:
                idx = de_rr % len(servers["DE"])
                de_rr += 1
                sv = servers["DE"][idx]

            if sv.cpu_used + cpu_add <= sv.cpu_cap and sv.ram_used + ram_add <= sv.ram_cap:
                sv.run[app] = sv.run.get(app, 0) + nb
                sv.cpu_used += cpu_add
                sv.ram_used += ram_add


# ----------------------
# Simulation d’un scénario pour une politique
# ----------------------
def run_scenario(policy: str,
                 density: int,
                 v_kmh: float,
                 scen_csv_dir: str,
                 k_sleep_override: Optional[int] = None) -> Dict[str, Any]:
    """
    Exécute un scénario pour une politique donnée.
    Compatible avec Controller(policy) ou Controller(policy, density).
    Utilise les méthodes avancées du Controller si elles existent, sinon fallback simple.
    """

    # Trains & serveurs
    trains = gen_trains(density, v_kmh)
    servers = make_servers()

    # Contrôleur (support 1 ou 2 paramètres)
    try:
        ctrl = Controller(policy, density)  # versions riches
    except TypeError:
        ctrl = Controller(policy)           # versions simples

    # Override Pareto (si supporté)
    if hasattr(ctrl, "k_sleep_override"):
        ctrl.k_sleep_override = k_sleep_override

    # Init
    if hasattr(ctrl, "initial_place"):
        ctrl.initial_place(trains, servers)
    else:
        simple_rebuild_loads(servers, trains)

    # Debug : garantir les clés utilisées
    if not hasattr(ctrl, "debug") or not isinstance(ctrl.debug, dict):
        ctrl.debug = {}
    for k in ("handovers", "dup_triggers", "mecs_idle", "mecs_idle_forecast"):
        ctrl.debug.setdefault(k, [])

    for kslot in range(SLOTS):
        # 1) Mobilité (déplacement)
        for r in trains:
            r.step(DELTA_T)

        # 2) Compter les handovers POTENTIELS (ne PAS modifier serving_bs ici)
        handovers = 0
        for r in trains:
            nxt = nearest_bs(r.x + r.direction * r.v_ms * DELTA_T)[0]
            if nxt != r.serving_bs:
                handovers += 1
        ctrl.debug["handovers"].append(handovers)

        # 3) Tagging + placement (contrôleur ou fallback)
        if hasattr(ctrl, "tag_and_update") and hasattr(ctrl, "build_server_loads"):
            # Paramètres par politique
            if policy == "BL1":
                dup_fixed = 6.0
                adaptive = False
                dup_only_prio = False
                do_service_stb = False
                do_consolidate = False
                do_server_sleep = False

            elif policy == "BL2":
                dup_fixed = 0.0
                adaptive = True
                dup_only_prio = True
                do_service_stb = False
                do_consolidate = False
                do_server_sleep = False

            elif policy == "BL3":
                dup_fixed = 6.0
                adaptive = False
                dup_only_prio = False
                do_service_stb = True
                do_consolidate = False
                do_server_sleep = False

            elif policy == "PROP":
                dup_fixed = 0.0
                adaptive = True
                dup_only_prio = True
                do_service_stb = True
                do_consolidate = False  # <<< pas de consolidation/packing pour PROP
                do_server_sleep = True

            else:
                dup_fixed = 0.0
                adaptive = True
                dup_only_prio = True
                do_service_stb = False
                do_consolidate = False
                do_server_sleep = False

            # Tag + MAJ (le contrôleur met à jour serving_bs quand will_leave)
            ctrl.tag_and_update(trains, DELTA_T, dup_fixed, adaptive, dup_only_prio, do_service_stb)
            ctrl.build_server_loads(kslot, servers, trains, do_service_stb)

            # Consolidation (désactivée partout ici)
            if do_consolidate and hasattr(ctrl, "maybe_consolidate"):
                ctrl.maybe_consolidate(kslot, servers, trains)

            # Power state
            if do_server_sleep and hasattr(ctrl, "power_state"):
                ctrl.power_state(servers, trains)
            else:
                # Baselines : serveurs toujours ON
                for tier in TIERS:
                    for sv in servers[tier]:
                        sv.power_on = True
                ctrl.debug["mecs_idle_forecast"].append(0)

        else:
            # Fallback simple
            simple_rebuild_loads(servers, trains)
            for tier in TIERS:
                for sv in servers[tier]:
                    sv.power_on = True
            ctrl.debug["mecs_idle_forecast"].append(0)

        # 4) Occupancy
        if hasattr(ctrl, "record_occupancy"):
            ctrl.record_occupancy(kslot, trains)

        # 5) Énergie
        ctrl.energy_accounting(servers)

    # Harmoniser debug (longueur SLOTS)
    for key, arr in list(ctrl.debug.items()):
        if len(arr) < SLOTS:
            ctrl.debug[key] = arr + [0] * (SLOTS - len(arr))
        elif len(arr) > SLOTS:
            ctrl.debug[key] = arr[:SLOTS]

    # Séries nécessaires pour le DataFrame
    cpu_cap_on_ts = np.array(getattr(ctrl, "powered_cpu_cap_ts", [np.nan]*SLOTS))
    cpu_use_ts = np.array(getattr(ctrl, "cpu_use", [0.0]*SLOTS))
    energy_static = np.array(getattr(ctrl, "energy_static", [0.0]*SLOTS))

    df = pd.DataFrame({
        "slot": np.arange(SLOTS),
        "E_static": energy_static,
        "E_dyn": getattr(ctrl, "energy_dyn", [0.0]*SLOTS),
        "E_ctx": getattr(ctrl, "energy_ctx", [0.0]*SLOTS),  # total = E_sw + E_ctx_mob
        "E_sw": getattr(ctrl, "energy_sw_ts", [0.0]*SLOTS),
        "E_ctx_mob": getattr(ctrl, "energy_ctxm_ts", [0.0]*SLOTS),
        "E_total": getattr(ctrl, "energy_total", [0.0]*SLOTS),

        # USE
        "CPU": cpu_use_ts,
        "RAM": getattr(ctrl, "ram_use", [0.0]*SLOTS),

        # DEMAND
        "CPU_demand": getattr(ctrl, "cpu_demand", [0.0]*SLOTS),
        "RAM_demand": getattr(ctrl, "ram_demand", [0.0]*SLOTS),

        # décompositions (DEMAND)
        "CPU_run": getattr(ctrl, "cpu_run_ts", [0.0]*SLOTS),
        "CPU_dup": getattr(ctrl, "cpu_dup_ts", [0.0]*SLOTS),
        "RAM_run": getattr(ctrl, "ram_run_ts", [0.0]*SLOTS),
        "RAM_dup": getattr(ctrl, "ram_dup_ts", [0.0]*SLOTS),

        # capacité alimentée
        "CPU_cap_on": cpu_cap_on_ts,
        "RAM_cap_on": getattr(ctrl, "powered_ram_cap_ts", [np.nan]*SLOTS),

        # indicateurs dérivés
        "Util_USE": (cpu_use_ts / np.maximum(1e-9, cpu_cap_on_ts)),
        "E_static_per_cap": (energy_static / np.maximum(1e-9, cpu_cap_on_ts)),

        "servers_on": getattr(ctrl, "servers_on", [0]*SLOTS),
        "policy": policy,
        "density": density,
        "speed_kmh": v_kmh
    })

    dup_durations = np.array(getattr(ctrl, "dup_durations", []), dtype=float)
    df_dup = pd.DataFrame({"dup_durations": dup_durations}) if dup_durations.size > 0 else pd.DataFrame(columns=["dup_durations"])

    df_dbg = pd.DataFrame(ctrl.debug)
    df_dbg["policy"] = policy
    df_dbg["density"] = density
    df_dbg["speed_kmh"] = v_kmh
    df_dbg["slot"] = np.arange(SLOTS)

    return {
        "df": df,
        "df_dup": df_dup,
        "df_dbg": df_dbg,
        "dup_durations": dup_durations,
        "bs_occupancy": getattr(ctrl, "bs_occupancy", np.zeros((SLOTS, N_BS)))
    }

