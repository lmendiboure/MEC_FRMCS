# rail_eval/controller.py
# -*- coding: utf-8 -*-
from typing import Dict, List, Tuple
import math
import numpy as np

from .config import (
    DELTA_T, TIERS,
    ALPHA_CPU, ALPHA_RAM, ALPHA_DUP_CPU, ALPHA_DUP_RAM, P_STB,
    P_ACT, P_SLP, E_SW, E_CTX,
    APP_CATALOG, TAU_IDLE,
    N_BS, BS_POS, CELL_RADIUS
)

# ---------- helpers ----------

def app_row_by_name(app: str):
    return next(a for a in APP_CATALOG if a["name"] == app)

def nearest_bs(x: float):
    idx = int(np.argmin(np.abs(BS_POS - x)))
    return idx, BS_POS[idx]

def within_cell(x: float, bs_index: int) -> bool:
    return abs(x - BS_POS[bs_index]) <= CELL_RADIUS

# ---------- Controller ----------

class Controller:
    """
    Politiques fidèles au cahier des charges, sans packing ni consolidation :
      - BL1: dup fixe (toutes), pas de veille (apps ni serveurs)
      - BL2: dup adaptative (prioritaire), pas de veille
      - BL3: dup fixe (toutes) + STB apps, serveurs toujours ON
      - PROP: dup adaptative (prioritaire) + STB apps + SLEEP serveurs (break-even + anti-flap + min ON/OFF)
    """
    # Inertie (persistance après disparition de la demande)
    LINGER_SLOTS = 4

    # Anti-flap / veille serveurs (PROP uniquement)
    SLEEP_IDLE_SLOTS   = max(2, int(TAU_IDLE))   # slots d'inactivité avant éligibilité
    MIN_ON_SLOTS       = 6                       # rester allumé au moins N slots
    MIN_OFF_SLOTS      = 6                       # rester endormi au moins N slots
    SLEEP_K_BREAK_EVEN = 1.3                     # base (majorée si HO faible)

    def __init__(self, policy_name: str, density: int = None):
        self.policy = policy_name
        self.density = density

        # timeseries énergie
        self.energy_static: List[float] = []
        self.energy_dyn:    List[float] = []
        self.energy_ctx:    List[float] = []
        self.energy_total:  List[float] = []

        # USE/DEMAND
        self.cpu_use:   List[float] = []
        self.ram_use:   List[float] = []
        self.cpu_demand:List[float] = []
        self.ram_demand:List[float] = []

        # décompositions DEMAND
        self.cpu_run_ts: List[float] = []
        self.cpu_dup_ts: List[float] = []
        self.ram_run_ts: List[float] = []
        self.ram_dup_ts: List[float] = []

        # état serveurs
        self.servers_on: List[int] = []
        self.powered_cpu_cap_ts: List[float] = []
        self.powered_ram_cap_ts: List[float] = []

        # split contexte
        self.energy_sw_ts:   List[float] = []
        self.energy_ctxm_ts: List[float] = []

        # coûts ponctuels (dup/mig)
        self.ctx_events_buffer: List[float] = []

        # debug
        self.debug = {
            "policy": [],
            "slot": [],
            "handovers": [],
            "dup_triggers": [],
        }

        # timers duplication: (tier, idx, app) -> (nb, rem_slots)
        self.dup_timers: Dict[Tuple[str,int,str], Tuple[int,int]] = {}

        # inertie par serveur/app
        self.prev_run_map: Dict[Tuple[str,int], Dict[str,int]] = {}
        self.linger_cnt:   Dict[Tuple[str,int,str], int] = {}

        # sleep (PROP) : compteurs ON/OFF + idle
        self._on_timer:  Dict[Tuple[str,int], int] = {}
        self._off_timer: Dict[Tuple[str,int], int] = {}

        # occupancy mémoire
        self.bs_occupancy = None

        # override K (si Pareto)
        self.k_sleep_override = None

    # ---------- API sim.py ----------

    def initial_place(self, trains, servers):
        for tier in TIERS:
            for sv in servers[tier]:
                sv.power_on = True
                sv.prev_power_on = True
                sv.idle_timer = 0.0
                self._on_timer[(tier, sv.index)]  = 1
                self._off_timer[(tier, sv.index)] = 0

    def tag_ctx_event(self, cls: str, n: int):
        self.ctx_events_buffer.append(E_CTX[cls] * n)

    def tag_and_update(self, trains, dt: float,
                       dup_fixed: float, adaptive: bool,
                       dup_only_prio: bool, do_service_stb: bool):
        """
        Actions par train/app :
          - ALWAYS: "run_here" (host courant) pour nb sessions
          - IF HO imminent:
              - "dup_to" (host cible) si classe prioritaire (ou toutes si BL1/BL3)
              - sinon "mig_bus" (BUS) => coût contexte instantané
        """
        self._actions = []
        prioclasses = {"crit", "perf"} if dup_only_prio else {"crit", "perf", "bus"}
        dup_triggers = 0

        for r in trains:
            x_pred = r.x + r.direction * r.v_ms * dt
            will_leave = not within_cell(x_pred, r.serving_bs)
            next_bs = r.serving_bs
            if will_leave:
                next_bs, _ = nearest_bs(x_pred)

            for arow in APP_CATALOG:
                app = arow["name"]
                nb  = r.sessions.get(app, 0)
                if nb <= 0:
                    continue

                # RUN ici au slot k (toujours), sur MEC du BS si layer MEC, sinon DE
                self._actions.append(("run_here", arow, r.serving_bs, nb))

                if will_leave:
                    if arow["cls"] in prioclasses:
                        # fenêtre duplicative
                        if adaptive:
                            timer_s = min(arow["dup_budget"], 2.0)  # adaptation réaliste (cap 2s)
                        else:
                            timer_s = dup_fixed
                        if timer_s > 0:
                            self._actions.append(("dup_to", arow, next_bs, nb, timer_s))
                            dup_triggers += nb
                    elif arow["cls"] == "bus":
                        # migration business (pas de DUP) : coût contexte une fois
                        self._actions.append(("mig_bus", arow, next_bs, nb))
                        self.tag_ctx_event(arow["cls"], nb)

            # mise à jour attachement pour k+1
            if will_leave:
                r.serving_bs = next_bs

        self.debug["dup_triggers"].append(dup_triggers)

    def _apply_dup_timers(self, servers):
        # Applique dup actifs (décrément), ajoute charge dup sur le serveur visé
        to_del = []
        for key, (nb, rem) in list(self.dup_timers.items()):
            tier, idx, app = key
            sv = servers[tier][idx]
            row = app_row_by_name(app)
            sv.dup[app] = sv.dup.get(app, 0) + nb
            sv.cpu_used += row["cpu"] * nb
            sv.ram_used += row["ram"] * nb
            sv.power_on = True
            rem -= 1
            if rem <= 0:
                to_del.append(key)
            else:
                self.dup_timers[key] = (nb, rem)
        for key in to_del:
            self.dup_timers.pop(key, None)

    def build_server_loads(self, k: int, servers, trains, do_service_stb: bool):
        # Reset slot
        for tier in TIERS:
            for sv in servers[tier]:
                sv.cpu_used = 0.0
                sv.ram_used = 0.0
                sv.run = {}
                sv.dup = {}
                sv.stb = {}

        # 1) RUN ici (placement local, aucun packing)
        for action in self._actions:
            if action[0] != "run_here":
                continue
            _, arow, host_bs, nb = action
            if arow["layer"] == "MEC":
                idx = int(np.clip(host_bs, 0, len(servers["MEC"]) - 1))
                sv = servers["MEC"][idx]
            else:
                # DE: on parcourt les hôtes DE dans l'ordre, premier qui rentre
                sv = None
                for tsv in servers["DE"]:
                    if (tsv.cpu_used + arow["cpu"]*nb <= tsv.cpu_cap) and (tsv.ram_used + arow["ram"]*nb <= tsv.ram_cap):
                        sv = tsv; break
                if sv is None:
                    sv = servers["DE"][0]  # overflow improbable
            sv.run[arow["name"]] = sv.run.get(arow["name"], 0) + nb
            sv.cpu_used += arow["cpu"] * nb
            sv.ram_used += arow["ram"] * nb
            sv.power_on = True

        # 2) Armement des DUP (timers) — on choisit la cible MEC/DE locale (aucun packing)
        for action in self._actions:
            if action[0] != "dup_to":
                continue
            _, arow, target_bs, nb, timer_s = action
            nslots = max(1, int(math.ceil(timer_s / DELTA_T)))
            if arow["layer"] == "MEC":
                idx = int(np.clip(target_bs, 0, len(servers["MEC"]) - 1))
                key = ("MEC", idx, arow["name"])
            else:
                # DE: premier hôte qui rentre
                didx = 0
                for i, tsv in enumerate(servers["DE"]):
                    if (tsv.cpu_used + arow["cpu"]*nb <= tsv.cpu_cap) and (tsv.ram_used + arow["ram"]*nb <= tsv.ram_cap):
                        didx = i; break
                key = ("DE", didx, arow["name"])
            old = self.dup_timers.get(key)
            if old:
                nb_old, rem_old = old
                self.dup_timers[key] = (nb_old + nb, max(rem_old, nslots))
            else:
                self.dup_timers[key] = (nb, nslots)
            # coût contexte au déclenchement (une fois)
            self.tag_ctx_event(arow["cls"], nb)

        # 3) Appliquer les DUP actifs ce slot
        self._apply_dup_timers(servers)

        # 4) Inertie (RUN -> RUN ou STB, selon policy)
        for tier in TIERS:
            for idx, sv in enumerate(servers[tier]):
                prev = self.prev_run_map.get((tier, idx), {})
                cur  = sv.run
                for app, nb_prev in prev.items():
                    if app in cur:
                        self.linger_cnt.pop((tier, idx, app), None)
                        continue
                    left = self.linger_cnt.get((tier, idx, app), self.LINGER_SLOTS)
                    row = app_row_by_name(app)
                    if left > 0:
                        if do_service_stb:
                            sv.stb[app] = sv.stb.get(app, 0) + 1
                        else:
                            # prolonger en RUN si capacité
                            if sv.cpu_used + row["cpu"]*nb_prev <= sv.cpu_cap and sv.ram_used + row["ram"]*nb_prev <= sv.ram_cap:
                                sv.run[app] = sv.run.get(app, 0) + nb_prev
                                sv.cpu_used += row["cpu"] * nb_prev
                                sv.ram_used += row["ram"] * nb_prev
                                sv.power_on = True
                        self.linger_cnt[(tier, idx, app)] = left - 1
                    else:
                        self.linger_cnt.pop((tier, idx, app), None)

        # 5) mémoriser les RUN de ce slot pour l’inertie du prochain
        self.prev_run_map = {}
        for tier in TIERS:
            for idx, sv in enumerate(servers[tier]):
                self.prev_run_map[(tier, idx)] = dict(sv.run)

    def maybe_consolidate(self, k: int, servers, trains):
        # AUCUNE consolidation dans ce modèle (exigence « pas de packing »)
        return

    def power_state(self, servers, trains):
        """
        PROP uniquement : OFF si (i) pas de RUN/DUP, (ii) idle >= seuil,
        (iii) break-even avec anti-flap, (iv) min ON/OFF respectés.
        Les autres politiques gardent les serveurs ON.
        """
        if self.policy != "PROP":
            for tier in TIERS:
                for sv in servers[tier]:
                    sv.power_on = True
            return

        recent_ho = np.mean(self.debug.get("handovers", [0])[-10:]) if self.debug.get("handovers") else 0.0
        base_K = self.k_sleep_override if (self.k_sleep_override is not None) else self.SLEEP_K_BREAK_EVEN
        # un peu plus conservateur si HO faible
        K = base_K * (1.5 if recent_ho < 0.5 else (1.2 if recent_ho < 1.0 else 1.0))

        for tier in TIERS:
            for sv in servers[tier]:
                key = (tier, sv.index)
                has_payload = (sv.cpu_used > 0 or sv.ram_used > 0)  # STB ne compte pas

                # timers ON/OFF
                if sv.power_on:
                    self._on_timer[key]  = self._on_timer.get(key, 0) + 1
                    self._off_timer[key] = 0
                else:
                    self._off_timer[key] = self._off_timer.get(key, 0) + 1
                    self._on_timer[key]  = 0

                # idle
                if not has_payload:
                    sv.idle_timer = getattr(sv, "idle_timer", 0.0) + 1.0
                else:
                    sv.idle_timer = 0.0

                # décision
                if not has_payload:
                    if sv.power_on:
                        sav_per_slot = (P_ACT[tier] - P_SLP[tier]) * DELTA_T
                        if (sv.idle_timer >= self.SLEEP_IDLE_SLOTS) and (self._on_timer[key] >= self.MIN_ON_SLOTS) and (sav_per_slot * sv.idle_timer * K >= E_SW[tier]):
                            sv.power_on = False
                            self._off_timer[key] = 1
                            self._on_timer[key]  = 0
                    else:
                        # déjà OFF : rester OFF pendant min OFF
                        if self._off_timer[key] < self.MIN_OFF_SLOTS:
                            sv.power_on = False
                else:
                    sv.power_on = True
                    self._on_timer[key] = max(1, self._on_timer.get(key, 0))
                    self._off_timer[key] = 0

    def record_occupancy(self, slot_idx: int, trains):
        if self.bs_occupancy is None:
            self.bs_occupancy = np.zeros((0, N_BS), dtype=float)
        if self.bs_occupancy.shape[0] <= slot_idx:
            new = np.zeros((slot_idx - self.bs_occupancy.shape[0] + 1, N_BS), dtype=float)
            self.bs_occupancy = np.vstack([self.bs_occupancy, new])
        counts = np.zeros(N_BS, dtype=int)
        for r in trains:
            counts[r.serving_bs] += 1
        self.bs_occupancy[slot_idx, :] = counts

    # ---------- Énergie & métriques ----------

    def energy_accounting(self, servers: Dict[str, List]):
        e_stat = 0.0
        e_dyn  = 0.0
        e_sw   = 0.0
        e_ctxm = 0.0

        cpu_demand_total = 0.0
        ram_demand_total = 0.0
        cpu_run = cpu_dup = 0.0
        ram_run = ram_dup = 0.0

        cpu_use_total = 0.0
        ram_use_total = 0.0

        powered_cpu_capacity = 0.0
        powered_ram_capacity = 0.0
        on_count = 0

        for tier in TIERS:
            for sv in servers[tier]:
                # réveil ?
                if sv.power_on and (not getattr(sv, "prev_power_on", True)):
                    e_sw += E_SW[tier]

                # capacité alimentée
                if sv.power_on:
                    on_count += 1
                    powered_cpu_capacity += sv.cpu_cap
                    powered_ram_capacity += sv.ram_cap

                # statique
                e_stat += (P_ACT[tier] if sv.power_on else P_SLP[tier]) * DELTA_T

                # dynamiques + DEMAND
                for app, nb in sv.run.items():
                    row = app_row_by_name(app)
                    e_dyn += nb * (ALPHA_CPU * row["cpu"] + ALPHA_RAM * row["ram"]) * DELTA_T
                    cpu_run += row["cpu"] * nb; ram_run += row["ram"] * nb
                for app, nb in sv.dup.items():
                    row = app_row_by_name(app)
                    e_dyn += nb * (ALPHA_DUP_CPU * row["cpu"] + ALPHA_DUP_RAM * row["ram"]) * DELTA_T
                    cpu_dup += row["cpu"] * nb; ram_dup += row["ram"] * nb
                for app, nb in sv.stb.items():
                    e_dyn += nb * P_STB * DELTA_T

                # accumulate demand
                cpu_demand_total += sv.cpu_used
                ram_demand_total += sv.ram_used

                # USE (si ON)
                if sv.power_on:
                    cpu_use_total += sv.cpu_used
                    ram_use_total += sv.ram_used

                sv.prev_power_on = sv.power_on

        # contexte (dup/mig) déclenchés ce slot
        slot_ctx = sum(self.ctx_events_buffer) if self.ctx_events_buffer else 0.0
        e_ctxm += slot_ctx
        self.ctx_events_buffer.clear()

        # push timeseries
        self.energy_static.append(e_stat)
        self.energy_dyn.append(e_dyn)
        self.energy_ctx.append(e_sw + e_ctxm)
        self.energy_total.append(e_stat + e_dyn + e_sw + e_ctxm)

        self.cpu_use.append(cpu_use_total)
        self.ram_use.append(ram_use_total)
        self.cpu_demand.append(cpu_demand_total)
        self.ram_demand.append(ram_demand_total)
        self.cpu_run_ts.append(cpu_run)
        self.cpu_dup_ts.append(cpu_dup)
        self.ram_run_ts.append(ram_run)
        self.ram_dup_ts.append(ram_dup)
        self.servers_on.append(on_count)

        self.energy_sw_ts.append(e_sw)
        self.energy_ctxm_ts.append(e_ctxm)
        self.powered_cpu_cap_ts.append(powered_cpu_capacity)
        self.powered_ram_cap_ts.append(powered_ram_capacity)

