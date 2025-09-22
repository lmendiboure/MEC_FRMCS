# -*- coding: utf-8 -*-
import os
import numpy as np

# -----------------------
# Conversion utilitaire
# -----------------------
KMH_TO_MS = 1000.0 / 3600.0   # 1 km/h = 0.27778 m/s

# -----------------------
# RNG / répétitions
# -----------------------
SEED0 = 42
R_REPEATS = 3                 # multi-runs pour lisser la variance
BOOTSTRAP_B = 800             # IC95 sur index énergie

# -----------------------
# Dossiers de sortie
# -----------------------
OUT_DIR = "./out"
AGG_CSV_DIR = os.path.join(OUT_DIR, "agg_csv")
AGG_FIG_DIR = os.path.join(OUT_DIR, "agg_figs")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(AGG_CSV_DIR, exist_ok=True)
os.makedirs(AGG_FIG_DIR, exist_ok=True)

# -----------------------
# Scénarios
# -----------------------
DENSITIES = [2, 4, 5]         # trains par BS
SPEEDS    = [30, 50, 80]      # km/h
POLICIES  = ["BL1", "BL2", "BL3", "PROP"]
PARETO_K_VALUES = [1, 2, 3]

# -----------------------
# Timeline
# -----------------------
SLOTS   = 360                  # durée étendue (meilleure différenciation)
DELTA_T = 1.0                  # durée d’un slot (unités arbitraires)

# -----------------------
# Topologie radio
# -----------------------
N_BS = 10
TRACK_LENGTH_M = 20_000
BS_POS = np.linspace(0, TRACK_LENGTH_M, N_BS)
CELL_RADIUS = TRACK_LENGTH_M / (2 * N_BS) * 1.2  # recouvrement léger

# -----------------------
# Tiers/serveurs
# -----------------------
TIERS = ["MEC", "DE"]
SERVERS_PER_TIER = {"MEC": N_BS, "DE": 3}
SERVER_CAP = {
    "MEC": {"cpu": 64, "ram": 256, "sto": 2000},
    "DE":  {"cpu": 96, "ram": 384, "sto": 4000},
}

# -----------------------
# Puissances (W) et transitions (J)
# -> réglages plus réalistes pour éviter une base trop basse tout en
#    récompensant la mise en veille
# -----------------------
P_ACT = {"MEC": 280, "DE": 350}    # puissance active
P_SLP = {"MEC": 90,  "DE": 120}    # veille ~30-35% de P_ACT
E_SW  = {"MEC": 350, "DE": 450}    # coût de réveil
TAU_IDLE = 4.0                     # slots d’inactivité avant dodo (référence)

# -----------------------
# Catalogue d’applications
# -----------------------
APP_CATALOG = [
    # Critiques (FRMCS/ATO)
    {"name": "ETCS-CTRL", "cls": "crit", "layer": "MEC", "cpu": 4.0, "ram": 8.0,  "dup_budget": 5.0},
    {"name": "ATO-LOOP",  "cls": "crit", "layer": "MEC", "cpu": 5.0, "ram": 6.0,  "dup_budget": 4.0},
    # Performance (vidéo, analytics)
    {"name": "CCTV-AN",   "cls": "perf", "layer": "MEC", "cpu": 6.0, "ram": 10.0, "dup_budget": 6.0},
    {"name": "DIAG-AN",   "cls": "perf", "layer": "DE",  "cpu": 8.0, "ram": 12.0, "dup_budget": 5.0},
    # Business (passagers)
    {"name": "WIFI-GW",   "cls": "bus",  "layer": "DE",  "cpu": 2.0, "ram": 4.0,  "dup_budget": 0.0},
    {"name": "INFOTAIN",  "cls": "bus",  "layer": "DE",  "cpu": 3.0, "ram": 6.0,  "dup_budget": 0.0},
    {"name": "IOT-MON",   "cls": "bus",  "layer": "MEC", "cpu": 1.0, "ram": 2.0,  "dup_budget": 0.0},
]

# -----------------------
# Poids énergétiques (J/slot)
# -----------------------
ALPHA_CPU = 2.5
ALPHA_RAM = 0.6
ALPHA_DUP_CPU = 2.0
ALPHA_DUP_RAM = 0.5
P_STB = 0.5   # standby plus réaliste (toujours << RUN)

# -----------------------
# Coûts de contexte (J par session)
# -----------------------
E_CTX = {
    "crit": 20.0,
    "perf": 16.0,
    "bus":  10.0
}

# -----------------------
# Sessions par train (moyennes) + jitter
# -----------------------
SESSIONS_MEAN = {
    "ETCS-CTRL": 1,
    "ATO-LOOP" : 1,
    "CCTV-AN"  : 3,
    "DIAG-AN"  : 2,
    "WIFI-GW"  : 25,
    "INFOTAIN" : 20,
    "IOT-MON"  : 50,
}
SESSIONS_JITTER = 0.20  # ±20 %

