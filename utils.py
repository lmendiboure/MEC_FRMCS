import numpy as np
from .config import KMH_TO_MS, BS_POS, CELL_RADIUS

def kmh_to_ms(v):
    return v * KMH_TO_MS

def nearest_bs(x):
    idx = int(np.argmin(np.abs(BS_POS - x)))
    return idx, BS_POS[idx]

def within_cell(x, bs_index):
    return abs(x - BS_POS[bs_index]) <= CELL_RADIUS

