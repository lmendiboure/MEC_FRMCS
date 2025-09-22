from dataclasses import dataclass, field
from typing import Dict
from .config import TRACK_LENGTH_M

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
            self.x = -self.x; self.direction = +1
        elif self.x > TRACK_LENGTH_M:
            self.x = 2*TRACK_LENGTH_M - self.x; self.direction = -1

@dataclass
class Server:
    tier: str
    index: int
    cpu_cap: float
    ram_cap: float
    sto_cap: float
    cpu_used: float = 0.0
    ram_used: float = 0.0
    run: Dict[str, int] = field(default_factory=dict)  # app -> nb
    dup: Dict[str, int] = field(default_factory=dict)  # app -> nb
    stb: Dict[str, int] = field(default_factory=dict)  # app -> nb
    idle_timer: float = 0.0
    power_on: bool = True
    prev_power_on: bool = True
    recently_used: int = -1

    def reset_slot(self):
        self.cpu_used = 0.0
        self.ram_used = 0.0
        self.run.clear()
        self.dup.clear()
        self.stb.clear()

