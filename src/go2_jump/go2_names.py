"""Coordinate order shared by the optimizer and simulator."""

LEGS = ("FL", "FR", "RL", "RR")
LINKS = ["base_link"] + [
    f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf")
]
JOINTS = [name + "_joint" for name in LINKS[1:]]
