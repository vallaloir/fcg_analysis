from enum import Enum


class Phase(Enum):
    Train = 1
    Validation = 2
    Test = 3


class Task(Enum):
    Cardiac = ("S1", "S2")
    Respiratory = ("inspiration", "expiration")


class Device(Enum):
    PZT = "PZT"
    PVDF = "PVDF"  # For now, unused
