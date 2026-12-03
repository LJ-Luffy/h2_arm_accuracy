"""H2 precision control. No hardware or physics engine imports at package import."""

from .model import ArmKinematics, TAU_MAX
from .controller import PrecisionController, Command
from .ik import solve_ik
from .trajectory import MinimumJerk, plan_approach

__all__ = [
    "ArmKinematics",
    "TAU_MAX",
    "PrecisionController",
    "Command",
    "solve_ik",
    "MinimumJerk",
    "plan_approach",
]
