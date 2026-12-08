"""3-Level Autonomy Policy enforcement (Invariant 8)."""

from enum import IntEnum


class AutonomyLevel(IntEnum):
    """Defines execution permission tiers for all A.I.V.E.R.A. actions."""

    LEVEL_0_READ_ONLY = 0  # Queries & screen explanation: executes automatically
    LEVEL_1_LOCAL_AUDIT = 1  # Launch apps, log BDT expenses, save memory: audit-logged
    LEVEL_2_CONFIRM_REQUIRED = 2  # Send email/msg, call, close unsaved, delete: explicit confirm


def requires_confirmation(level: AutonomyLevel) -> bool:
    """Return True if the action must pause for explicit user confirmation."""
    return level >= AutonomyLevel.LEVEL_2_CONFIRM_REQUIRED

