"""Robot state tracker for ChatMover.

Tracks whether the robot is idle, in standby, listening, thinking, speaking,
or stopped so voice sessions and UI animations stay cleanly synchronized.
"""

from enum import Enum

from backend.utils.logger import get_logger

logger = get_logger(__name__)


class RobotState(str, Enum):
    """Valid operating states for the AI companion."""

    IDLE = "idle"
    STANDBY = "standby"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    STOPPED = "stopped"


_current_state: RobotState = RobotState.IDLE


def get_state() -> RobotState:
    """Return the robot's current state."""
    return _current_state


def set_state(new_state: RobotState) -> RobotState:
    """Update the robot's current state and log the transition."""
    global _current_state
    if not isinstance(new_state, RobotState):
        raise ValueError(f"Invalid robot state: {new_state}")
    if _current_state != new_state:
        logger.info("Robot state changed: %s -> %s", _current_state.value, new_state.value)
        _current_state = new_state
    return _current_state


def is_busy() -> bool:
    """Return True when the robot is actively listening, thinking, or speaking."""
    return _current_state in (
        RobotState.LISTENING,
        RobotState.THINKING,
        RobotState.SPEAKING,
    )


def reset_state() -> RobotState:
    """Reset the robot back to the IDLE state."""
    return set_state(RobotState.IDLE)
