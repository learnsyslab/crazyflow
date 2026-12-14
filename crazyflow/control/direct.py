"""Control interfaces that command the dynamics directly, without an onboard controller."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Callable

import jax.numpy as jnp

from crazyflow.control.core import Command, controllable
from crazyflow.dynamics.core import Dynamics
from crazyflow.exception import ConfigError
from crazyflow.utils import leaf_replace

if TYPE_CHECKING:
    from jax import Device

    from crazyflow.sim.data import SimData


ROTOR_VEL_FREQ = 500
"""Rate in Hz at which rotor velocity commands are applied, as in the firmware."""
ATTITUDE_FREQ = 100
"""Rate in Hz at which attitude commands are applied, as in the data the so_rpy models fit."""


class Direct(StrEnum):
    """Control interfaces that bypass the onboard controller."""

    rotor_vel = "direct.rotor_vel"
    """Rotor velocity control takes [w1, w2, w3, w4] in RPMs. Requires first principles dynamics.

    Note:
        Recommended frequency is >=500 Hz.
    """
    attitude = "direct.attitude"
    """Attitude control takes [roll, pitch, yaw, collective thrust]. Requires so_rpy dynamics.

    Note:
        Recommended frequency is >=100 Hz.
    """


def commit_cmd(data: SimData) -> SimData:
    """Pass the command to the dynamics at the rate of the control interface."""
    cmd = data.controls.controller_cmd
    mask = controllable(data.core.steps, data.core.freq, cmd.steps, cmd.freq)
    controls = leaf_replace(data.controls, mask, dynamics_cmd=cmd.cmd)
    cmd = leaf_replace(cmd, mask, steps=data.core.steps)
    return data.replace(controls=controls.replace(controller_cmd=cmd))


def build_control_fns(
    control: Direct, dynamics: Dynamics
) -> tuple[tuple[str, Callable[[SimData], SimData]], ...]:
    """Select the named control stages of a direct control interface.

    Raises:
        ConfigError: If the dynamics do not take the command of the control interface.
    """
    first_principles = dynamics == Dynamics.first_principles
    match control:
        case Direct.rotor_vel:
            if not first_principles:
                raise ConfigError(f"Control {control} requires first principles dynamics")
            return (("commit_rotor_vel", commit_cmd),)
        case Direct.attitude:
            if first_principles:
                raise ConfigError(f"Control {control} requires so_rpy dynamics")
            return (("commit_attitude", commit_cmd),)
        case _:
            raise NotImplementedError(f"Control {control} not implemented for Direct")


def build_control_data(
    control: Direct, n_worlds: int, n_drones: int, device: Device | None
) -> Command:
    """Create the command of a direct control interface."""
    freq = ROTOR_VEL_FREQ if control == Direct.rotor_vel else ATTITUDE_FREQ
    return Command.create(jnp.zeros((n_worlds, n_drones, 4), device=device), freq, device)
