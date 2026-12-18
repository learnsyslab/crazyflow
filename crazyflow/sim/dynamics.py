"""Wrappers around the drone dynamics for `Data` compatibility."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from crazyflow.dynamics import first_principles, so_rpy, so_rpy_rotor, so_rpy_rotor_drag
from crazyflow.sim.data import Derivatives

if TYPE_CHECKING:
    from crazyflow.sim.data import Data


def first_principles_dynamics(data: Data) -> Derivatives:
    """Wrap the first principles dynamics."""
    params: first_principles.Params = data.params
    _, _, acc, ang_acc, rotor_acc = first_principles.dynamics(
        pos=data.drones.pos,
        quat=data.drones.quat,
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        cmd=data.controls.rotor_vel,
        rotor_vel=data.drones.rotor_vel,
        dist_f=data.drones.force,
        dist_t=data.drones.torque,
        **params.__dict__,
    )
    return Derivatives(
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        acc=acc,
        ang_acc=ang_acc,
        rotor_acc=rotor_acc,
    )


def so_rpy_dynamics(data: Data) -> Derivatives:
    """Wrap the so_rpy dynamics."""
    params: so_rpy.Params = data.params
    _, _, acc, ang_acc = so_rpy.dynamics(
        pos=data.drones.pos,
        quat=data.drones.quat,
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        cmd=data.controls.attitude.cmd,
        dist_f=data.drones.force,
        dist_t=data.drones.torque,
        **params.__dict__,
    )
    rotor_acc = jnp.zeros_like(data.drones.rotor_vel)
    return Derivatives(
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        acc=acc,
        ang_acc=ang_acc,
        rotor_acc=rotor_acc,
    )


def so_rpy_rotor_dynamics(data: Data) -> Derivatives:
    """Wrap the so_rpy_rotor dynamics."""
    params: so_rpy_rotor.Params = data.params
    _, _, acc, ang_acc, rotor_acc = so_rpy_rotor.dynamics(
        pos=data.drones.pos,
        quat=data.drones.quat,
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        rotor_vel=data.drones.rotor_vel,
        cmd=data.controls.attitude.cmd,
        dist_f=data.drones.force,
        dist_t=data.drones.torque,
        **params.__dict__,
    )
    return Derivatives(
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        acc=acc,
        ang_acc=ang_acc,
        rotor_acc=rotor_acc,
    )


def so_rpy_rotor_drag_dynamics(data: Data) -> Derivatives:
    """Wrap the so_rpy_rotor_drag dynamics."""
    params: so_rpy_rotor_drag.Params = data.params
    _, _, acc, ang_acc, rotor_acc = so_rpy_rotor_drag.dynamics(
        pos=data.drones.pos,
        quat=data.drones.quat,
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        cmd=data.controls.attitude.cmd,
        rotor_vel=data.drones.rotor_vel,
        dist_f=data.drones.force,
        dist_t=data.drones.torque,
        **params.__dict__,
    )
    return Derivatives(
        vel=data.drones.vel,
        ang_vel=data.drones.ang_vel,
        acc=acc,
        ang_acc=ang_acc,
        rotor_acc=rotor_acc,
    )
