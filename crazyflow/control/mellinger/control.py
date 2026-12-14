"""Mellinger controller reimplementation based on the Crazyflie firmware.

The controller is split into three pure functions that form a pipeline:
``state2attitude`` → ``attitude2force_torque`` → ``force_torque2rotor_vel``.
Each stage can be used independently or chained together to produce per-motor
RPM commands from a full-state setpoint. ``body_rate2force_torque`` replaces
the second stage for body rate setpoints.

Reference: D. Mellinger and V. Kumar, "Minimum snap trajectory generation and
control for quadrotors", ICRA 2011.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Callable

import array_api_extra as xpx
import jax.numpy as jnp
from array_api_compat import array_namespace
from flax.struct import dataclass, field
from scipy.spatial.transform import Rotation as R

from crazyflow.control.core import Command, ControlData, controllable, load_fn_params
from crazyflow.control.transform import force2pwm, motor_force2rotor_vel, pwm2force
from crazyflow.dynamics.core import Dynamics
from crazyflow.exception import ConfigError
from crazyflow.utils import CORE_NDIM_KEY, leaf_replace

if TYPE_CHECKING:
    from jax import Device

    from crazyflow._typing import Array  # To be changed to array_api_typing later
    from crazyflow.sim.data import SimData


class Mellinger(StrEnum):
    """Control interfaces of the Mellinger controller."""

    state = "mellinger.state"
    """State control takes [x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz].

    Note:
        Recommended frequency is >=20 Hz.

    Warning:
        Only the yaw of the attitude quaternion is used, as in the firmware. The so_rpy family
        ignores the body rate setpoint.
    """
    attitude = "mellinger.attitude"
    """Attitude control takes [roll, pitch, yaw, collective thrust].

    Note:
        Recommended frequency is >=100 Hz.
    """
    body_rate = "mellinger.body_rate"
    """Body rate control takes [wx, wy, wz, collective thrust].

    Note:
        Recommended frequency is >=200 Hz.
    """
    force_torque = "mellinger.force_torque"
    """Force and torque control takes [fc, tx, ty, tz].

    Note:
        Recommended frequency is >=500 Hz.
    """
    default = attitude


STATE_FREQ = 100
"""Rate of the state loop in Hz, as in the crazyflie firmware."""
ATTITUDE_FREQ = 500
"""Rate of the attitude loop in Hz, as in the crazyflie firmware."""
BODY_RATE_FREQ = 500
"""Rate of the body rate loop in Hz, as in the crazyflie firmware."""
FORCE_TORQUE_FREQ = 500
"""Rate of the force and torque loop in Hz, as in the crazyflie firmware."""


def state2attitude(
    pos: Array,
    quat: Array,
    vel: Array,
    cmd: Array,
    pos_err_i: Array | None = None,
    ctrl_freq: float = 100,
    *,
    mass: float,
    kp: Array,
    kd: Array,
    ki: Array,
    gravity_vec: Array,
    mass_thrust: float,
    int_err_max: Array,
    thrust_max: float,
    pwm_max: float,
) -> tuple[Array, Array]:
    """Compute the positional part of the mellinger controller.

    All controllers are implemented as pure functions. Therefore, integral errors have to be passed
    as an argument and returned as well.

    Args:
        pos: Drone position with shape (..., 3).
        quat: Drone orientation as xyzw quaternion with shape (..., 4).
        vel: Drone velocity with shape (..., 3).
        cmd: Full state command in SI units with shape (..., 16). The entries are
            [x, y, z, vx, vy, vz, ax, ay, az, qx, qy, qz, qw, wx, wy, wz]. Only the yaw of the
            attitude quaternion is used. The body rates are forwarded to the attitude controller.
        pos_err_i: Position integral error (..., 3) from the previous call. If None, it is
            initialised to zero.
        ctrl_freq: Control frequency in Hz
        mass: Drone mass used for calculations in the controller in kg.
        kp: Proportional gain for the position controller with shape (3,).
        kd: Derivative gain for the position controller with shape (3,).
        ki: Integral gain for the position controller with shape (3,).
        gravity_vec: Gravity vector with shape (3,). We assume gravity to be in the negative z
            direction. E.g., [0, 0, -9.81].
        mass_thrust: Conversion factor from thrust to PWM.
        int_err_max: Range of the integral error with shape (3,). i_range in the firmware.
        thrust_max: Maximum thrust in N.
        pwm_max: Maximum PWM value.

    Returns:
        The RPY collective thrust command [rad, rad, rad, N], and the integral error of the position
        controller.
    """
    xp = array_namespace(pos)

    setpoint_pos = cmd[..., 0:3]
    setpoint_vel = cmd[..., 3:6]
    setpoint_acc = cmd[..., 6:9]
    setpoint_quat = cmd[..., 9:13]
    dt = 1 / ctrl_freq
    # From firmware controller_mellinger
    pos_err = setpoint_pos - pos  # l. 145 Position Error (ep)
    vel_err = setpoint_vel - vel  # l. 148 Velocity Error (ev)
    # l.151 ff Integral Error
    pos_err_i = xp.zeros_like(pos) if pos_err_i is None else pos_err_i
    pos_err_i = xp.clip(pos_err_i + pos_err * dt, -int_err_max, int_err_max)
    # l. 161 Desired thrust [F_des]
    # => only one case here, since setpoint is always in absolute mode
    # Note: since we've defined the gravity in z direction, a "-" needs to be added
    target_thrust = (
        mass * (setpoint_acc - gravity_vec) + kp * pos_err + kd * vel_err + ki * pos_err_i
    )
    # l. 178 Rate-controlled YAW is moving YAW angle setpoint
    # => only one case here, since the setpoint is always in absolute mode
    desired_yaw = R.from_quat(setpoint_quat).as_euler("xyz", suppress_warnings=True)[..., 2]
    # l. 189 Z-Axis [zB]
    rot = R.from_quat(quat).as_matrix()
    z_axis = rot[..., -1]  # 3rd column or roation matrix is z axis
    # l. 194 yaw correction (only if position control is not used)
    # => skipped since we always use position control here

    # l. 204 Current thrust [F]
    # Taking the dot product of the last axis:
    current_thrust = xp.vecdot(target_thrust, z_axis, axis=-1)
    # l. 207 Calculate axis [zB_des]
    z_axis_desired = target_thrust / xp.linalg.vector_norm(target_thrust, axis=-1, keepdims=True)
    # l. 210 [xC_des]
    # x_axis_desired = z_axis_desired x [sin(yaw), cos(yaw), 0]^T
    x_c_des_x = xp.cos(desired_yaw)
    x_c_des_y = xp.sin(desired_yaw)
    x_c_des_z = xp.zeros_like(x_c_des_x)
    x_c_des = xp.stack((x_c_des_x, x_c_des_y, x_c_des_z), axis=-1)
    # [yB_des]
    y_axis_desired = xp.linalg.cross(z_axis_desired, x_c_des)
    y_axis_desired = y_axis_desired / xp.linalg.vector_norm(y_axis_desired, axis=-1, keepdims=True)
    # [xB_des]
    x_axis_desired = xp.linalg.cross(y_axis_desired, z_axis_desired)
    # converting desired axis to rotation matrix and then to RPY.
    matrix = xp.stack((x_axis_desired, y_axis_desired, z_axis_desired), axis=-1)
    # l. 220 [eR] The mellinger controller now continues with the attitude controller. However, we
    # decouple the attitude controller from the state controller. We therefore stop here and
    # continue the computation in the attitude2force_torque controller. The conversion to RPY is
    # necessary to pass the command to the attitude2force_torque controller in the correct format.
    #
    # safety: assume_valid is okay here because we just constructed the rotation matrix from
    # orthonormal vectors
    command_RPY = R.from_matrix(matrix, assume_valid=True).as_euler(
        "xyz", degrees=False, suppress_warnings=True
    )
    # l. 283 [control_thrust]
    # The firmware returns thrust in PWM, but we want to stay in SI units. The conversion from
    # thrust to PWM uses a mass_thrust parameter, which is a constant converting thrust values to
    # PWMs. This transformation changes the thrust value, because it is fixed to a specific value
    # instead of dynamically scaling with the mass parameter of the controller! Hence, we include
    # this conversion here and thus effectively rescale the thrust slightly. The conversion below
    # maps thrust -> PWM -> rescaled thrust.
    thrust = pwm2force(mass_thrust * current_thrust, thrust_max * 4, pwm_max)
    command_rpyt = xp.concat((command_RPY, thrust[..., None]), axis=-1)
    # l. 325 [controllerMellingerReset]
    pos_err_i = xp.where((current_thrust > 0)[..., None], pos_err_i, 0.0)
    return command_rpyt, pos_err_i


def attitude2force_torque(
    quat: Array,
    ang_vel: Array,
    cmd: Array,
    prev_ang_vel: Array | None = None,
    rot_err_i: Array | None = None,
    ctrl_freq: int = 500,
    *,
    kR: Array,
    kw: Array,
    ki_m: Array,
    kd_omega: Array,
    int_err_max: Array,
    torque_pwm_max: Array,
    thrust_max: float,
    pwm_max: float,
    L: float,
    thrust2torque: float,
    mixing_matrix: Array,
) -> tuple[Array, Array, Array]:
    """Compute the attitude to desired force-torque part of the Mellinger controller.

    Note:
        We omit the axis flip in the firmware as it has only been introduced to make the controller
        compatible with the new frame of the Crazyflie 2.1.

    Args:
        quat: Drone orientation as xyzw quaternion with shape (..., 4).
        ang_vel: Drone angular drone velocity in rad/s with shape (..., 3).
        cmd: Commanded attitude (roll, pitch, yaw) and total thrust [rad, rad, rad, N].
        prev_ang_vel: Angular velocity in rad/s from the previous call. If None, it is initialised
            to zero.
        rot_err_i: Rotation integral error (..., 3) from the previous call. If None, it is
            initialised to zero.
        ctrl_freq: Control frequency in Hz
        kR: Proportional gain for the rotation error with shape (3,).
        kw: Proportional gain for the angular velocity error with shape (3,).
        ki_m: Integral gain for the rotation error with shape (3,).
        kd_omega: Derivative gain for the angular velocity error with shape (3,).
        int_err_max: Range of the integral error with shape (3,). i_range in the firmware.
        torque_pwm_max: Maximum torque in PWM.
        thrust_max: Maximum thrust in N.
        pwm_max: Maximum PWM value.
        L: Distance from the center of the quadrotor to the center of the rotor in m.
        thrust2torque: Conversion factor (m).
        mixing_matrix: Mixing matrix for the motor forces with shape (4, 3).

    Returns:
        Desired force (1,), torques (3,) and i_error_m
    """
    xp = array_namespace(quat)
    ang_vel_des = xp.zeros_like(ang_vel)  # Attitude control assumes a zero body rate setpoint
    return _attitude2force_torque(
        quat,
        ang_vel,
        cmd[..., :3],
        ang_vel_des,
        cmd[..., 3],
        prev_ang_vel,
        ang_vel_des,
        rot_err_i,
        ctrl_freq,
        kR=kR,
        kw=kw,
        ki_m=ki_m,
        kd_omega=kd_omega,
        int_err_max=int_err_max,
        torque_pwm_max=torque_pwm_max,
        thrust_max=thrust_max,
        pwm_max=pwm_max,
        L=L,
        thrust2torque=thrust2torque,
        mixing_matrix=mixing_matrix,
    )


def body_rate2force_torque(
    quat: Array,
    ang_vel: Array,
    cmd: Array,
    prev_ang_vel: Array | None = None,
    prev_cmd: Array | None = None,
    rot_err_i: Array | None = None,
    ctrl_freq: int = 500,
    *,
    kR: Array,
    kw: Array,
    ki_m: Array,
    kd_omega: Array,
    int_err_max: Array,
    torque_pwm_max: Array,
    thrust_max: float,
    pwm_max: float,
    L: float,
    thrust2torque: float,
    mixing_matrix: Array,
) -> tuple[Array, Array, Array]:
    """Compute the body rate to desired force-torque part of the Mellinger controller.

    The firmware Mellinger controller has no dedicated body rate mode. A body rate setpoint enters
    the angular velocity error and its derivative, while the attitude terms level the drone at its
    current yaw. This function reproduces this behavior with the gains of the attitude controller.
    Set ``kR`` and ``ki_m`` to zero to track body rates without the attitude terms.

    Note:
        We omit the axis flip in the firmware as it has only been introduced to make the controller
        compatible with the new frame of the Crazyflie 2.1.

    Args:
        quat: Drone orientation as xyzw quaternion with shape (..., 4).
        ang_vel: Drone angular velocity in the body frame in rad/s with shape (..., 3).
        cmd: Commanded body rates (wx, wy, wz) and total thrust [rad/s, rad/s, rad/s, N].
        prev_ang_vel: Angular velocity in rad/s from the previous call. If None, it is initialised
            to zero.
        prev_cmd: Command from the previous call with shape (..., 4). The firmware includes the
            derivative of the body rate setpoint in the derivative term. If None, the setpoint is
            assumed to be constant.
        rot_err_i: Rotation integral error (..., 3) from the previous call. If None, it is
            initialised to zero.
        ctrl_freq: Control frequency in Hz
        kR: Proportional gain for the rotation error with shape (3,).
        kw: Proportional gain for the angular velocity error with shape (3,).
        ki_m: Integral gain for the rotation error with shape (3,).
        kd_omega: Derivative gain for the angular velocity error with shape (3,).
        int_err_max: Range of the integral error with shape (3,). i_range in the firmware.
        torque_pwm_max: Maximum torque in PWM.
        thrust_max: Maximum thrust in N.
        pwm_max: Maximum PWM value.
        L: Distance from the center of the quadrotor to the center of the rotor in m.
        thrust2torque: Conversion factor (m).
        mixing_matrix: Mixing matrix for the motor forces with shape (4, 3).

    Returns:
        Desired force (1,), torques (3,) and i_error_m
    """
    xp = array_namespace(quat)
    # l. 215 ff Without a position or attitude setpoint, the firmware levels the drone at the
    # current yaw
    yaw = R.from_quat(quat).as_euler("xyz", degrees=False, suppress_warnings=True)[..., 2]
    rpy_des = xp.stack((xp.zeros_like(yaw), xp.zeros_like(yaw), yaw), axis=-1)
    ang_vel_des = cmd[..., :3]
    prev_ang_vel_des = ang_vel_des if prev_cmd is None else prev_cmd[..., :3]
    return _attitude2force_torque(
        quat,
        ang_vel,
        rpy_des,
        ang_vel_des,
        cmd[..., 3],
        prev_ang_vel,
        prev_ang_vel_des,
        rot_err_i,
        ctrl_freq,
        kR=kR,
        kw=kw,
        ki_m=ki_m,
        kd_omega=kd_omega,
        int_err_max=int_err_max,
        torque_pwm_max=torque_pwm_max,
        thrust_max=thrust_max,
        pwm_max=pwm_max,
        L=L,
        thrust2torque=thrust2torque,
        mixing_matrix=mixing_matrix,
    )


def _attitude2force_torque(
    quat: Array,
    ang_vel: Array,
    rpy_des: Array,
    ang_vel_des: Array,
    force_des: Array,
    prev_ang_vel: Array | None,
    prev_ang_vel_des: Array,
    rot_err_i: Array | None,
    ctrl_freq: int,
    *,
    kR: Array,
    kw: Array,
    ki_m: Array,
    kd_omega: Array,
    int_err_max: Array,
    torque_pwm_max: Array,
    thrust_max: float,
    pwm_max: float,
    L: float,
    thrust2torque: float,
    mixing_matrix: Array,
) -> tuple[Array, Array, Array]:
    """Attitude and body rate controller of the Mellinger controller.

    This function follows the structure of the firmware implementation. The firmware setpoint
    carries both an attitude and a body rate. The attitude and body rate controllers route their
    commands into the respective setpoint.

    Args:
        quat: Drone orientation as xyzw quaternion with shape (..., 4).
        ang_vel: Drone angular velocity in the body frame in rad/s with shape (..., 3).
        rpy_des: Desired attitude as roll, pitch, yaw in rad with shape (..., 3).
        ang_vel_des: Desired angular velocity in the body frame in rad/s with shape (..., 3).
        force_des: Desired total thrust in N with shape (...,).
        prev_ang_vel: Angular velocity from the previous call. If None, it is initialised to zero.
        prev_ang_vel_des: Desired angular velocity from the previous call with shape (..., 3).
        rot_err_i: Rotation integral error (..., 3) from the previous call. If None, it is
            initialised to zero.
        ctrl_freq: Control frequency in Hz
        kR: Proportional gain for the rotation error with shape (3,).
        kw: Proportional gain for the angular velocity error with shape (3,).
        ki_m: Integral gain for the rotation error with shape (3,).
        kd_omega: Derivative gain for the angular velocity error with shape (3,).
        int_err_max: Range of the integral error with shape (3,). i_range in the firmware.
        torque_pwm_max: Maximum torque in PWM.
        thrust_max: Maximum thrust in N.
        pwm_max: Maximum PWM value.
        L: Distance from the center of the quadrotor to the center of the rotor in m.
        thrust2torque: Conversion factor (m).
        mixing_matrix: Mixing matrix for the motor forces with shape (4, 3).

    Returns:
        Desired force (..., 1), torques (..., 3) and i_error_m
    """
    xp = array_namespace(quat)
    dt = 1 / ctrl_freq
    # l. 220 ff [eR]. We're using the "inefficient" code path from the firmware
    rot = R.from_quat(quat)
    rot_des = R.from_euler("xyz", rpy_des, degrees=False)
    # Equivalent to eRM = R_des.T @ R_act - R_act.T @ R_des
    # Firmware does not multiply by 0.5 here, but the original paper does. We replicate the firmware
    # exactly to avoid sim2real issues with the original controller parameters.
    R_delta = (rot_des.inv() * rot).as_matrix()
    eRM = R_delta - R_delta.mT
    # Vee operator (SO3 to R3)
    eR = xp.stack((eRM[..., 2, 1], eRM[..., 0, 2], eRM[..., 1, 0]), axis=-1)
    # l.248 ff [ew]
    # The firmware negates the pitch components of the gyro and the rate setpoint to convert them
    # to the legacy Crazyflie frame, matching the sign flip of eR.y. We omit both flips and keep all
    # terms in the standard body frame, so the setpoint enters without a sign change.
    ew = ang_vel_des - ang_vel

    # l.259 ff [err_d_rpy]
    prev_ang_vel = xp.zeros_like(ang_vel) if prev_ang_vel is None else prev_ang_vel
    ang_vel_d_err = ((ang_vel_des - prev_ang_vel_des) - (ang_vel - prev_ang_vel)) / dt
    # l.281: No err_d_yaw
    ang_vel_d_err = xpx.at(ang_vel_d_err)[..., 2].set(0)

    # l. 268 ff Integral Error
    rot_err_i = xp.zeros_like(ang_vel) if rot_err_i is None else rot_err_i
    rot_err_i = rot_err_i - eR * dt
    rot_err_i = xp.clip(rot_err_i, -int_err_max, int_err_max)
    # l. 278 ff Moment:
    torque_pwm = -kR * eR + kw * ew + ki_m * rot_err_i + kd_omega * ang_vel_d_err
    # l. 297 ff
    torque_pwm = xp.clip(torque_pwm, -torque_pwm_max, torque_pwm_max)
    torque_pwm = xp.where((force_des > 0)[..., None], torque_pwm, 0.0)
    rot_err_i = xp.where((force_des > 0)[..., None], rot_err_i, 0.0)
    force_des_pwm = force2pwm(force_des / 4, thrust_max, pwm_max)
    pwms = force_torque_pwms2pwms(force_des_pwm, torque_pwm, mixing_matrix)

    # Info: The Mellinger controller in the firmware ends here. However, we enforce a standardized
    # interface in the simulation from states -> attitude -> force_torque. We therefore need this
    # function to convert from PWMs to forces and torques.
    # In the firmware, this is done implicitly with the motor mixing. We therefore do the motor
    # mixing here, calculate the resulting force and torque, and return them.
    # This process is then reversed in the next step, where we recover the desired motor forces from
    # the force and torque.
    motor_forces = pwm2force(pwms, thrust_max, pwm_max)
    # TODO: Long-term, the Mellinger controller should use the new power distribution which
    # calculates motor forces in Newtons. However, for now the firmware uses the legacy power
    # distribution, so we keep it here for compatibility. To have a single consistent interface for
    # controllers, we still want to return SI forces and torques. We thus need to convert the legacy
    # output to SI units.
    # l. 310 ff
    torque_des = (mixing_matrix @ motor_forces[..., None])[..., 0] * xp.stack([L, L, thrust2torque])
    force_des = xp.sum(motor_forces, axis=-1)[..., None]
    return force_des, torque_des, rot_err_i


def force_torque_pwms2pwms(force_pwm: Array, torque_pwm: Array, mixing_matrix: Array) -> Array:
    """Convert desired collective thrust and torques to rotor speeds using legacy behavior."""
    xp = array_namespace(force_pwm)
    torque_pwm = xp.concatenate((torque_pwm[..., :2] / 2, torque_pwm[..., 2:]), axis=-1)
    return force_pwm[..., None] + (torque_pwm @ mixing_matrix)


def force_torque2rotor_vel(
    force: Array,
    torque: Array,
    *,
    thrust_min: float,
    thrust_max: float,
    L: float,
    rpm2thrust: Array,
    thrust2torque: float,
    mixing_matrix: Array,
) -> Array:
    """Convert desired collective thrust and torques to rotor speeds.

    The firmware calculates PWMs for each motor, compensates for the battery voltage, and then
    applies the modified PWMs to the motors. We assume perfect battery compensation here, skip the
    PWM interface except for clipping, and instead return desired motor velocities.

    Note:
        The equivalent function in the crazyflie firmware is power_distribution from
        power_distribution_quadrotor.c.

    Warning:
        This function assumes an X rotor configuration.

    Args:
        force: Desired thrust in SI units with shape (...,).
        torque: Desired torque in SI units with shape (..., 3).
        thrust_min: Minimum thrust in N.
        thrust_max: Maximum thrust in N.
        L: Distance from the center of the quadrotor to the center of the rotor in m.
        rpm2thrust: Force constants (N/RPM, N/RPM**2).
        thrust2torque: Conversion factor (m).
        mixing_matrix: Mixing matrix for the motor forces with shape (4, 3).

    Returns:
        The desired rotor velocities in RPMs with shape (..., 4).
    """
    xp = array_namespace(torque)
    assert torque.shape[-1] == 3, f"Torque must have shape (..., 3), but has {torque.shape}"
    assert force.shape[-1] == 1, f"Force must have shape (..., 1), but has {force.shape}"
    torque_forces = (torque * xp.asarray([1 / L, 1 / L, 1 / thrust2torque])) @ mixing_matrix
    motor_forces = (torque_forces + force) / 4
    # Clip motor forces on the thrust instead of PWM level. Motors below thrust_min are turned off,
    # see https://github.com/bitcraze/crazyflie-firmware/blob/d794c5ca081d19aa1e1bbcb6fd4a3711784fb8b1/src/drivers/src/motors.c#L199-L202
    motor_forces = xp.where(motor_forces < thrust_min, 0.0, motor_forces)
    excess = xp.clip(xp.max(motor_forces, axis=-1, keepdims=True) - thrust_max, min=0.0)
    motor_forces = xp.clip(motor_forces - excess, min=0.0)
    return motor_force2rotor_vel(motor_forces, rpm2thrust)


@dataclass
class MellingerStateData:
    pos_err_i: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Integral errors of the state controller."""
    # Parameters for the state controller
    params: dict[str, Array]

    @staticmethod
    def create(n_worlds: int, n_drones: int, drone: str, device: Device) -> MellingerStateData:
        """Create a default set of state data for the simulation."""
        params = load_fn_params(state2attitude, drone, xp=jnp, device=device)
        pos_err_i = jnp.zeros((n_worlds, n_drones, 3), device=device)
        return MellingerStateData(pos_err_i=pos_err_i, params=params)


@dataclass
class MellingerAttitudeData:
    cmd: Command | None
    """Command [roll, pitch, yaw, collective thrust] from the state controller.

    None if the attitude is commanded.
    """
    ang_vel_des: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Body rate setpoint [wx, wy, wz] of the attitude controller."""
    prev_ang_vel_des: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Value of ``ang_vel_des`` at the last tick of the attitude controller."""
    rot_err_i: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Integral errors of the attitude controller."""
    prev_ang_vel: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Previous angular velocity of the drone."""
    # Parameters for the attitude controller
    params: dict[str, Array]

    @staticmethod
    def create(
        n_worlds: int, n_drones: int, cmd: Command | None, drone: str, device: Device
    ) -> MellingerAttitudeData:
        """Create a default set of attitude data for the simulation."""
        zeros_3d = jnp.zeros((n_worlds, n_drones, 3), device=device)
        params = load_fn_params(attitude2force_torque, drone, xp=jnp, device=device)
        return MellingerAttitudeData(
            cmd=cmd,
            ang_vel_des=zeros_3d.copy(),
            prev_ang_vel_des=zeros_3d.copy(),
            rot_err_i=zeros_3d.copy(),
            prev_ang_vel=zeros_3d.copy(),
            params=params,
        )


@dataclass
class MellingerBodyRateData:
    rot_err_i: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Integral errors of the body rate controller."""
    prev_ang_vel: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 3)
    """Previous angular velocity of the drone."""
    prev_cmd: Array = field(metadata={CORE_NDIM_KEY: 1})  # (N, M, 4)
    """Command at the last tick of the body rate controller."""
    # Parameters for the body rate controller
    params: dict[str, Array]

    @staticmethod
    def create(n_worlds: int, n_drones: int, drone: str, device: Device) -> MellingerBodyRateData:
        """Create a default set of body rate data for the simulation."""
        zeros_3d = jnp.zeros((n_worlds, n_drones, 3), device=device)
        params = load_fn_params(body_rate2force_torque, drone, xp=jnp, device=device)
        return MellingerBodyRateData(
            rot_err_i=zeros_3d.copy(),
            prev_ang_vel=zeros_3d.copy(),
            prev_cmd=jnp.zeros((n_worlds, n_drones, 4), device=device),
            params=params,
        )


@dataclass
class MellingerForceTorqueData:
    cmd: Command | None
    """Command [fz, tx, ty, tz] from the attitude or body rate controller.

    None if the force and torque are commanded.
    """
    # Parameters for the force and torque controller
    params: dict[str, Array]

    @staticmethod
    def create(cmd: Command | None, drone: str, device: Device) -> MellingerForceTorqueData:
        params = load_fn_params(force_torque2rotor_vel, drone, xp=jnp, device=device)
        return MellingerForceTorqueData(cmd=cmd, params=params)


@dataclass
class MellingerData(ControlData):
    """Data of the Mellinger control loops. Loops that do not run are None."""

    state: MellingerStateData | None = None
    attitude: MellingerAttitudeData | None = None
    body_rate: MellingerBodyRateData | None = None
    force_torque: MellingerForceTorqueData | None = None


def control_state2attitude(data: SimData) -> SimData:
    """Compute the updated controls for the state controller."""
    states = data.states
    controller_data: MellingerData = data.controls.controller_data
    cmd = data.controls.controller_cmd
    mask = controllable(data.core.steps, data.core.freq, cmd.steps, cmd.freq)
    rpyt, pos_err_i = state2attitude(
        states.pos,
        states.quat,
        states.vel,
        cmd.cmd,
        pos_err_i=controller_data.state.pos_err_i,
        ctrl_freq=cmd.freq,
        **controller_data.state.params,
    )
    cmd = leaf_replace(cmd, mask, steps=data.core.steps)
    state_ctrl = leaf_replace(controller_data.state, mask, pos_err_i=pos_err_i)
    controller_data = controller_data.replace(state=state_ctrl)
    controls = data.controls.replace(controller_cmd=cmd)
    if controller_data.attitude is None:  # The so_rpy dynamics model the attitude controller
        controls = leaf_replace(controls, mask, dynamics_cmd=rpyt)
    else:
        att_cmd = leaf_replace(controller_data.attitude.cmd, mask, cmd=rpyt)
        attitude_ctrl = leaf_replace(
            controller_data.attitude.replace(cmd=att_cmd), mask, ang_vel_des=cmd.cmd[..., 13:16]
        )
        controller_data = controller_data.replace(attitude=attitude_ctrl)
    return data.replace(controls=controls.replace(controller_data=controller_data))


def control_attitude2force_torque(data: SimData) -> SimData:
    """Compute the updated controls for the attitude controller."""
    states = data.states
    controller_data: MellingerData = data.controls.controller_data
    attitude_ctrl = controller_data.attitude
    commanded = data.controls.mode == Mellinger.attitude
    cmd = data.controls.controller_cmd if commanded else attitude_ctrl.cmd
    mask = controllable(data.core.steps, data.core.freq, cmd.steps, cmd.freq)
    force, torque, rot_err_i = _attitude2force_torque(
        states.quat,
        states.ang_vel,
        cmd.cmd[..., :3],
        attitude_ctrl.ang_vel_des,
        cmd.cmd[..., 3],
        attitude_ctrl.prev_ang_vel,
        attitude_ctrl.prev_ang_vel_des,
        attitude_ctrl.rot_err_i,
        cmd.freq,
        **attitude_ctrl.params,
    )
    cmd = leaf_replace(cmd, mask, steps=data.core.steps)
    attitude_ctrl = leaf_replace(
        attitude_ctrl,
        mask,
        rot_err_i=rot_err_i,
        prev_ang_vel=states.ang_vel,
        prev_ang_vel_des=attitude_ctrl.ang_vel_des,
    )
    ft_cmd = leaf_replace(
        controller_data.force_torque.cmd, mask, cmd=jnp.concat([force, torque], axis=-1)
    )
    ft_ctrl = controller_data.force_torque.replace(cmd=ft_cmd)
    controls = data.controls
    if commanded:
        controls = controls.replace(controller_cmd=cmd)
    else:
        attitude_ctrl = attitude_ctrl.replace(cmd=cmd)
    controller_data = controller_data.replace(attitude=attitude_ctrl, force_torque=ft_ctrl)
    return data.replace(controls=controls.replace(controller_data=controller_data))


def control_body_rate2force_torque(data: SimData) -> SimData:
    """Compute the updated controls for the body rate controller."""
    states = data.states
    controller_data: MellingerData = data.controls.controller_data
    cmd = data.controls.controller_cmd
    mask = controllable(data.core.steps, data.core.freq, cmd.steps, cmd.freq)
    force, torque, rot_err_i = body_rate2force_torque(
        states.quat,
        states.ang_vel,
        cmd.cmd,
        prev_ang_vel=controller_data.body_rate.prev_ang_vel,
        prev_cmd=controller_data.body_rate.prev_cmd,
        rot_err_i=controller_data.body_rate.rot_err_i,
        ctrl_freq=cmd.freq,
        **controller_data.body_rate.params,
    )
    body_rate_ctrl = leaf_replace(
        controller_data.body_rate,
        mask,
        rot_err_i=rot_err_i,
        prev_ang_vel=states.ang_vel,
        prev_cmd=cmd.cmd,
    )
    cmd = leaf_replace(cmd, mask, steps=data.core.steps)
    ft_cmd = leaf_replace(
        controller_data.force_torque.cmd, mask, cmd=jnp.concat([force, torque], axis=-1)
    )
    ft_ctrl = controller_data.force_torque.replace(cmd=ft_cmd)
    controller_data = controller_data.replace(body_rate=body_rate_ctrl, force_torque=ft_ctrl)
    return data.replace(
        controls=data.controls.replace(controller_cmd=cmd, controller_data=controller_data)
    )


def control_force_torque2rotor_vel(data: SimData) -> SimData:
    """Compute the updated controls for the thrust controller."""
    controller_data: MellingerData = data.controls.controller_data
    commanded = data.controls.mode == Mellinger.force_torque
    cmd = data.controls.controller_cmd if commanded else controller_data.force_torque.cmd
    mask = controllable(data.core.steps, data.core.freq, cmd.steps, cmd.freq)
    rotor_vel = force_torque2rotor_vel(
        cmd.cmd[..., [0]], cmd.cmd[..., 1:], **controller_data.force_torque.params
    )
    cmd = leaf_replace(cmd, mask, steps=data.core.steps)
    controls = leaf_replace(data.controls, mask, dynamics_cmd=rotor_vel)
    if commanded:
        return data.replace(controls=controls.replace(controller_cmd=cmd))
    controller_data = controller_data.replace(
        force_torque=controller_data.force_torque.replace(cmd=cmd)
    )
    return data.replace(controls=controls.replace(controller_data=controller_data))


def build_control_fns(
    control: Mellinger, dynamics: Dynamics
) -> tuple[tuple[str, Callable[[SimData], SimData]], ...]:
    """Select the named Mellinger control stages for a control mode and dynamics.

    Returns:
        The ``(name, fn)`` pairs that the simulation pipeline calls in succession.

    Raises:
        ConfigError: If the control mode does not support the dynamics.
    """
    state = ("state_controller", control_state2attitude)
    attitude = ("attitude_controller", control_attitude2force_torque)
    body_rate = ("body_rate_controller", control_body_rate2force_torque)
    force_torque = ("force_torque_controller", control_force_torque2rotor_vel)
    # The first principles dynamics take rotor velocities, so the cascade runs down to the rotors.
    # The so_rpy family models the attitude controller, so the state controller drives it directly.
    first_principles = dynamics == Dynamics.first_principles
    if control != Mellinger.state and not first_principles:
        raise ConfigError(f"Control {control} requires first principles dynamics")
    match control:
        case Mellinger.state:
            return (state, attitude, force_torque) if first_principles else (state,)
        case Mellinger.attitude:
            return (attitude, force_torque)
        case Mellinger.body_rate:
            return (body_rate, force_torque)
        case Mellinger.force_torque:
            return (force_torque,)
        case _:
            raise NotImplementedError(f"Control {control} not implemented for Mellinger")


def build_control_data(
    control: Mellinger,
    dynamics: Dynamics,
    n_worlds: int,
    n_drones: int,
    drone: str,
    device: Device | None,
) -> tuple[Command, MellingerData]:
    """Create the command and the loop data of a Mellinger control mode.

    Args:
        control: Control mode.
        dynamics: Dynamics of the simulation.
        n_worlds: Number of worlds.
        n_drones: Number of drones per world.
        drone: Drone whose controller parameters to load.
        device: Device to place the data on.

    Returns:
        The command of the commanded loop and the data of all loops of the cascade.
    """
    zeros_4d = jnp.zeros((n_worlds, n_drones, 4), device=device)
    first_principles = dynamics == Dynamics.first_principles
    force_torque = None
    if first_principles:
        ft_cmd = None
        if control != Mellinger.force_torque:
            ft_cmd = Command.create(zeros_4d.copy(), FORCE_TORQUE_FREQ, device)
        force_torque = MellingerForceTorqueData.create(ft_cmd, drone, device)
    match control:
        case Mellinger.state:
            cmd = jnp.zeros((n_worlds, n_drones, 16), device=device).at[..., 12].set(1.0)
            freq = STATE_FREQ
            attitude = None
            if first_principles:
                att_cmd = Command.create(zeros_4d.copy(), ATTITUDE_FREQ, device)
                attitude = MellingerAttitudeData.create(n_worlds, n_drones, att_cmd, drone, device)
            data = MellingerData(
                state=MellingerStateData.create(n_worlds, n_drones, drone, device),
                attitude=attitude,
                force_torque=force_torque,
            )
        case Mellinger.attitude:
            cmd, freq = zeros_4d.copy(), ATTITUDE_FREQ
            data = MellingerData(
                attitude=MellingerAttitudeData.create(n_worlds, n_drones, None, drone, device),
                force_torque=force_torque,
            )
        case Mellinger.body_rate:
            cmd, freq = zeros_4d.copy(), BODY_RATE_FREQ
            data = MellingerData(
                body_rate=MellingerBodyRateData.create(n_worlds, n_drones, drone, device),
                force_torque=force_torque,
            )
        case Mellinger.force_torque:
            cmd, freq = zeros_4d.copy(), FORCE_TORQUE_FREQ
            data = MellingerData(force_torque=force_torque)
    return Command.create(cmd, freq, device), data
