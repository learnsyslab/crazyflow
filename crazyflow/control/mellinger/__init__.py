"""Mellinger controller reimplementation based on the Crazyflie firmware.

See https://ieeexplore.ieee.org/document/5980409 for details.
"""

from crazyflow.control.mellinger.control import (
    Mellinger,
    MellingerAttitudeData,
    MellingerBodyRateData,
    MellingerData,
    MellingerForceTorqueData,
    MellingerStateData,
    attitude2force_torque,
    body_rate2force_torque,
    build_control_data,
    build_control_fns,
    control_attitude2force_torque,
    control_body_rate2force_torque,
    control_force_torque2rotor_vel,
    control_state2attitude,
    force_torque2rotor_vel,
    state2attitude,
)

__all__ = [
    "Mellinger",
    "state2attitude",
    "attitude2force_torque",
    "body_rate2force_torque",
    "force_torque2rotor_vel",
    "MellingerStateData",
    "MellingerAttitudeData",
    "MellingerBodyRateData",
    "MellingerForceTorqueData",
    "MellingerData",
    "control_state2attitude",
    "control_attitude2force_torque",
    "control_body_rate2force_torque",
    "control_force_torque2rotor_vel",
    "build_control_fns",
    "build_control_data",
]
