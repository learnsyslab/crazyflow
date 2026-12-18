"""Scene structure and default values read from MuJoCo models.

TODO: Remove once we are ready to transition to USD and remove MJX.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
from scipy.spatial.transform import RigidTransform as RT
from scipy.spatial.transform import Rotation as R

from crazyflow.sim.data import Cameras, Geoms, Objects
from crazyflow.sim.scene import Scene

if TYPE_CHECKING:
    from collections.abc import Sequence


def load_mj_model(
    mj_model: mujoco.MjModel, drone_ids: Sequence[int]
) -> tuple[Scene, Objects, Geoms, Cameras]:
    """Read the scene structure into our flattened scene data.

    Args:
        mj_model: Compiled model of the scene with all drones.
        drone_ids: Body ids of the drones.

    Returns:
        The scene structure, and the object poses, geoms and cameras shared by all worlds.
    """
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_kinematics(mj_model, mj_data)
    mujoco.mj_camlight(mj_model, mj_data)
    object_ids = [
        b for b in range(mj_model.nbody) if mj_model.body_mocapid[b] >= 0 and b not in drone_ids
    ]
    # We first get the root frame of all geoms and cameras. Roots are the frame of the top body of
    # their tree. Indices are as follows: world (0), drone i (1 + i) or object j (1 + n_drones + j).
    # If a frame is not in this list, we attach it to the world
    root_id = {b: i for i, b in enumerate([0, *drone_ids, *object_ids])}
    geom_frame_ids = mj_model.body_rootid[mj_model.geom_bodyid]
    camera_frame_ids = mj_model.body_rootid[mj_model.cam_bodyid]
    bodies = RT.from_components(mj_data.xpos, R.from_quat(mj_data.xquat, scalar_first=True))
    geom_world = RT.from_components(
        mj_data.geom_xpos, R.from_matrix(mj_data.geom_xmat.reshape(-1, 3, 3))
    )
    camera_world = RT.from_components(
        mj_data.cam_xpos, R.from_matrix(mj_data.cam_xmat.reshape(-1, 3, 3))
    )
    geom_pos, geom_rot = (bodies[geom_frame_ids].inv() * geom_world).as_components()
    camera_pos, camera_rot = (bodies[camera_frame_ids].inv() * camera_world).as_components()
    material_rgba = mj_model.mat_rgba[mj_model.geom_matid]
    geoms = Geoms(
        size=mj_model.geom_size.copy(),
        pos=geom_pos,
        quat=geom_rot.as_quat(),
        rgba=np.where(mj_model.geom_matid[:, None] >= 0, material_rgba, mj_model.geom_rgba),
    )
    cameras = Cameras(pos=camera_pos, quat=camera_rot.as_quat())

    meshes = tuple(
        (mj_model.mesh_vert[v : v + n_v].copy(), mj_model.mesh_face[f : f + n_f].copy())
        for v, n_v, f, n_f in zip(
            mj_model.mesh_vertadr,
            mj_model.mesh_vertnum,
            mj_model.mesh_faceadr,
            mj_model.mesh_facenum,
        )
    )
    scene = Scene(
        geom_type=np.array(
            [mujoco.mjtGeom(t).name.removeprefix("mjGEOM_").lower() for t in mj_model.geom_type]
        ),
        geom_mesh_ids=np.where(
            mj_model.geom_type == mujoco.mjtGeom.mjGEOM_MESH, mj_model.geom_dataid, -1
        ),
        geom_root_ids=np.array([root_id[b] for b in geom_frame_ids]),
        geom_collide=(mj_model.geom_contype | mj_model.geom_conaffinity) > 0,
        camera_names=tuple(mj_model.camera(i).name for i in range(mj_model.ncam)),
        camera_root_ids=np.array([root_id[b] for b in camera_frame_ids]),
        camera_fovy=np.deg2rad(mj_model.cam_fovy),
        object_names=tuple(mj_model.body(b).name for b in object_ids),
        meshes=meshes,
    )
    object_pos, object_rot = bodies[object_ids].as_components()
    objects = Objects(pos=object_pos, quat=object_rot.as_quat())
    return scene, objects, geoms, cameras
