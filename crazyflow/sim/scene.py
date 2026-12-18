"""Scene structure of the simulation.

We base our world description on the USD format. However, efficient simulation requires that we
flatten the nested scene into arrays of geoms, cameras etc. We translate the relevant parts of the
USD scene once when we build the spec, and then operate on our flattened representation.

Anything structural, such as the number of geoms, meshes, root IDs etc., are stored in the scene.
Data that may differ per world, such as poses, sizes etc., are stored in the simulation data.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp
from scipy.spatial.transform import Rotation as R

if TYPE_CHECKING:
    from jax import Array
    from numpy.typing import NDArray

    from crazyflow.sim.data import Data


class Scene(NamedTuple):
    """Structure of the scene.

    Geoms and cameras poses are in the frame of their root. Root 0 is the world, root 1 + i is
    drone i, and root 1 + n_drones + j is object j.
    """

    geom_type: NDArray  # (G,)
    """Shape name of each geom, e.g. ``"box"`` or ``"sphere"``."""
    geom_mesh_ids: NDArray  # (G,)
    """Index into the scene meshes, -1 for primitives."""
    geom_root_ids: NDArray  # (G,)
    """Root of geoms."""
    geom_collide: NDArray  # (G,)
    """Whether geoms take part in collisions."""
    camera_names: tuple[str, ...]
    """Name of each camera."""
    camera_root_ids: NDArray  # (C,)
    """Root of each camera."""
    camera_fovy: NDArray  # (C,)
    """Vertical field of view of each camera in rad."""
    object_names: tuple[str, ...]
    """Name of each object."""
    meshes: tuple[tuple[NDArray, NDArray], ...]
    """Vertices (V, 3) and triangle faces (F, 3) of each mesh."""


def world_poses(
    data: Data, root_ids: NDArray | tuple[int, ...], pos: Array, quat: Array
) -> tuple[Array, Array]:
    """Compose poses in the frames of their roots into poses in the world frame.

    Args:
        data: Simulation data with the drone and object poses.
        root_ids: Root of each pose, see [Scene][crazyflow.sim.scene.Scene], shape (K,).
        pos: Positions in the root frames, shape (K, 3) or (N, K, 3) per world.
        quat: Quaternions in the root frames, shape (K, 4) or (N, K, 4) per world.

    Returns:
        Positions of shape (N, K, 3) and quaternions of shape (N, K, 4) in the world frame.
    """
    drones, objects = data.drones, data.objects
    n_worlds = drones.pos.shape[0]
    # Root frames in the order world, drones, objects. Object poses may be shared by all worlds
    world_pos = jnp.zeros_like(drones.pos[:, :1])
    world_quat = jnp.zeros_like(drones.quat[:, :1]).at[..., 3].set(1.0)
    object_pos = jnp.broadcast_to(objects.pos, (n_worlds, *objects.pos.shape[-2:]))
    object_quat = jnp.broadcast_to(objects.quat, (n_worlds, *objects.quat.shape[-2:]))
    frame_pos = jnp.concatenate([world_pos, drones.pos, object_pos], axis=1)[:, root_ids]
    frame_quat = jnp.concatenate([world_quat, drones.quat, object_quat], axis=1)[:, root_ids]
    frame_rot = R.from_quat(frame_quat)
    return frame_pos + frame_rot.apply(pos), (frame_rot * R.from_quat(quat)).as_quat()
