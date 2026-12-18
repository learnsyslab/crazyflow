"""Unit tests for the scene structure and its values in the simulation data."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

import crazyflow
from crazyflow.sim import Sim
from crazyflow.sim.scene import world_poses


@pytest.mark.unit
def test_scene_poses(tmp_path: Path):
    """Geom and camera poses match MuJoCo's kinematics."""
    xml = f"""<mujoco>
    <include file="{Path(crazyflow.__file__).parent / "scene.xml"}"/>
    <worldbody>
        <geom type="box" size="0.2 0.2 0.2" pos="2 0 0.2"/>
        <body name="block" pos="1 1 0.5" euler="0 0 30">
            <geom type="box" size="0.1 0.3 0.05" pos="0 0.2 0"/>
            <body pos="0 0 0.3"><geom type="sphere" size="0.1"/></body>
        </body>
        <body name="capsule" pos="-1 0 1">
            <geom type="capsule" size="0.1 0.2"/>
        </body>
    </worldbody>
    </mujoco>"""
    (tmp_path / "scene.xml").write_text(xml)
    sim = Sim(n_drones=3, xml_path=tmp_path / "scene.xml", device="cpu")
    scene, core = sim.scene, sim.data.core
    assert scene.object_names == ("block", "capsule")
    assert scene.geom_type[scene.geom_root_ids == 0].tolist() == ["plane", "box"]
    assert scene.geom_type[scene.geom_root_ids > 3].tolist() == ["box", "sphere", "capsule"]
    assert scene.camera_names == tuple(
        f"{i}:{c}" for i in range(3) for c in ("track_cam", "fpv_cam")
    )

    # Random drone and object poses
    rng = np.random.default_rng(0)
    drone_pos, drone_rot = rng.uniform(size=(3, 3)), R.random(3, rng=rng)
    object_pos, object_rot = rng.uniform(size=(2, 3)), R.random(2, rng=rng)

    # MuJoCo reference
    mj_model, mj_data = sim.mj_model, sim.mj_data
    mj_data.mocap_pos[core.drone_mocap_ids] = drone_pos
    mj_data.mocap_quat[core.drone_mocap_ids] = drone_rot.as_quat(scalar_first=True)
    mj_data.mocap_pos[core.object_mocap_ids] = object_pos
    mj_data.mocap_quat[core.object_mocap_ids] = object_rot.as_quat(scalar_first=True)
    mujoco.mj_kinematics(mj_model, mj_data)
    mujoco.mj_camlight(mj_model, mj_data)
    ref_geom_pos, ref_geom_mat = mj_data.geom_xpos, mj_data.geom_xmat.reshape(-1, 3, 3)
    camera_ids = np.array([mj_model.camera(name).id for name in scene.camera_names])
    # Mask out tracking cameras, because we rotate them with their root and MuJoCo doesn't
    fixed = mj_model.cam_mode[camera_ids] == mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    ref_cam_pos = mj_data.cam_xpos[camera_ids[fixed]]
    ref_cam_mat = mj_data.cam_xmat[camera_ids[fixed]].reshape(-1, 3, 3)

    # Our poses
    drones, objects = sim.data.drones, sim.data.objects
    drones = drones.replace(
        pos=drones.pos.at[0].set(drone_pos), quat=drones.quat.at[0].set(drone_rot.as_quat())
    )
    objects = objects.replace(
        pos=objects.pos.at[...].set(object_pos), quat=objects.quat.at[...].set(object_rot.as_quat())
    )
    data = sim.data.replace(drones=drones, objects=objects)
    geom_pos, geom_quat = world_poses(data, scene.geom_root_ids, data.geoms.pos, data.geoms.quat)
    cam_pos, cam_quat = world_poses(
        data, scene.camera_root_ids, data.cameras.pos, data.cameras.quat
    )

    # Comparison
    assert np.allclose(geom_pos[0], ref_geom_pos, atol=1e-5)
    assert np.allclose(R.from_quat(geom_quat[0]).as_matrix(), ref_geom_mat, atol=1e-5)
    assert np.allclose(cam_pos[0, fixed], ref_cam_pos, atol=1e-5)
    assert np.allclose(R.from_quat(cam_quat[0, fixed]).as_matrix(), ref_cam_mat, atol=1e-5)
    sim.close()


@pytest.mark.unit
def test_object_poses():
    """Object poses are correctly tracked across inits, worlds, contacts, and resets."""
    sim = Sim(n_worlds=2, device="cpu")
    assert sim.data.objects.pos.shape == (0, 3), "Object poses are shared by all worlds"
    box = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><body name="box"><geom type="box" size=".1 .1 .1"/></body></worldbody>'
        "</mujoco>"
    )
    sim.spec.worldbody.add_frame(pos=[0, 0, 2]).attach_body(box.body("box"), "0:")
    sim.build_mjx()
    assert sim.scene.object_names == ("0:box",)
    assert sim.data.geoms.size.shape == (len(sim.scene.geom_type), 3), "Geoms follow the scene"
    default_pos = sim.data.objects.pos
    assert np.allclose(default_pos, [[0, 0, 2]])

    # Lift the drones off the floor, below the shared box
    drones = sim.data.drones.replace(pos=sim.data.drones.pos.at[..., 2].set(1.0))
    sim.data = sim.data.replace(drones=drones)
    assert not np.any(sim.contacts())

    # Move the box onto the drone of world 1 only
    pos = jnp.tile(default_pos, (2, 1, 1)).at[1, 0].set(drones.pos[1, 0])
    objects = sim.data.objects.replace(pos=pos)
    core = sim.data.core.replace(mjx_synced=False)
    sim.data = sim.data.replace(objects=objects, core=core)
    assert np.array_equal(sim.contacts(), [[False], [True]])
    sim.reset(jnp.array([False, True]))
    assert np.allclose(sim.data.objects.pos, [[[0, 0, 2]], [[0, 0, 2]]])
    sim.reset()
    assert sim.data.objects.pos.shape == (1, 3), "A full reset shares the poses again"
    sim.close()
