"""Benchmark construction, stepping, contacts and depth rendering over worlds and swarm sizes.

Results are saved to a CSV in benchmark/data named by time and commit.
"""

import multiprocessing
import subprocess
import tempfile
import time
import timeit
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path

import fire
import jax
import jax.numpy as jnp
import polars as pl

from crazyflow.sim import Sim
from crazyflow.sim.sensors.depth import build_render_depth_fn


def step(sim: Sim, cmd: jax.Array):
    sim.attitude_control(cmd)
    sim.step()
    jax.block_until_ready(sim.data)


def contacts(sim: Sim):
    sim.data = sim.data.replace(core=sim.data.core.replace(mjx_synced=False))
    jax.block_until_ready(sim.contacts())


def render_depth(sim: Sim, render: Callable[[Sim], jax.Array]):
    sim.data = sim.data.replace(core=sim.data.core.replace(mjx_synced=False))
    jax.block_until_ready(render(sim))


def measure(name: str, n_worlds: int, n_drones: int, device: str, n_steps: int) -> float:
    """Measure one benchmark at one size.

    Returns:
        The construction time for __init__, else the mean time per call after one untimed call.
    """
    # Add collision geometry for rendering and contacts. Other benchmarks should not be affected
    default_scene = Path(__file__).parents[1] / "crazyflow/scene.xml"
    with tempfile.NamedTemporaryFile("w", suffix=".xml") as f:
        f.write(f"""
<mujoco model="Blocks">
    <!-- A 4x4 grid of blocks on top of the default scene -->
    <include file="{default_scene}"/>

    <worldbody>
        <replicate count="4" offset="1 0 0">
            <replicate count="4" offset="0 1 0">
                <geom type="box" size="0.2 0.2 0.2" pos="-1.5 -1.5 0.2"/>
            </replicate>
        </replicate>
    </worldbody>
</mujoco>""")
        f.flush()
        tstart = time.perf_counter()
        sim = Sim(n_worlds=n_worlds, n_drones=n_drones, device=device, xml_path=Path(f.name))
        jax.block_until_ready(sim.data)
        init_time = time.perf_counter() - tstart
    if name == "__init__":
        return init_time
    cmd = jnp.zeros((n_worlds, n_drones, 4), device=jax.devices(device)[0]).at[..., 3].set(0.4)
    fn = {
        "step": partial(step, sim, cmd),
        "contacts": partial(contacts, sim),
        "render_depth": partial(
            render_depth, sim, build_render_depth_fn(sim.mjx_model, resolution=(64, 64))
        ),
    }[name]
    fn()  # Warmup call for JIT compilation
    return timeit.timeit(fn, number=n_steps) / n_steps


def results_path() -> Path:
    """Return the results CSV path of this run, named by time and git commit."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        version = commit + ("-dirty" if dirty else "")
    except (FileNotFoundError, subprocess.CalledProcessError):
        version = "unknown"
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path = Path(__file__).parent / f"data/benchmark_results_{date}_{version}.csv"
    path.parent.mkdir(exist_ok=True)
    return path


def main(
    device: str = "cpu",
    n_worlds_exp: int = 10,
    n_drones_exp: int = 7,
    n_steps: int = 100,
    timeout: float = 300,
):
    """Benchmark parallel worlds with one drone each and swarms in a single world.

    Each sweep stops at the first size that fails or times out.

    Args:
        device: Device to run on, e.g. cpu or gpu.
        n_worlds_exp: World counts as powers of four with exponents 0 to ``n_worlds_exp``.
        n_drones_exp: Swarm sizes as powers of four with exponents 1 to ``n_drones_exp``.
        n_steps: Number of calls per size.
        timeout: Time limit per size in seconds.
    """
    path, rows = results_path(), []
    worlds = [(4**i, 1) for i in range(n_worlds_exp + 1)]
    drones = [(1, 4**i) for i in range(1, n_drones_exp + 1)]
    names = ["__init__", "step", "contacts", "render_depth"]
    for name, sizes in [(name, sizes) for sizes in (worlds, drones) for name in names]:
        for n_worlds, n_drones in sizes:
            try:
                with multiprocessing.get_context("spawn").Pool(1) as pool:
                    args = (name, n_worlds, n_drones, device, n_steps)
                    seconds = pool.apply_async(measure, args).get(timeout)
            except (multiprocessing.TimeoutError, jax.errors.JaxRuntimeError) as e:
                print(f"{name} stops at {n_worlds}x{n_drones}: {type(e).__name__}")
                break
            print(f"{name} {n_worlds}x{n_drones}: {seconds:.3g} s")
            row = {
                "test_type": name,
                "n_drones": n_drones,
                "n_worlds": n_worlds,
                "n_steps": n_steps,
                "total_time_s": n_steps * seconds,
                "avg_step_time_s": seconds,
                "fps": n_worlds / seconds,
                "real_time_factor": n_worlds / (500 * seconds),
                "device": device,
            }
            rows.append(row)
            pl.DataFrame(rows).write_csv(path)
    print(f"Results saved to {path}")


if __name__ == "__main__":
    fire.Fire(main)
