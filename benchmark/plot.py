"""Plot the throughput of every benchmark in the result CSVs."""

from itertools import cycle
from pathlib import Path

import fire
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.ticker import EngFormatter, LogLocator


def main(*paths: str):
    """Plot each test type over parallel worlds and over drones in one world.

    Args:
        paths: Result CSVs to compare. Defaults to all CSVs in benchmark/data.
    """
    data = Path(__file__).parent / "data"
    files = [Path(p) for p in paths] or sorted(data.glob("*.csv"))
    df = pl.concat(
        pl.read_csv(f).with_columns(
            run=pl.lit(f.stem.removeprefix("benchmark_results_")),
            commit=pl.lit(f.stem.rsplit("_", 1)[-1]),
        )
        for f in files
    )
    sweeps = {"n_worlds": pl.col("n_drones") == 1, "n_drones": pl.col("n_worlds") == 1}
    panels = [
        (test_type, x, group)
        for test_type in df["test_type"].unique(maintain_order=True)
        for x, mask in sweeps.items()
        if (group := df.filter(mask, pl.col("test_type") == test_type))[x].n_unique() > 1
    ]
    colors = {"cpu": "#0000AA", "gpu": "#76B900"}
    styles = dict(zip(df["commit"].unique(maintain_order=True), cycle(["-", "--", ":", "-."])))
    plt.rc("axes", autolimit_mode="round_numbers", xmargin=0)
    n_rows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(12, 5 * n_rows), squeeze=False, layout="constrained"
    )
    fig.suptitle("Crazyflow Performance", fontsize=16, fontweight="bold")
    for (test_type, x, group), ax in zip(panels, axes.flat):
        y, ylabel = (
            ("avg_step_time_s", "Seconds")
            if test_type == "__init__"
            else ("fps", "Steps per second")
        )
        for (_, device), line in group.group_by("run", "device", maintain_order=True):
            commit = line["commit"][0]
            ax.plot(
                line[x],
                line[y],
                marker="o",
                clip_on=False,
                linestyle=styles[commit],
                color=colors[device],
                label=f"{device.upper()} {commit}",
            )
        ax.set_title(f"{ylabel}: {test_type}")
        ax.set(xlabel=f"Number of {x.removeprefix('n_')}", yscale="log")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(LogLocator(base=4))
        ax.yaxis.set_major_formatter(EngFormatter(sep=""))
        ax.minorticks_off()
        ax.grid(True)
        ax.legend(loc="upper left")
    for ax in axes.flat[len(panels) :]:
        ax.remove()
    fig.savefig(data / "performance.png", dpi=300, bbox_inches="tight")
    print(f"Plot saved to {data / 'performance.png'}")


if __name__ == "__main__":
    fire.Fire(main)
