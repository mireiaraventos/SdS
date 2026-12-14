import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from pyoculus.fields.slab_bfield_two_pert import SlabBfieldTwoPert
from pyoculus.maps import ToroidalBfieldSection
from pyoculus.solvers import PoincarePlot

cluster_dir = Path("/home/raventos/SdS/cluster")


# Functions for sampling chaotic regions between magnetic islands and plotting:
def manifold_x_at_theta(manifold, theta=np.pi):
    """
    Find the first crossing of a manifold with theta,
    interpolating linearly between consecutive points.
    """

    points = np.asarray(manifold)
    x = points[:, 0]
    y = points[:, 1]

    # Find the first pair of consecutive points bracketing theta
    crossings = np.where((y[:-1] - theta) * (y[1:] - theta) <= 0)[0]

    if len(crossings) == 0:
        raise ValueError(f"No manifold segment crosses theta={theta:.4f}.")

    i = crossings[0]

    # Linear interpolation
    if np.isclose(y[i+1], y[i]):
        return x[i]

    x_interp = x[i] + (theta - y[i]) * (x[i+1] - x[i]) / (y[i+1] - y[i])

    return x_interp


def sample_chaotic_region(config_id, n_lines=50, n_crossings=10000, theta=np.pi):
    """
    Compute Poincaré trajectories of field lines initialized
    between the inner manifolds of two magnetic islands.

    Parameters
    ----------
    config_id : int
        Magnetic configuration identifier.
    n_lines : int
        Number of field lines to trace.
    n_crossings : int
        Number of Poincaré crossings requested per field line.
    theta : float
        Poloidal coordinate of the initial conditions.

    Returns
    -------
    dict
        Poincaré trajectories, initial conditions and
        radial sampling limits.
    """

    # 1. Load configuration parameters
    params_path = (cluster_dir / "configurations/parameters" / f"parameters_{config_id}.json")

    with open(params_path, "r", encoding="utf-8") as f:
        params = json.load(f)

    # 2. Reconstruct magnetic field and Poincaré map
    field_params = params.get("field", params)

    field = SlabBfieldTwoPert(**field_params)

    map = ToroidalBfieldSection(field, domain=[(0, 2), (0, 2*np.pi)])

    # 3. Load inner manifolds
    manifolds_path = (cluster_dir / "manifold_results/loaded" / f"manifolds_{config_id}.npz")

    with np.load(manifolds_path) as data:
        if config_id == 13:
            man_right = data["stable2"]
        else:
            man_right = data["stable1"]

        man_left = data["stable4"]

    # 4. Determine radial sampling limits
    x_right = manifold_x_at_theta(man_right, theta=theta)
    x_left = manifold_x_at_theta(man_left, theta=theta)

    if x_left >= x_right:
        raise ValueError(
            f"Invalid sampling interval for config {config_id}: "
            f"x_left={x_left}, x_right={x_right}"
        )

    # 5. Generate initial conditions, excluding endpoints
    x_initial = np.linspace(x_left, x_right, n_lines + 2 )[1:-1]

    initial_conditions = np.column_stack((x_initial, np.full(n_lines, theta)))

    # 6. Initialize Poincaré trajectories
    pplot = PoincarePlot.with_linspace(map, initial_conditions[0], initial_conditions[-1], 
                                       npts=n_lines)

    # 7. Compute Poincaré crossings
    pplot.compute(npts=n_crossings)

    # 8. Extract trajectoriesx
    field_lines = np.asarray(pplot._hits).copy()

    return {
        "field_lines": field_lines,
        "initial_conditions": initial_conditions,
        "x_left": x_left,
        "x_right": x_right
    }


def plot_sampled_field_lines(results, s=0.5):

    field_lines = results["field_lines"]
    initial_conditions = results["initial_conditions"]
    n_lines = len(field_lines)

    fig, axes = plt.subplots(
        1, n_lines,
        figsize=(3*n_lines, 5),
        sharex=True,
        sharey=True,
        squeeze=False
    )

    for i, ax in enumerate(axes.flat):

        line = field_lines[i]

        ax.scatter(line[:, 0], line[:, 1], s=s)

        ax.scatter(
            *initial_conditions[i],
            color="red",
            marker="x",
            s=40,
            zorder=3
        )

        ax.set_title(
            f"Line {i+1}\n"
            f"$x_0={initial_conditions[i, 0]:.4f}$"
        )

        ax.set_xlabel("$x$")
        ax.set_ylim(0, 2*np.pi)

    axes[0, 0].set_ylabel("$y$")

    fig.tight_layout()
    plt.show()


def check_sampling_interval(config_id, theta=np.pi):
    """
    Check whether the selected inner manifolds define
    a valid sampling interval between the island centers.
    """

    # 1. Load configuration parameters
    params_path = (
        cluster_dir / "configurations/parameters"
        / f"parameters_{config_id}.json"
    )

    with open(params_path, "r", encoding="utf-8") as f:
        params = json.load(f)

    params = params.get("field", params)

    # 2. Compute island centers
    iota = params["iota_prime"]
    n1, n2 = params["n1"], params["n2"]
    m1, m2 = params["m1"], params["m2"]
    x0 = params["x0"]

    xs_right = x0 + n1 / (iota * m1)
    xs_left = x0 + n2 / (iota * m2)

    # 3. Load inner manifolds
    manifolds_path = (
        cluster_dir / "manifold_results/loaded"
        / f"manifolds_{config_id}.npz"
    )

    with np.load(manifolds_path) as data:
        if config_id == 13:
            man_right = data["stable2"]
        else:
            man_right = data["stable1"]

        man_left = data["stable4"]

    # 4. Compute manifold intersections
    x_right = manifold_x_at_theta(man_right, theta=theta)
    x_left = manifold_x_at_theta(man_left, theta=theta)

    # 5. Check sampling interval
    return {
        "valid": xs_left < x_left < x_right < xs_right,
        "left_manifold": xs_left < x_left,
        "right_manifold": x_right < xs_right,
        "valid_interval": x_left < x_right,
        "x_left": x_left,
        "x_right": x_right,
        "xs_left": xs_left,
        "xs_right": xs_right
    }




# Code to sample the chaotic region for a given configuration

if __name__ == "__main__":

    import argparse
    import time

    # 1. Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Sample the chaotic region of a magnetic configuration."
    )

    parser.add_argument("config_id", type=int)
    parser.add_argument("--n_lines", type=int, default=50)
    parser.add_argument("--n_crossings", type=int, default=10000)
    parser.add_argument("--theta", type=float, default=np.pi)

    args = parser.parse_args()

    config_id = args.config_id
    n_lines = args.n_lines
    n_crossings = args.n_crossings
    theta = args.theta

    # 2. Create output directory
    output_path = cluster_dir / "chaos_samples" / f"chaos_sample_{config_id}_Nl{n_lines}.npz"

    # 3. Print simulation parameters
    print("==============================", flush=True)
    print(f"Configuration ID: {config_id}", flush=True)
    print(f"Number of field lines: {n_lines}", flush=True)
    print(f"Number of crossings: {n_crossings}", flush=True)
    print(f"theta = {theta}", flush=True)
    print("==============================", flush=True)

    start_time = time.time()

    # 4. Sample the chaotic region
    results = sample_chaotic_region(
        config_id=config_id,
        n_lines=n_lines,
        n_crossings=n_crossings,
        theta=theta
    )

    # 5. Save results and simulation parameters
    np.savez_compressed(
        output_path,
        **results,
        config_id=config_id,
        n_lines=n_lines,
        n_crossings=n_crossings,
        theta=theta
    )

    # 6. Print summary
    elapsed_time = time.time() - start_time

    print("==============================", flush=True)
    print("Sampling completed successfully.", flush=True)
    print(f"Field lines shape: {results['field_lines'].shape}", flush=True)
    print(f"Results saved to: {output_path}", flush=True)
    print(f"Elapsed time: {elapsed_time / 60:.2f} minutes", flush=True)
    print("==============================", flush=True)