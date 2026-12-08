import json
import numpy as np
from pathlib import Path

from pyoculus.fields.slab_bfield_two_pert import SlabBfieldTwoPert
from pyoculus.maps import ToroidalBfieldSection
from pyoculus.solvers import PoincarePlot

cluster_dir = Path("/home/raventos/SdS/cluster")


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
    params_path = (
        cluster_dir / "configurations/parameters"
        / f"parameters_{config_id}.json"
    )

    with open(params_path, "r", encoding="utf-8") as f:
        params = json.load(f)

    # 2. Reconstruct magnetic field and Poincaré map
    field_params = params.get("field", params)

    field = SlabBfieldTwoPert(**field_params)

    mymap = ToroidalBfieldSection(
        field,
        domain=[(0, 2), (0, 2*np.pi)]
    )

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

    # 4. Determine radial sampling limits
    x_right = manifold_x_at_theta(man_right, theta=theta)
    x_left = manifold_x_at_theta(man_left, theta=theta)

    if x_left >= x_right:
        raise ValueError(
            f"Invalid sampling interval for config {config_id}: "
            f"x_left={x_left}, x_right={x_right}"
        )

    # 5. Generate initial conditions, excluding endpoints
    x_initial = np.linspace(
        x_left, x_right, n_lines + 2
    )[1:-1]

    initial_conditions = np.column_stack((
        x_initial,
        np.full(n_lines, theta)
    ))

    # 6. Initialize Poincaré trajectories
    pplot = PoincarePlot.with_linspace(
        mymap,
        initial_conditions[0],
        initial_conditions[-1],
        npts=n_lines
    )

    # 7. Compute Poincaré crossings
    pplot.compute(npts=n_crossings)

    # 8. Extract trajectories
    field_lines = np.asarray(pplot._hits).copy()

    return {
        "field_lines": field_lines,
        "initial_conditions": initial_conditions,
        "x_left": x_left,
        "x_right": x_right
    }


# Need to test this function with small n_lines and n_crossings to ensure it works correctly.
# Need to create file that runs this function, saves the results and then I can plot them locally.