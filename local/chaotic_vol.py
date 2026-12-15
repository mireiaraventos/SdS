import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from box_counting import box_counting, compute_fractal_dimension


def load_chaos_sample(config_id):
    chaos_samples_dir = Path("num_results_loc/chaos_samples/")
    path = chaos_samples_dir / f"chaos_sample_{config_id}.npz"

    with np.load(path) as data:
        results = {key: data[key] for key in data.files}

    return results

def compute_configuration_dimensions(
    config_id,
    norm="global",
    k_min=0,
    k_max=25,
    **dimension_kwargs
):
    """
    Compute the effective box-counting dimension of each
    sampled field line in a configuration.
    """

    results = load_chaos_sample(config_id)

    field_lines = results["field_lines"]
    n_lines = len(field_lines)

    dimensions = np.full(n_lines, np.nan)
    dimension_results = []

    for i, field_line in enumerate(field_lines):

        bc = box_counting(field_line, norm=norm, k_min=k_min, k_max=k_max)

        dim = compute_fractal_dimension(bc, **dimension_kwargs)

        if dim["valid"]:
            dimensions[i] = dim["D_fit"]

        dimension_results.append(dim)

    return {
        "config_id": config_id,
        "norm": norm,
        "dimensions": dimensions,
        "dimension_results": dimension_results,
        "initial_conditions": results["initial_conditions"],
        "x_left": results["x_left"],
        "x_right": results["x_right"]
    }

def smoothed_heaviside(D, D_0=1.05, D_crit=1.5, k=15):
    """
    Smoothed Heaviside activation function as defined
    in subsection 5.1 of the report.
    """

    if not 1 < D_0 < D_crit < 2:
        raise ValueError("Require 1 < D_0 < D_crit < 2.")

    if k <= 0:
        raise ValueError("k must be positive.")

    D = np.asarray(D, dtype=float)

    beta = (k / 4) * np.sinh(2 * (D_crit - D_0))

    G = np.full_like(D, np.nan)

    # Region 1: non-chaotic trajectories
    mask_low = D <= D_0
    G[mask_low] = 0.0

    # Region 2: transition towards chaos
    mask_mid = (D > D_0) & (D <= D_crit)

    G[mask_mid] = 0.5 * (
        np.sinh(D[mask_mid] - D_0)
        / np.sinh(D_crit - D_0)
    )**beta

    # Region 3: chaotic trajectories
    mask_high = D > D_crit

    G[mask_high] = 1 / (
        1 + np.exp(-k * (D[mask_high] - D_crit))
    )

    return G

def continuous_chaos(D):
    """
    Continuous chaos activation function based on the
    excess dimension above D = 1.

    Dimensions below 1 contribute zero.
    Dimensions between 1 and 2 contribute linearly.
    """

    D = np.asarray(D, dtype=float)

    return np.maximum(0, D - 1.05)


def compute_chaos_volume(
    dimensions,
    D_crit=1.5,
    D_0=1.05,
    k=15
):
    """
    Compute three relative measures of chaos in the sampled
    radial interval:

    - Heaviside
    - Smoothed Heaviside
    - Continuous excess dimension
    """

    dimensions = np.asarray(dimensions, dtype=float)

    n_lines = len(dimensions)

    if n_lines == 0:
        raise ValueError("No field lines provided.")

    # Identify valid dimension estimates
    valid = np.isfinite(dimensions)
    D_valid = dimensions[valid]

    n_valid = len(D_valid)
    n_invalid = n_lines - n_valid

    # Heaviside contributions
    H = (D_valid >= D_crit).astype(float)

    # Smoothed Heaviside contributions
    G = smoothed_heaviside(
        D_valid,
        D_0=D_0,
        D_crit=D_crit,
        k=k
    )

    # Continuous contributions
    C = continuous_chaos(D_valid)

    n_chaos = int(np.sum(H))

    if n_valid > 0:
        f_chaos = np.mean(H)
        f_chaos_smooth = np.mean(G)
        f_chaos_continuous = np.mean(C)
    else:
        f_chaos = np.nan
        f_chaos_smooth = np.nan
        f_chaos_continuous = np.nan

    return {
        "f_chaos": f_chaos,
        "f_chaos_smooth": f_chaos_smooth,
        "f_chaos_continuous": f_chaos_continuous,
        "D_crit": D_crit,
        "D_0": D_0,
        "k": k,
        "n_lines": n_lines,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "n_chaos": n_chaos,
        "valid_fraction": n_valid / n_lines
    }


def compute_mean_fractal_dimension(dimensions):
    """
    Compute the average fractal dimension of the field lines
    in the sampled radial interval.

    Non-finite dimension estimates are excluded from the
    computation.
    """

    dimensions = np.asarray(dimensions, dtype=float)

    n_lines = len(dimensions)

    if n_lines == 0:
        raise ValueError("No field lines provided.")

    # Identify valid dimension estimates
    valid = np.isfinite(dimensions)
    D_valid = dimensions[valid]

    n_valid = len(D_valid)
    n_invalid = n_lines - n_valid

    # Compute average fractal dimension
    if n_valid > 0:
        D_mean = np.mean(D_valid)
        D_std = np.std(D_valid)
    else:
        D_mean = np.nan
        D_std = np.nan

    return {
        "D_mean": D_mean,
        "D_std": D_std,
        "n_lines": n_lines,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "valid_fraction": n_valid / n_lines
    }