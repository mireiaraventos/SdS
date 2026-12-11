import numpy as np
import matplotlib.pyplot as plt


def box_counting(field_line, norm="none", k_min=0, k_max=15):
    """
    Compute the number of occupied boxes at different spatial
    scales for an individual Poincaré trajectory.

    Parameters
    ----------
    field_line : np.ndarray
        Array of shape (n_points, 2) containing the
        Poincaré coordinates (x, y).
    norm : str
        "none"   : use original coordinates.
        "global" : normalize using the full simulation domain.
    k_min : int
        Minimum dyadic subdivision level.
    k_max : int
        Maximum dyadic subdivision level.

    Returns
    -------
    dict
        Box sizes, occupied-box counts, logarithmic values
        and local scaling exponents.
    """

    # 1. Extract coordinates
    points = np.asarray(field_line, dtype=float).copy()

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("field_line must have shape (n_points, 2).")

    if len(points) == 0:
        raise ValueError("field_line is empty.")

    if not np.all(np.isfinite(points)):
        raise ValueError("field_line contains NaN or infinite values.")

    if not 0 <= k_min <= k_max:
        raise ValueError("Require 0 <= k_min <= k_max.")

    x = points[:, 0]
    y = points[:, 1]

    # 2. Check radial domain
    if np.any((x < 0) | (x > 2)):
        raise ValueError("Some points lie outside the radial domain.")

    # 3. Account for poloidal periodicity
    y = np.mod(y, 2*np.pi)

    # 4. Normalize coordinates if requested
    if norm == "none":
        eps_0 = 2*np.pi

    elif norm == "global":
        x = x/2
        y = y/(2*np.pi)
        eps_0 = 1.0

    else:
        raise ValueError("norm must be 'none' or 'global'.")

    points = np.column_stack((x, y))

    # 5. Generate dyadic box sizes
    k_values = np.arange(k_min, k_max+1)
    eps_values = eps_0*2.0**(-k_values)

    # 6. Count occupied boxes
    box_counts = np.zeros(len(eps_values), dtype=int)

    for i, eps in enumerate(eps_values):

        # Assign each point to a box
        box_indices = np.floor(points/eps).astype(np.int64)

        # Account for the closed upper radial boundary
        nx = int(np.ceil((2 if norm == "none" else 1)/eps))
        box_indices[:, 0] = np.minimum(box_indices[:, 0], nx-1)

        # Ensure periodic poloidal box indices
        ny = 2**int(k_values[i])
        box_indices[:, 1] %= ny

        # Count unique occupied boxes
        box_counts[i] = len(np.unique(box_indices, axis=0))

    # 7. Compute logarithmic values
    log_inv_eps = np.log(1/eps_values)
    log_counts = np.log(box_counts)

    # 8. Compute local scaling exponents
    local_slopes = np.diff(log_counts)/np.diff(log_inv_eps)

    eps_mid = np.sqrt(eps_values[:-1]*eps_values[1:])

    return {
        "norm": norm,
        "k_values": k_values,
        "eps_values": eps_values,
        "box_counts": box_counts,
        "log_inv_eps": log_inv_eps,
        "log_counts": log_counts,
        "eps_mid": eps_mid,
        "local_slopes": local_slopes,
        "n_points": len(points),
        "n_unique_points": len(np.unique(points, axis=0))
    }


def plot_box_counting(bc_results, ax=None, label=None, color=None):

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        bc_results["log_inv_eps"],
        bc_results["log_counts"],
        marker="o",
        markersize=4,
        color=color,
        label=label
    )

    ax.set_xlabel(r"$\ln(1/\epsilon)$")
    ax.set_ylabel(r"$\ln N(\epsilon)$")
    ax.grid(alpha=0.3)

    if label is not None:
        ax.legend()

    return ax


def plot_configuration_box_counting(
    results,
    config_id=None,
    k_min=0,
    k_max=15
):

    field_lines = results["field_lines"]
    initial_conditions = results["initial_conditions"]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5),
        sharey=True
    )

    bc_results = {
        "none": [],
        "global": []
    }

    for ax, norm in zip(axes, ["none", "global"]):

        for i, field_line in enumerate(field_lines):

            bc = box_counting(field_line, norm=norm, k_min=k_min, k_max=k_max)

            bc_results[norm].append(bc)

            x_initial = initial_conditions[i, 0]

            plot_box_counting(bc, ax=ax, label=fr"$x_{{init}}={x_initial:.4f}$")

        ax.set_title(
            "No normalization" if norm == "none"
            else "Global normalization"
        )

    if config_id is not None:
        fig.suptitle(f"Configuration {config_id}")

    fig.tight_layout()
    plt.show()

    return bc_results