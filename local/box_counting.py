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


def compute_fractal_dimension(
    bc_results,
    min_boxes=10,
    max_occupancy=0.2,
    max_curvature=0.05,
    min_fit_points=4,
    max_std_slopes=0.15
):
    """
    Estimate the fractal dimension of a field line by identifying
    a linear scaling interval in its box-counting curve using
    numerical curvature.

    Parameters
    ----------
    bc_results : dict
        Results returned by box_counting().
    min_boxes : int
        Minimum number of occupied boxes.
    max_occupancy : float
        Maximum ratio of occupied boxes to unique sampled points.
    max_curvature : float
        Maximum absolute numerical curvature allowed within
        the scaling interval.
    min_fit_points : int
        Minimum number of consecutive scales in the interval.
    max_std_slopes : float
        Maximum standard deviation of the consecutive local slopes.

    Returns
    -------
    dict
        Estimated fractal dimension, selected scaling interval,
        fit diagnostics and all valid candidate intervals.
    """

    X = bc_results["log_inv_eps"]
    Y = bc_results["log_counts"]
    N = bc_results["box_counts"]
    k_values = bc_results["k_values"]
    eps_values = bc_results["eps_values"]
    n_unique = bc_results["n_unique_points"]

    if min_fit_points < 3:
        raise ValueError("At least three fitting points are required.")

    curvature_results = compute_box_counting_curvature(bc_results)
    curvature = curvature_results["curvature"]

    # Exclude coarse and fine-scale saturation regions
    occupancy = N / n_unique

    valid_scales = (
        (N >= min_boxes)
        & (occupancy <= max_occupancy)
    )

    candidates = []

    # Examine all possible contiguous scaling intervals
    for a in range(len(X) - min_fit_points + 1):
        for b in range(a + min_fit_points - 1, len(X)):

            # 1. Check that all scales satisfy the occupancy criteria
            if not np.all(valid_scales[a:b+1]):
                continue

            # 2. Extract curvature at the interior points
            interval_curvature = curvature[a:b-1]

            # Check maximum curvature
            if np.any(interval_curvature > max_curvature):
                continue

            # 3. Compute consecutive local slopes
            local_slopes = (
                np.diff(Y[a:b+1]) / np.diff(X[a:b+1])
            )

            std_slopes = np.std(local_slopes)

            # Check slope stability
            if std_slopes > max_std_slopes:
                continue

            # 4. Compute D using the mean slope
            D_mean = np.mean(local_slopes)

            # 5. Compute D using linear regression
            X_fit = X[a:b+1]
            Y_fit = Y[a:b+1]

            D_fit, intercept = np.polyfit(X_fit, Y_fit, 1)

            Y_pred = D_fit * X_fit + intercept

            # Coefficient of determination
            ss_res = np.sum((Y_fit - Y_pred)**2)
            ss_tot = np.sum((Y_fit - np.mean(Y_fit))**2)

            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

            # 6. Store candidate interval and diagnostics
            candidates.append({
                "a": a,
                "b": b,
                "D_mean": D_mean,
                "D_fit": D_fit,
                "intercept": intercept,
                "r2": r2,
                "mean_curvature": np.mean(interval_curvature),
                "max_curvature": np.max(interval_curvature),
                "std_slopes": std_slopes,
                "k_fit_min": k_values[a],
                "k_fit_max": k_values[b],
                "eps_fit_min": eps_values[b],
                "eps_fit_max": eps_values[a],
                "n_fit_points": b - a + 1
            })

    # No valid scaling interval found
    if not candidates:
        return {
            "valid": False,
            "D_mean": np.nan,
            "D_fit": np.nan,
            "intercept": np.nan,
            "r2": np.nan,
            "mean_curvature": np.nan,
            "max_curvature": np.nan,
            "std_slopes": np.nan,
            "k_fit_min": None,
            "k_fit_max": None,
            "eps_fit_min": np.nan,
            "eps_fit_max": np.nan,
            "n_fit_points": 0,
            "a": None,
            "b": None,
            "valid_scales": valid_scales,
            "candidates": []
        }

    # Select the longest interval.
    # In case of a tie, select the lowest mean curvature.
    best = min(
        candidates,
        key=lambda c: (
            -c["n_fit_points"],
            c["mean_curvature"]
        )
    )

    return {
        "valid": True,
        **best,
        "valid_scales": valid_scales,
        "candidates": candidates
    }


def compute_box_counting_curvature(bc_results):
    """
    Compute the numerical curvature of the box-counting
    curve using centered finite differences.

    Parameters
    ----------
    bc_results : dict
        Results returned by box_counting().

    Returns
    -------
    dict
        Subdivision levels, logarithmic coordinates,
        first and second derivatives, signed curvature
        and absolute curvature.
    """

    X = bc_results["log_inv_eps"]
    Y = bc_results["log_counts"]
    k_values = bc_results["k_values"]

    if len(X) < 3:
        raise ValueError("At least three box sizes are required.")

    h = np.log(2)

    # First derivative
    dY = (Y[2:] - Y[:-2]) / (2*h)

    # Second derivative
    d2Y = (Y[2:] - 2*Y[1:-1] + Y[:-2]) / h**2

    # Signed curvature
    signed_curvature = d2Y / (1 + dY**2)**1.5

    # Absolute curvature
    curvature = np.abs(signed_curvature)

    return {
        "k_values": k_values[1:-1],
        "log_inv_eps": X[1:-1],
        "log_counts": Y[1:-1],
        "dY": dY,
        "d2Y": d2Y,
        "signed_curvature": signed_curvature,
        "curvature": curvature
    }


def plot_box_counting_curvature(
    bc_results,
    title=None,
    min_boxes=3,
    max_occupancy=0.2,
    max_curvature=0.05,
    min_fit_points=4,
    max_std_slopes=0.15
):

    # Compute numerical curvature
    curvature_results = compute_box_counting_curvature(
        bc_results
    )

    # Compute fractal dimension
    dimension_results = compute_fractal_dimension(
        bc_results,
        min_boxes=min_boxes,
        max_occupancy=max_occupancy,
        max_curvature=max_curvature,
        min_fit_points=min_fit_points,
        max_std_slopes=max_std_slopes
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(8, 10),
        sharex=True
    )

    X = bc_results["log_inv_eps"]
    Y = bc_results["log_counts"]
    X_curv = curvature_results["log_inv_eps"]

    # 1. Box-counting curve
    axes[0].plot(
        X,
        Y,
        marker="o",
        label="Box counting"
    )

    axes[0].set_ylabel(r"$\ln N(\epsilon)$")

    # 2. First derivative
    axes[1].plot(
        X_curv,
        curvature_results["dY"],
        marker="o",
        label="Numerical derivative"
    )

    axes[1].axhline(
        1, color="gray", linestyle="--", alpha=0.5
    )
    axes[1].axhline(
        2, color="gray", linestyle="--", alpha=0.5
    )

    axes[1].set_ylabel(r"$D_{\mathrm{eff}}$")
    axes[1].set_ylim(-0.1, 2.1)

    # 3. Numerical curvature
    axes[2].plot(
        X_curv,
        curvature_results["curvature"],
        marker="o",
        label="Numerical curvature"
    )

    axes[2].axhline(
        max_curvature,
        color="red",
        linestyle=":",
        alpha=0.7,
        label=rf"$\mathcal{{K}}_{{\max}}={max_curvature:.3f}$"
    )

    axes[2].set_ylabel(r"$\mathcal{K}$")
    axes[2].set_xlabel(r"$\ln(1/\epsilon)$")

    # Shade excluded coarse and fine scales
    valid_scales = dimension_results["valid_scales"]
    valid_indices = np.where(valid_scales)[0]

    for ax in axes:

        if len(valid_indices) > 0:

            first_valid = valid_indices[0]
            last_valid = valid_indices[-1]

            if first_valid > 0:
                ax.axvspan(
                    X[0],
                    X[first_valid],
                    color="gray",
                    alpha=0.1
                )

            if last_valid < len(X) - 1:
                ax.axvspan(
                    X[last_valid],
                    X[-1],
                    color="gray",
                    alpha=0.1
                )

        else:
            ax.axvspan(
                X[0], X[-1],
                color="gray",
                alpha=0.1
            )

    # Highlight the selected scaling interval
    if dimension_results["valid"]:

        a = dimension_results["a"]
        b = dimension_results["b"]

        D_mean = dimension_results["D_mean"]
        D_fit = dimension_results["D_fit"]
        intercept = dimension_results["intercept"]
        mean_curvature = dimension_results["mean_curvature"]
        r2 = dimension_results["r2"]

        X_fit = X[a:b+1]

        # Highlight interval in all three plots
        for ax in axes:
            ax.axvspan(
                X[a],
                X[b],
                color="green",
                alpha=0.12,
                label="Scaling interval"
            )

        # Linear regression in the box-counting plot
        axes[0].plot(
            X_fit,
            D_fit * X_fit + intercept,
            color="green",
            linestyle="--",
            linewidth=2,
            label=rf"$D_{{fit}}={D_fit:.3f}$, $R^2={r2:.4f}$"
        )

        # Computed dimension in the derivative plot
        axes[1].hlines(
            D_mean,
            xmin=X[a],
            xmax=X[b],
            color="green",
            linestyle="--",
            linewidth=2,
            label=rf"$D={D_mean:.3f}$"
        )

        # Mean curvature in the curvature plot
        axes[2].hlines(
            mean_curvature,
            xmin=X[a],
            xmax=X[b],
            color="green",
            linestyle="--",
            linewidth=2,
            label=rf"$\overline{{\mathcal{{K}}}}={mean_curvature:.4f}$"
        )

    else:
        axes[0].text(
            0.05, 0.95,
            "No valid scaling interval found",
            transform=axes[0].transAxes,
            verticalalignment="top",
            color="red"
        )

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="best")

    if title is not None:
        fig.suptitle(title)

    fig.tight_layout()
    plt.show()

    return dimension_results