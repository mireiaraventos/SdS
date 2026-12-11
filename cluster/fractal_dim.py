import numpy as np
import matplotlib.pyplot as plt

def plot_local_slopes(bc_results, ax=None, label=None, color=None):

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        np.log(1 / bc_results["eps_mid"]),
        bc_results["local_slopes"],
        marker="o",
        markersize=4,
        color=color,
        label=label
    )

    ax.axhline(1, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(2, color="gray", linestyle="--", alpha=0.5)

    ax.set_xlabel(r"$\ln(1/\epsilon)$")
    ax.set_ylabel(r"$D_{\mathrm{eff}}$")
    ax.grid(alpha=0.3)

    if label is not None:
        ax.legend()

    return ax