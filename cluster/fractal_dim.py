import numpy as np
from pathlib import Path
import argparse
import time

cluster_dir = Path("/home/raventos/SdS/cluster")

chaos_samples_dir = cluster_dir / "chaos_samples" / "loaded"
fractal_dim_dir = cluster_dir / "fractal_dim"

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from box_counting import box_counting, compute_fractal_dimension


def load_chaos_sample(config_id, n_lines):
    path = chaos_samples_dir / f"chaos_sample_{config_id}_Nl{n_lines}.npz"

    if not path.exists():
        raise FileNotFoundError(f"Chaos sample not found: {path}")

    with np.load(path) as data:
        results = {key: data[key] for key in data.files}

    return results

def compute_configuration_dimensions(
    config_id,
    n_lines,
    norm="global",
    k_min=0,
    k_max=25,
    **dimension_kwargs
):
    """
    Compute the effective box-counting dimension of each
    sampled field line in a configuration.
    """

    results = load_chaos_sample(config_id, n_lines)

    field_lines = results["field_lines"]
    n_lines = len(field_lines)

    dimensions = np.full(n_lines, np.nan)
    dimension_results = []

    for i, field_line in enumerate(field_lines):

        bc = box_counting(
            field_line,
            norm=norm,
            k_min=k_min,
            k_max=k_max
        )

        dim = compute_fractal_dimension(
            bc,
            **dimension_kwargs
        )

        if dim["valid"]:
            dimensions[i] = dim["D_fit"]

        dimension_results.append(dim)

        if (i + 1) % 10 == 0 or i + 1 == n_lines:
            print(
                f"Processed {i + 1}/{n_lines} field lines",
                flush=True
            )

    return {
        "config_id": config_id,
        "norm": norm,
        "dimensions": dimensions,
        "dimension_results": dimension_results,
        "initial_conditions": results["initial_conditions"],
        "x_left": results["x_left"],
        "x_right": results["x_right"]
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Compute fractal dimensions for a configuration."
    )

    parser.add_argument("config_id", type=int)

    # Box-counting parameters
    parser.add_argument(
        "--norm",
        choices=["none", "global"],
        default="global"
    )
    parser.add_argument("--k_min", type=int, default=0)
    parser.add_argument("--k_max", type=int, default=25)

    # Scaling interval selection parameters
    parser.add_argument("--min_boxes", type=int, default=10)
    parser.add_argument("--max_occupancy", type=float, default=0.2)
    parser.add_argument("--max_curvature", type=float, default=0.05)
    parser.add_argument("--min_fit_points", type=int, default=4)
    parser.add_argument("--max_std_slopes", type=float, default=0.15)

    args = parser.parse_args()

    config_id = args.config_id

    fractal_dim_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        fractal_dim_dir / f"fractal_dim_{config_id}_Nl100.npz"
    )

    dimension_kwargs = {
        "min_boxes": args.min_boxes,
        "max_occupancy": args.max_occupancy,
        "max_curvature": args.max_curvature,
        "min_fit_points": args.min_fit_points,
        "max_std_slopes": args.max_std_slopes
    }

    print("=" * 50)
    print(f"Configuration: {config_id}")
    print(f"Normalization: {args.norm}")
    print(f"k_min: {args.k_min}")
    print(f"k_max: {args.k_max}")

    for key, value in dimension_kwargs.items():
        print(f"{key}: {value}")

    print("=" * 50, flush=True)

    start_time = time.time()

    # Compute dimensions
    results = compute_configuration_dimensions(
        config_id,
        norm=args.norm,
        k_min=args.k_min,
        k_max=args.k_max,
        **dimension_kwargs
    )

    # Save computation parameters together with the results
    results["k_min"] = args.k_min
    results["k_max"] = args.k_max
    results.update(dimension_kwargs)

    # Save results
    np.savez_compressed(output_path, **results)

    # Computation summary
    dimensions = results["dimensions"]

    n_lines = len(dimensions)
    n_valid = np.sum(np.isfinite(dimensions))
    n_invalid = n_lines - n_valid

    elapsed = time.time() - start_time

    print("=" * 50)
    print(f"Configuration {config_id} completed")
    print(f"Number of field lines: {n_lines}")
    print(f"Valid dimensions: {n_valid}")
    print(f"Invalid dimensions: {n_invalid}")
    print(f"Elapsed time: {elapsed / 60:.2f} min")
    print(f"Results saved to: {output_path}")
    print("=" * 50, flush=True)