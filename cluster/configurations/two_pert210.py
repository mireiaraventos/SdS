import numpy as np
from pyoculus.fields.slab_bfield_two_pert import SlabBfieldTwoPert
from pyoculus.maps import ToroidalBfieldSection
from pyoculus.solvers import PoincarePlot, FixedPoint, Manifold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import json
from pathlib import Path

# Configuration number
config_id = 210

# Results directory, independent of the working directory
cluster_dir = Path(__file__).resolve().parent.parent
results_dir = cluster_dir / "manifold_results"
results_dir.mkdir(parents=True, exist_ok=True)
params_path = (cluster_dir/"configurations/parameters"/f"parameters_{config_id}.json")

with open(params_path, "r", encoding="utf-8") as f:
    field_params = json.load(f)

with open(results_dir / f"parameters_{config_id}.json", "w") as f:
    json.dump(field_params, f, indent=4)

print(f"Parameters saved to {results_dir}")

field = SlabBfieldTwoPert(**field_params)

xs1 = field.x0 + field.n1 / (field.iota_prime * field.m1)
xs2 = field.x0 + field.n2 / (field.iota_prime * field.m2)

map = ToroidalBfieldSection(field, domain=[(0,2), (0, 2*np.pi)], type="dopri5", rtol=1e-10, nsteps=200000)
map_pr = ToroidalBfieldSection(field, domain=[(0,2), (0, 2*np.pi)], type="dopri5", rtol=1e-12, atol=1e-14, nsteps=400000)


# X-points island 1:
fp1 = FixedPoint(map)
fp1.find(t = 2, guess = np.array([xs1, 0.]), method="scipy.root")  
fp1_pr = FixedPoint(map_pr)
fp1_pr.find(t = 2, guess = np.array([xs1, 0.]), method="scipy.root")  

fp2 = FixedPoint(map)
fp2.find(t = 2, guess = np.array(fp1.coords[1]), method="scipy.root")
fp2_pr = FixedPoint(map_pr)
fp2_pr.find(t = 2, guess = np.array(fp1_pr.coords[1]), method="scipy.root")

fp3 = FixedPoint(map)
fp3.find(t = 2, guess = np.array([1.2921, 6.28318]), method="scipy.root")
fp3_pr = FixedPoint(map_pr)
fp3_pr.find(t = 2, guess = np.array([1.2921, 6.28318]), method="scipy.root")

# X-points island 2:
fp4 = FixedPoint(map)
fp4.find(t = 1, guess = np.array([xs2, 0.]), method="scipy.root")
fp4_pr = FixedPoint(map_pr)
fp4_pr.find(t = 1, guess = np.array([xs2, 0.]), method="scipy.root")

fp5 = FixedPoint(map)
fp5.find(t = 1, guess = np.array([0.684, 6.23]), method="scipy.root")  
fp5_pr = FixedPoint(map_pr)
fp5_pr.find(t = 1, guess = np.array([0.684, 6.23]), method="scipy.root")  

# O-points island 1:
ofp1 = FixedPoint(map)
ofp1.find_with_iota(n = field.n1, m = field.m1, guess = np.array([xs1, np.pi/2]), method="scipy.root") 
ofp1_pr = FixedPoint(map_pr)
ofp1_pr.find_with_iota(n = field.n1, m = field.m1, guess = np.array([xs1, np.pi/2]), method="scipy.root") 

ofp2 = FixedPoint(map)
ofp2.find_with_iota(n = field.n1, m = field.m1, guess = np.array(ofp1.coords[1]), method="scipy.root")
ofp2_pr = FixedPoint(map_pr)
ofp2_pr.find_with_iota(n = field.n1, m = field.m1, guess = np.array(ofp1_pr.coords[1]), method="scipy.root")

# O-points island 2:
ofp3 = FixedPoint(map)
ofp3.find_with_iota(n = field.n2, m = field.m2, guess = np.array([xs2, 3]), method="scipy.root")


# Manifolds:
# Island 1 bottom:
manifold1 = Manifold(
    map, fp2, fp1,
    dir1=ofp1.coords[0] - fp2.coords[0],
    dir2=ofp1.coords[0] - fp1.coords[0]
)

manifold2 = Manifold(
    map_pr, fp2_pr, fp1_pr,
    dir1=ofp1_pr.coords[0] - fp2_pr.coords[0],
    dir2=ofp1_pr.coords[0] - fp1_pr.coords[0],
    first_stable=False
)

# Island 1 top:
manifold3 = Manifold(
    map_pr, fp2_pr, fp3_pr,
    dir1=ofp2_pr.coords[0] - fp2_pr.coords[0],
    dir2=ofp2_pr.coords[0] - fp3_pr.coords[0]
)

manifold4 = Manifold(
    map_pr, fp2_pr, fp3_pr,
    dir1=ofp2_pr.coords[0] - fp2_pr.coords[0],
    dir2=ofp2_pr.coords[0] - fp3_pr.coords[0],
    first_stable=False
)


# Island 2:
manifold5 = Manifold(
    map, fp4, fp5,
    dir1=ofp3.coords[0] - fp4.coords[0],
    dir2=ofp3.coords[0] - fp5.coords[0]
)

manifold6 = Manifold(
    map, fp4, fp5,
    dir1=ofp3.coords[0] - fp4.coords[0],
    dir2=ofp3.coords[0] - fp5.coords[0],
    first_stable=False
)

for i, manifold in enumerate([manifold1, manifold2, manifold3, manifold4, manifold5, manifold6], start=1):
    manifold.vector_s = np.real_if_close(manifold.vector_s)
    manifold.vector_u = np.real_if_close(manifold.vector_u)


# Test manifold configurations:# Directory for this configuration's results

manifold1.find_clinics_exhaustive(first_guess_eps_s=1e-4, first_guess_eps_u=1e-4, ERR=4e-3)
stable1, unstable1 = manifold1.compute_adaptive2(tol=4e-3, max_periods=20, max_points=1000, n_u_extra=1, n_s_extra=1)

manifold2.find_clinics_exhaustive(first_guess_eps_s=1e-3, first_guess_eps_u=1e-3, ERR=4e-3)
stable2, unstable2 = manifold2.compute_adaptive2(tol=4e-3, max_periods=20, max_points=1000, n_u_extra=1, n_s_extra=1)

manifold3.find_clinics_exhaustive(first_guess_eps_s=1e-3, first_guess_eps_u=1e-3, ERR=4e-3)
stable3, unstable3 = manifold3.compute_adaptive2(tol=4e-3, max_periods=20, max_points=1000, n_u_extra=1, n_s_extra=1)

manifold4.find_clinics_exhaustive(first_guess_eps_s=1e-3, first_guess_eps_u=1e-3, ERR=4e-3)
stable4, unstable4 = manifold4.compute_adaptive2(tol=4e-3, max_periods=20, max_points=1000, n_u_extra=1, n_s_extra=1)

manifold5.find_clinics_exhaustive(first_guess_eps_s=1e-4, first_guess_eps_u=1e-4, ERR=4e-3)
stable5, unstable5 = manifold5.compute_adaptive2(tol=4e-3, max_periods=20, max_points=1000, n_u_extra=1, n_s_extra=1)

manifold6.find_clinics_exhaustive(first_guess_eps_s=1e-4, first_guess_eps_u=1e-4, ERR=4e-3)
stable6, unstable6 = manifold6.compute_adaptive2(tol=4e-3, max_periods=20, max_points=1000, n_u_extra=1, n_s_extra=1)

stable_unwrapped1 = stable1.copy()
unstable_unwrapped1 = unstable1.copy()
stable_unwrapped1[:, 1] = np.unwrap(stable1[:, 1], period=2*np.pi)
unstable_unwrapped1[:, 1] = np.unwrap(unstable1[:, 1], period=2*np.pi)

stable_unwrapped2 = stable2.copy()
unstable_unwrapped2 = unstable2.copy()
stable_unwrapped2[:, 1] = np.unwrap(stable2[:, 1], period=2*np.pi)
unstable_unwrapped2[:, 1] = np.unwrap(unstable2[:, 1], period=2*np.pi)

stable_unwrapped3 = stable3.copy()
unstable_unwrapped3 = unstable3.copy()
stable_unwrapped3[:, 1] = np.unwrap(stable3[:, 1], period=2*np.pi)
unstable_unwrapped3[:, 1] = np.unwrap(unstable3[:, 1], period=2*np.pi)

stable_unwrapped4 = stable4.copy()
unstable_unwrapped4 = unstable4.copy()
stable_unwrapped4[:, 1] = np.unwrap(stable4[:, 1], period=2*np.pi)
unstable_unwrapped4[:, 1] = np.unwrap(unstable4[:, 1], period=2*np.pi)

# Save manifold arrays
np.savez_compressed(
    results_dir / f"manifolds_{config_id}.npz",
    stable1=stable1,
    unstable1=unstable1,
    stable2=stable2,
    unstable2=unstable2,
    stable3=stable3,
    unstable3=unstable3,
    stable4=stable4,
    unstable4=unstable4,
    stable5=stable5,
    unstable5=unstable5,
    stable6=stable6,
    unstable6=unstable6,
    stable_unwrapped1=stable_unwrapped1,
    unstable_unwrapped1=unstable_unwrapped1,
    stable_unwrapped2=stable_unwrapped2,
    unstable_unwrapped2=unstable_unwrapped2,
    stable_unwrapped3=stable_unwrapped3,
    unstable_unwrapped3=unstable_unwrapped3,
    stable_unwrapped4=stable_unwrapped4,
    unstable_unwrapped4=unstable_unwrapped4
)

print(f"Manifold results saved to {results_dir}")