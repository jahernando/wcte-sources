"""
Vertex reconstruction for WCTE NiCf calibration sources.

Fits the vertex position (x, y, z) and time (tv) from PMT hit times,
minimizing the chi2 of the time residuals:
    chi2 = sum_i ( (ti - tv - di/c_water)^2 ) / sigma_t^2

where di = distance from vertex to PMT_i, c_water = c/n_water.

Detector: cylinder, height 4 m, radius 2 m, origin at center.
"""

import numpy as np
from scipy.optimize import minimize


# -- constants ----------------------------------------------------------------

C_VACUUM   = 0.2998      # m/ns  (speed of light in vacuum)
N_WATER    = 1.33         # refractive index of water
C_WATER    = C_VACUUM / N_WATER  # m/ns

DETECTOR_RADIUS = 2.0     # m
DETECTOR_HALF_H = 2.0     # m  (half-height, total = 4 m)

SIGMA_T    = 1.0          # ns, time resolution of PMTs


# -- core functions -----------------------------------------------------------

def expected_times(vertex, positions):
    """Compute expected arrival times: tv + di / c_water.

    Parameters
    ----------
    vertex : array-like, shape (4,)
        (x, y, z, tv) — vertex position [m] and time [ns].
    positions : array-like, shape (n, 3)
        PMT positions (x, y, z) in metres.

    Returns
    -------
    t_expected : ndarray, shape (n,)
    """
    xyz = np.asarray(vertex[:3])
    tv  = vertex[3]
    distances = np.linalg.norm(positions - xyz, axis=1)
    return tv + distances / C_WATER


def chi2(vertex, positions, times):
    """Chi2 of time residuals.

    Parameters
    ----------
    vertex : array-like, shape (4,)
    positions : array-like, shape (n, 3)
    times : array-like, shape (n,)
        Measured hit times [ns].

    Returns
    -------
    float
    """
    residuals = times - expected_times(vertex, positions)
    return np.sum(residuals**2) / SIGMA_T**2


def fit_vertex(positions, times, x0=None):
    """Fit vertex (x, y, z, tv) from PMT hit times.

    Parameters
    ----------
    positions : array-like, shape (n, 3)
        PMT positions [m].
    times : array-like, shape (n,)
        Measured hit times [ns].
    x0 : array-like, shape (4,), optional
        Initial guess.  If None, estimated from the data.

    Returns
    -------
    result : dict
        x      : fitted (x, y, z, tv)
        chi2   : chi2 value at minimum
        ndof   : degrees of freedom (n_hits - 4)
        success: optimizer converged
        residuals: time residuals per hit [ns]
    """
    positions = np.asarray(positions, dtype=float)
    times     = np.asarray(times, dtype=float)
    n_hits    = len(times)

    if x0 is None:
        x0 = _initial_guess(positions, times)

    res = minimize(chi2, x0, args=(positions, times), method='L-BFGS-B')

    fitted  = res.x
    resid   = times - expected_times(fitted, positions)
    chi2val = np.sum(resid**2) / SIGMA_T**2
    ndof    = n_hits - 4

    return dict(
        x         = fitted,
        chi2      = chi2val,
        ndof      = ndof,
        chi2_ndof = chi2val / ndof if ndof > 0 else np.inf,
        success   = res.success,
        residuals = resid,
    )


def _initial_guess(positions, times):
    """Estimate initial vertex from earliest hits."""
    idx   = np.argsort(times)[:3]
    x0    = positions[idx].mean(axis=0)
    t0    = times[idx].min() - np.linalg.norm(x0 - positions[idx[0]]) / C_WATER
    return np.append(x0, t0)


# -- toy MC for testing -------------------------------------------------------

def random_vertex_in_sphere(centre, radius, tv, rng=None):
    """Generate a random vertex uniformly inside a sphere.

    Parameters
    ----------
    centre : array-like, shape (3,)
        Centre of the sphere (x0, y0, z0) [m].
    radius : float
        Radius of the sphere [m].
    tv : float
        Vertex time [ns].
    rng : numpy Generator, optional

    Returns
    -------
    vertex : ndarray, shape (4,)
        (x, y, z, tv)
    """
    if rng is None:
        rng = np.random.default_rng()
    centre = np.asarray(centre, dtype=float)
    # uniform in sphere: random direction * r^(1/3)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    r = radius * rng.random()**(1.0 / 3.0)
    xyz = centre + r * direction
    return np.array([xyz[0], xyz[1], xyz[2], tv])


def generate_toy_event(vertex_true, n_hits=12, sigma_t=SIGMA_T, seed=None):
    """Generate a toy event with PMTs on the WCTE cylinder.

    Parameters
    ----------
    vertex_true : array-like, shape (4,)
        True (x, y, z, tv).
    n_hits : int
    sigma_t : float
        Time smearing [ns].
    seed : int, optional

    Returns
    -------
    positions : ndarray, shape (n_hits, 3)
    times     : ndarray, shape (n_hits,)
    """
    rng = np.random.default_rng(seed)
    positions = _random_pmt_positions(n_hits, rng)
    distances = np.linalg.norm(positions - vertex_true[:3], axis=1)
    times = vertex_true[3] + distances / C_WATER + rng.normal(0, sigma_t, n_hits)
    return positions, times


def _random_pmt_positions(n, rng):
    """Sample n random points on the WCTE cylinder surface."""
    positions = []
    # areas: barrel = 2*pi*R*H, caps = 2*pi*R^2
    R = DETECTOR_RADIUS
    H = 2 * DETECTOR_HALF_H
    area_barrel = 2 * np.pi * R * H
    area_caps   = 2 * np.pi * R**2
    p_barrel    = area_barrel / (area_barrel + area_caps)

    for _ in range(n):
        if rng.random() < p_barrel:
            # barrel
            phi = rng.uniform(0, 2 * np.pi)
            z   = rng.uniform(-DETECTOR_HALF_H, DETECTOR_HALF_H)
            positions.append([R * np.cos(phi), R * np.sin(phi), z])
        else:
            # cap (top or bottom)
            sign = rng.choice([-1, 1])
            r    = R * np.sqrt(rng.random())
            phi  = rng.uniform(0, 2 * np.pi)
            positions.append([r * np.cos(phi), r * np.sin(phi), sign * DETECTOR_HALF_H])
    return np.array(positions)


# -- main: demo --------------------------------------------------------------

if __name__ == '__main__':

    # source sphere: centre, radius, and vertex time
    sphere_centre = np.array([0.3, -0.2, 0.5])  # m
    sphere_radius = 0.5                           # m
    tv0           = 100.0                          # ns

    print(f"Source sphere: centre=({sphere_centre[0]:.2f}, {sphere_centre[1]:.2f}, "
          f"{sphere_centre[2]:.2f}) m, radius={sphere_radius:.2f} m, tv={tv0:.2f} ns\n")

    # run several toy experiments
    n_toys = 1000
    pulls  = []
    rng_vtx = np.random.default_rng(42)

    for i in range(n_toys):
        vertex_true = random_vertex_in_sphere(sphere_centre, sphere_radius, tv0, rng=rng_vtx)
        pos, t = generate_toy_event(vertex_true, n_hits=12, seed=i)
        result = fit_vertex(pos, t)

        pulls.append(result['x'] - vertex_true)

        if i < 5:
            r = result
            print(f"Toy {i}: fitted x=({r['x'][0]:+.3f}, {r['x'][1]:+.3f}, "
                  f"{r['x'][2]:+.3f}) m, tv={r['x'][3]:.2f} ns  "
                  f"chi2/ndof={r['chi2_ndof']:.2f}  success={r['success']}")

    pulls = np.array(pulls)
    print(f"\n--- {n_toys} toys ---")
    print(f"Mean  bias (x, y, z, tv): {pulls.mean(axis=0)}")
    print(f"Stdev      (x, y, z, tv): {pulls.std(axis=0)}")
