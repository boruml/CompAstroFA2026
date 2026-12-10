import numpy as np
import matplotlib.pyplot as plt
import time


# Physical constants

c = 2.99792458e8             # speed of light (m/s)
sigma_T = 6.652e-25          # thompson cross-section (cm^2)

R_sun = 696340e3             # solar radius (m)
R_edge = 0.9 * R_sun

N_center = 2.5e26            # electron density (cm^-3)
scale_height = 0.096 * R_sun


# Solar density and diffusion coefficient

def electron_density(r):

    return N_center * np.exp(-r / scale_height)


def mean_free_path(r):

    ne = electron_density(r)

    # Convert cm to m
    return 1.0 / (ne * sigma_T) / 100.0


def diffusion_coefficient(r):

    return c * mean_free_path(r) / 3.0


# Constant-density Monte Carlo calibration

def simulate_slab(rng, optical_depth=10.0):

    """
    Simulate one photon crossing a homogeneous slab.

    Returns:
        dimensionless travel time if transmitted,
        None if reflected.
    """

    x = 0.0
    mu = 1.0

    dimensionless_time = 0.0

    while True:

        # Exponential scattering distance in units of MFP
        distance = -np.log(max(rng.random(), 1e-15))

        # Distance to slab boundary, measured along trajectory
        if mu > 0:
            boundary_distance = (optical_depth - x) / mu
            transmitted = True
        elif mu < 0:
            boundary_distance = -x / mu
            transmitted = False
        else:
            boundary_distance = np.inf

        # Photon reaches a boundary before scattering
        if boundary_distance <= distance:

            dimensionless_time += boundary_distance

            if transmitted:
                return dimensionless_time

            return None

        # Photon scatters
        x += mu * distance
        dimensionless_time += distance

        # Isotropic scattering in 3D
        mu = rng.uniform(-1.0, 1.0)

def calibrate_transport(rng, number_of_photons):

    """
    Generate a distribution of transmitted photon
    travel times through a slab of optical depth 10.
    """

    times = []

    trials = 0

    start = time.perf_counter()

    while len(times) < number_of_photons:

        result = simulate_slab(rng)

        trials += 1

        if result is not None:
            times.append(result)

    elapsed = time.perf_counter() - start

    times = np.array(times)

    print("\n--- Slab Calibration ---")
    print(f"Successful photons: {len(times)}")
    print(f"Total trials: {trials}")
    print(f"Transmission probability: "
          f"{len(times) / trials:.4f}")
    print(f"Mean dimensionless travel time: "
          f"{np.mean(times):.3f}")
    print(f"Median dimensionless travel time: "
          f"{np.median(times):.3f}")
    print(f"Calibration time: {elapsed:.2f} seconds")

    return times


# Part 2: Solar photon diffusion

def simulate_solar_photon(rng, eta=0.05,
                          max_steps=1000000):

    position = np.zeros(3)

    elapsed_time = 0.0

    for step in range(max_steps):

        r = np.linalg.norm(position)

        if r >= R_edge:
            return elapsed_time, step

        D = diffusion_coefficient(r)

        dt = eta**2 * scale_height**2 / (6.0 * D)

        # Gradient of the diffusion coefficient
        if r > 0:

            grad_D = (
                D / scale_height
            ) * position / r

        else:
            grad_D = np.zeros(3)

        # Three independent Gaussian random increments
        dW = rng.normal(0.0, np.sqrt(dt), size=3)

        # Ito update
        displacement = (
            grad_D * dt
            + np.sqrt(2.0 * D) * dW
        )

        new_position = position + displacement

        new_r = np.linalg.norm(new_position)

        # Check whether the photon crossed the boundary
        if new_r >= R_edge:

            # Interpolate the boundary crossing fraction
            a = np.dot(displacement, displacement)
            b = np.dot(position, displacement)
            c = np.dot(position, position) - R_edge**2

            fraction = (
                -b + np.sqrt(b**2 - a*c)
            ) / a

            fraction = np.clip(fraction, 0.0, 1.0)

            elapsed_time += fraction * dt

            return elapsed_time, step + 1

        position = new_position

        elapsed_time += dt

    return np.nan, max_steps


# Part 3: Run solar ensemble

def simulate_solar(rng, number_of_photons, eta):

    times = []
    steps = []

    start = time.perf_counter()

    for i in range(number_of_photons):

        travel_time, number_steps = simulate_solar_photon(
            rng,
            eta=eta
        )

        times.append(travel_time)
        steps.append(number_steps)

        if (i + 1) % 100 == 0:
            print(
                f"Completed {i + 1}/"
                f"{number_of_photons} photons"
            )

    elapsed = time.perf_counter() - start

    times = np.array(times)
    steps = np.array(steps)

    valid = np.isfinite(times)

    print("\n--- Solar Simulation Results ---")
    print(f"Photons simulated: {number_of_photons}")
    print(f"Successful escapes: {np.sum(valid)}")
    print(f"Mean escape time: "
          f"{np.mean(times[valid]) / (365.25*86400):.3e} years")
    print(f"Median escape time: "
          f"{np.median(times[valid]) / (365.25*86400):.3e} years")
    print(f"Mean number of steps: {np.mean(steps):.1f}")
    print(f"Simulation time: {elapsed:.2f} seconds")

    return times[valid]


# Plotting

def plot_results(calibration_times, solar_times):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(
        calibration_times,
        bins=40,
        density=True,
        alpha=0.75,
        color="steelblue"
    )

    axes[0].set_xlabel(
        r"Dimensionless travel time $ct/\lambda$"
    )
    axes[0].set_ylabel("Probability density")
    axes[0].set_title("Slab Calibration (10 MFP)")

    solar_years = solar_times / (365.25 * 86400)

    axes[1].hist(
        solar_years,
        bins=40,
        density=True,
        alpha=0.75,
        color="darkorange"
    )

    axes[1].set_xlabel("Solar escape time (years)")
    axes[1].set_ylabel("Probability density")
    axes[1].set_title("Photon Escape Times from Sun")

    plt.tight_layout()
    plt.savefig("solar_photon_results.png", dpi=150)
    plt.show()