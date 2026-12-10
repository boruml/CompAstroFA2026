import numpy as np
import argparse
import part2_functions as p2f

# Physical constants

c = 2.99792458e8             # speed of light (m/s)
sigma_T = 6.652e-25          # thompson cross-section (cm^2)

R_sun = 696340e3             # solar radius (m)
R_edge = 0.9 * R_sun

N_center = 2.5e26            # electron density (cm^-3)
scale_height = 0.096 * R_sun


# Main program and argparse

def main():

    parser = argparse.ArgumentParser(
        description="Monte Carlo photon diffusion through the Sun"
    )

    parser.add_argument(
        "--calibration-photons",
        type=int,
        default=1000,
        help="Number of successful slab crossings"
    )

    parser.add_argument(
        "--solar-photons",
        type=int,
        default=1000,
        help="Number of solar photons"
    )

    parser.add_argument(
        "--eta",
        type=float,
        default=0.05,
        help="Adaptive diffusion step as fraction of scale height"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random number generator seed"
    )

    args = parser.parse_args()

    if args.calibration_photons <= 0:
        parser.error("Calibration photons must be positive")

    if args.solar_photons <= 0:
        parser.error("Solar photons must be positive")

    if not 0 < args.eta <= 0.1:
        parser.error("eta must be greater than 0 and at most 0.1")

    rng = np.random.default_rng(args.seed)

    print("Solar parameters")
    print("----------------")
    print(f"Solar radius: {R_sun:.3e} m")
    print(f"Simulation boundary: {R_edge:.3e} m")
    print(f"Central electron density: {N_center:.3e} cm^-3")
    print(f"Central mean free path: "
          f"{p2f.mean_free_path(0):.3e} m")
    print(f"Mean free path at boundary: "
          f"{p2f.mean_free_path(R_edge):.3e} m")

    # Calibrate using homogeneous slab
    calibration_times = p2f.calibrate_transport(
        rng,
        args.calibration_photons
    )

    # Full solar simulation
    solar_times = p2f.simulate_solar(
        rng,
        args.solar_photons,
        args.eta
    )

    # Plot distributions
    if len(solar_times) > 0:
        p2f.plot_results(calibration_times, solar_times)


if __name__ == "__main__":
    main()