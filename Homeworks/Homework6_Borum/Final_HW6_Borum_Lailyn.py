import numpy as np
import matplotlib.pyplot as plt
import argparse
from scipy.integrate import solve_ivp


def equations(t, z, G, M, L):
    x, y, u, v = z

    r2 = x**2 + y**2

    ax = -G*M*x / (r2 * np.sqrt(r2 + L**2/4))
    ay = -G*M*y / (r2 * np.sqrt(r2 + L**2/4))

    return [u, v, ax, ay]


def main():

    parser = argparse.ArgumentParser(description="Simulate the gravitational "
                                                 "orbit around a uniform rod.")

    parser.add_argument("--G", type=float, default=1.0,
                        help="Gravitational constant (default: 1)")
    parser.add_argument("--M", type=float, default=10.0,
                        help="Mass of the rod (default: 10)")
    parser.add_argument("--L", type=float, default=2.0,
                        help="Length of the rod (default: 2)")
    parser.add_argument("--tmax", type=float, default=10.0,
                        help="Maximum simulation time (default: 10)")
    parser.add_argument("--npoints", type=int, default=2000,
                        help="Number of plot points (default: 2000)")

    args = parser.parse_args()

    # Initial conditions (x, y, dx/dt, dy/dt)
    initial_conditions = [1.0, 0.0, 0.0, 1.0]

    # Time interval
    t_span = (0.0, args.tmax)
    t_eval = np.linspace(0.0, args.tmax, args.npoints)

    # Solving the differential equations
    solution = solve_ivp(
        equations,
        t_span,
        initial_conditions,
        args=(args.G, args.M, args.L),
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    # Extracting coordinates
    x = solution.y[0]
    y = solution.y[1]

    # Plotting the orbit
    plt.figure(figsize=(8, 8))
    plt.plot(x, y, "b-", linewidth=1.5, label="Orbit")
    plt.plot(1, 0, "ro", label="Initial position")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Orbit around a uniform rod")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()