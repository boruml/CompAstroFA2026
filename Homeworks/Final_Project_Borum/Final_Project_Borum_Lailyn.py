import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ==========================================
# 1. PHYSICAL CONSTANTS
# ==========================================

G = 6.67430e-11
SUN_MASS = 1.989e30
MU = G * SUN_MASS

AU = 1.496e11
G0 = 9.80665

INITIAL_MASS = 1000.0       # kg
ISP = 300.0                 # seconds

DT = 3600.0                 # 1-hour timestep

# Planet orbital radii (AU)

PLANETS = {
    "jupiter": 5.204,
    "saturn": 9.583,
    "uranus": 19.19,
    "neptune": 30.07
}


# ==========================================
# 2. ORBITAL MECHANICS
# ==========================================

def orbital_velocity(radius):
    return np.sqrt(MU / radius)


def angular_velocity(radius):
    return np.sqrt(MU / radius**3)


def calculate_transfer(radius1, radius2):

    # Semimajor axis of Hohmann transfer ellipse
    a = (radius1 + radius2) / 2

    # Required spacecraft velocity at Earth's orbit
    transfer_velocity = np.sqrt(MU * (2 / radius1 - 1 / a))

    earth_velocity = orbital_velocity(radius1)

    # Initial velocity boost
    delta_v = transfer_velocity - earth_velocity

    # Time to travel halfway around transfer ellipse
    transfer_time = np.pi * np.sqrt(a**3 / MU)

    return transfer_velocity, delta_v, transfer_time


# ==========================================
# 3. INITIALIZE KIRBY'S MISSION
# ==========================================

def initialize_mission(destination):

    earth_radius = AU
    target_radius = PLANETS[destination] * AU

    transfer_velocity, delta_v, transfer_time = (
        calculate_transfer(earth_radius, target_radius)
    )

    # Kirby starts at Earth's position
    # Initial velocity is tangent to Earth's orbit

    initial_state = np.array([
        earth_radius,
        0.0,
        0.0,
        transfer_velocity
    ])

    # Calculate fuel using the rocket equation

    final_mass = INITIAL_MASS * np.exp(
        -delta_v / (ISP * G0)
    )

    fuel_used = INITIAL_MASS - final_mass

    # Position the destination planet so that it
    # reaches the opposite side of its orbit
    # when Kirby completes the transfer.

    target_angle = (
        np.pi -
        angular_velocity(target_radius) * transfer_time
    )

    return (
        initial_state,
        target_radius,
        target_angle,
        transfer_time,
        delta_v,
        fuel_used
    )


# ==========================================
# 4. EQUATIONS OF MOTION
# ==========================================

def derivatives(state):

    x, y, vx, vy = state

    r = np.sqrt(x**2 + y**2)

    # Sun's gravitational acceleration

    ax = -MU * x / r**3
    ay = -MU * y / r**3

    return np.array([
        vx,
        vy,
        ax,
        ay
    ])


# ==========================================
# 5. EULER'S METHOD
# ==========================================

def euler_step(state, dt):

    return state + dt * derivatives(state)


# ==========================================
# 6. FOURTH-ORDER RUNGE-KUTTA
# ==========================================

def rk4_step(state, dt):

    k1 = derivatives(state)

    k2 = derivatives(state + 0.5 * dt * k1)

    k3 = derivatives(state + 0.5 * dt * k2)

    k4 = derivatives(state + dt * k3)

    return state + (dt / 6) * (
        k1 + 2*k2 + 2*k3 + k4
    )


# ==========================================
# 7. RUN SIMULATION
# ==========================================

def simulate(method, initial_state, duration):

    steps = int(np.ceil(duration / DT))

    times = np.linspace(0, duration, steps + 1)

    states = np.zeros((steps + 1, 4))

    states[0] = initial_state

    for i in range(steps):

        dt = times[i+1] - times[i]

        if method == "euler":
            states[i+1] = euler_step(states[i], dt)

        elif method == "rk4":
            states[i+1] = rk4_step(states[i], dt)

    return times, states


# ==========================================
# 8. CALCULATE DISTANCE TRAVELED
# ==========================================

def calculate_distance(states):

    positions = states[:, :2]

    differences = np.diff(positions, axis=0)

    distances = np.linalg.norm(differences, axis=1)

    return np.sum(distances)


# ==========================================
# 9. CALCULATE CLOSEST APPROACH
# ==========================================

def calculate_closest_approach(
    states, times, target_radius, target_angle
):

    omega = angular_velocity(target_radius)

    angles = target_angle + omega * times

    planet_x = target_radius * np.cos(angles)
    planet_y = target_radius * np.sin(angles)

    separation = np.sqrt(
        (states[:, 0] - planet_x)**2 +
        (states[:, 1] - planet_y)**2
    )

    index = np.argmin(separation)

    return times[index], separation[index]


# ==========================================
# 10. ANIMATE TRAJECTORIES
# ==========================================

def animate_mission(
    destination,
    euler_data,
    rk4_data,
    target_radius,
    target_angle,
    fuel_used
):

    times, euler_states = euler_data
    _, rk4_states = rk4_data

    # Convert positions into AU

    ex = euler_states[:, 0] / AU
    ey = euler_states[:, 1] / AU

    rx = rk4_states[:, 0] / AU
    ry = rk4_states[:, 1] / AU

    # Destination planet position

    omega = angular_velocity(target_radius)

    angles = target_angle + omega * times

    px = (target_radius / AU) * np.cos(angles)
    py = (target_radius / AU) * np.sin(angles)

    # Create animation window

    fig, ax = plt.subplots(figsize=(10, 10))

    limit = target_radius / AU * 1.15

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)

    ax.set_aspect("equal")

    ax.set_title(
        f"Kirby's Mission to {destination.title()}",
        fontsize=16
    )

    ax.set_xlabel("Distance (AU)")
    ax.set_ylabel("Distance (AU)")
    ax.grid(alpha=0.3)

    # Sun

    ax.scatter(
        0, 0,
        color="orange",
        s=250,
        label="Sun",
        zorder=5
    )

    # Earth's orbit

    earth_orbit = plt.Circle(
        (0, 0), 1,
        color="blue",
        fill=False,
        linestyle="--",
        alpha=0.5
    )

    ax.add_patch(earth_orbit)

    ax.scatter(
        1, 0,
        color="blue",
        s=60,
        label="Earth"
    )

    # Destination orbit

    target_orbit = plt.Circle(
        (0, 0),
        target_radius / AU,
        color="gray",
        fill=False,
        linestyle="--",
        alpha=0.4
    )

    ax.add_patch(target_orbit)

    # Trajectory lines

    euler_line, = ax.plot(
        [], [],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Euler"
    )

    rk4_line, = ax.plot(
        [], [],
        color="deeppink",
        linestyle="-",
        linewidth=2,
        label="RK4"
    )

    # Kirby's spacecraft markers

    euler_point, = ax.plot(
        [], [],
        marker="o",
        color="black",
        markersize=8
    )

    rk4_point, = ax.plot(
        [], [],
        marker="o",
        color="deeppink",
        markersize=8
    )

    # Destination planet marker

    planet_point, = ax.plot(
        [], [],
        marker="o",
        color="deepskyblue",
        markersize=9,
        label=destination.title()
    )

    # Live mission information

    info = ax.text(
        0.02, 0.97,
        "",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(
            facecolor="white",
            alpha=0.8
        )
    )

    ax.legend(loc="upper right")

    # Selecting a manageable number of animation frames

    frame_indices = np.linspace(
        0,
        len(times) - 1,
        min(1000, len(times)),
        dtype=int
    )

    def update(frame):

        index = frame_indices[frame]

        # Euler trajectory

        euler_line.set_data(
            ex[:index+1],
            ey[:index+1]
        )

        euler_point.set_data(
            [ex[index]],
            [ey[index]]
        )

        # RK4 trajectory

        rk4_line.set_data(
            rx[:index+1],
            ry[:index+1]
        )

        rk4_point.set_data(
            [rx[index]],
            [ry[index]]
        )

        # Destination planet

        planet_point.set_data(
            [px[index]],
            [py[index]]
        )

        # Time and fuel information

        days = times[index] / 86400

        info.set_text(
            f"Mission time: {days:.1f} days\n"
            f"Fuel used: {fuel_used:.2f} kg\n"
            f"Integrator: Euler vs RK4"
        )

        return (
            euler_line,
            rk4_line,
            euler_point,
            rk4_point,
            planet_point,
            info
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=30,
        blit=False,
        repeat=False
    )

    plt.tight_layout()
    plt.show()


# ==========================================
# 11. MAIN PROGRAM / ARGPARSE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Kirby's Solar System Adventure"
    )

    parser.add_argument(
        "--planet",
        type=str.lower,
        choices=["jupiter", "saturn", "uranus", "neptune"],
        required=True,
        help="Choose Kirby's destination planet"
    )

    args = parser.parse_args()

    destination = args.planet

    print("\nKirby is preparing for launch!")
    print(f"Destination: {destination.title()}")

    # Initialize mission

    (
        initial_state,
        target_radius,
        target_angle,
        transfer_time,
        delta_v,
        fuel_used
    ) = initialize_mission(destination)

    # Simulate both numerical methods

    print("\nRunning Euler's Method...")

    euler_data = simulate(
        "euler",
        initial_state,
        transfer_time
    )

    print("Running RK4...")

    rk4_data = simulate(
        "rk4",
        initial_state,
        transfer_time
    )

    # Calculate distances

    euler_distance = calculate_distance(
        euler_data[1]
    )

    rk4_distance = calculate_distance(
        rk4_data[1]
    )

    # Calculate closest approach

    euler_arrival, euler_separation = calculate_closest_approach(
        euler_data[1],
        euler_data[0],
        target_radius,
        target_angle
    )

    rk4_arrival, rk4_separation = calculate_closest_approach(
        rk4_data[1],
        rk4_data[0],
        target_radius,
        target_angle
    )

    # ======================================
    # PRINT RESULTS
    # ======================================

    print("\n========== MISSION RESULTS ==========")

    print(f"\nDestination: {destination.title()}")

    print("\n--- Transfer Information ---")

    print(
        f"Required velocity boost: {delta_v:.2f} m/s"
    )

    print(
        f"Theoretical travel time: "
        f"{transfer_time / 86400:.2f} days"
    )

    print("\n--- Euler's Method ---")

    print(
        f"Distance traveled: "
        f"{euler_distance / 1e9:.3f} billion km"
    )

    print(
        f"Closest approach time: "
        f"{euler_arrival / 86400:.2f} days"
    )

    print(
        f"Closest approach distance: "
        f"{euler_separation / 1e9:.3f} billion km"
    )

    print("\n--- Runge-Kutta 4th Order ---")

    print(
        f"Distance traveled: "
        f"{rk4_distance / 1e9:.3f} billion km"
    )

    print(
        f"Closest approach time: "
        f"{rk4_arrival / 86400:.2f} days"
    )

    print(
        f"Closest approach distance: "
        f"{rk4_separation / 1e9:.3f} billion km"
    )

    print("\n--- Fuel Consumption ---")

    print(f"Initial mass: {INITIAL_MASS:.2f} kg")

    print(f"Fuel consumed: {fuel_used:.2f} kg")

    print(
        f"Remaining mass: "
        f"{INITIAL_MASS - fuel_used:.2f} kg"
    )

    print("\n=====================================")

    # Animate both trajectories

    animate_mission(
        destination,
        euler_data,
        rk4_data,
        target_radius,
        target_angle,
        fuel_used
    )


if __name__ == "__main__":
    main()