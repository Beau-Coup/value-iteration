import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator


class DiscreteGridVI:
    def __init__(
        self, dynamics, cost_func, grid_bounds, grid_res, control_space, gamma
    ):
        """
        dynamics: function f(state, u) -> returns next_state (x_k+1)
        cost_func: function g(state, u) -> returns stage cost
        grid_bounds: list of tuples [(min, max), (min, max), ...]
        grid_res: list of integers [n_points_dim1, n_points_dim2, ...]
        control_space: array of possible control actions
        gamma: discount factor (0 < gamma < 1)
        """
        self.f = dynamics
        self.g = cost_func
        self.gamma = gamma
        self.controls = control_space

        # Setup State Grid
        self.grids = [np.linspace(b[0], b[1], r) for b, r in zip(grid_bounds, grid_res)]
        self.mesh = np.meshgrid(*self.grids, indexing="ij")

        # Flatten mesh for vectorized calculations
        self.X_flat = np.stack([m.flatten() for m in self.mesh], axis=-1)
        self.grid_shape = self.mesh[0].shape

        # Initialize Value Function (V)
        self.V = np.zeros(self.grid_shape)
        self.policy = np.zeros(self.grid_shape)

    def step(self):
        """
        Performs one iteration of the Bellman Update (Value Iteration).
        """
        # Create interpolator for V_k (current estimate)
        # assign a high penalty if the system goes out of bounds
        interp = RegularGridInterpolator(
            self.grids, self.V, bounds_error=False, fill_value=1e6
        )

        V_new = np.full(self.grid_shape, np.inf)
        policy_new = np.zeros(self.grid_shape)

        # Wweep over all actions
        for u in self.controls:
            u_vec = np.full((self.X_flat.shape[0], 1), u)

            X_next = self.f(self.X_flat, u_vec)
            V_next = interp(X_next)

            # Bellman Update: Cost + gamma * V_next
            stage_cost = self.g(self.X_flat, u_vec).flatten()
            Q_value = stage_cost + self.gamma * V_next
            Q_value = Q_value.reshape(self.grid_shape)

            # V = min_u Q
            improved_mask = Q_value < V_new
            V_new[improved_mask] = Q_value[improved_mask]
            policy_new[improved_mask] = u

        diff = np.max(np.abs(self.V - V_new))
        self.V = V_new
        self.policy = policy_new
        return diff

    def solve(self, tol=1e-4, max_iter=500):
        print(f"Starting Discrete VI on {self.grid_shape} grid...")
        for i in range(max_iter):
            diff = self.step()
            if i % 10 == 0:
                print(f"Iter {i}: max diff = {diff:.5f}")
            if diff < tol:
                print(f"Converged at iteration {i}")
                break
        return self.V, self.policy


def discrete_dynamics(state, u):
    # x_k+1 = A x_k + B u_k
    # p_next = p + v * dt
    # v_next = v + u * dt

    p = state[:, 0]
    v = state[:, 1]
    accel = u[:, 0]

    p_next = p + v
    v_next = v + accel

    return np.stack([p_next, v_next], axis=-1)


def discrete_cost(state, u):
    p = state[:, 0]
    v = state[:, 1]
    accel = u[:, 0]

    return 1.0 * p**2 + 1.0 * v**2 + 0.5 * accel**2


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    p_min, p_max = -5.0, 5.0
    v_min, v_max = -5.0, 5.0

    solver = DiscreteGridVI(
        dynamics=discrete_dynamics,
        cost_func=discrete_cost,
        grid_bounds=[(p_min, p_max), (v_min, v_max)],
        grid_res=[150, 150],
        control_space=np.linspace(-1, 1, 21),
        gamma=0.95,  # Discrete discount factor
    )

    start_time = time.time()
    V, Policy = solver.solve()
    print(f"Solved in {time.time() - start_time:.2f} seconds")

    # Visualization
    P_grid, V_grid = solver.grids
    PP, VV = solver.mesh

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # Value Function
    c1 = ax[0].contourf(PP, VV, np.sqrt(V), levels=50, cmap="viridis")
    fig.colorbar(c1, ax=ax[0])
    ax[0].set_title("Value Function V(x)")
    ax[0].set_xlabel("Position")
    ax[0].set_ylabel("Velocity")

    # Policy
    c2 = ax[1].pcolormesh(PP, VV, Policy, shading="auto", cmap="coolwarm")
    fig.colorbar(c2, ax=ax[1])
    ax[1].set_title("Optimal Policy u(x)")
    ax[1].set_xlabel("Position")
    ax[1].set_ylabel("Velocity")

    # Simulation
    state = np.array([-1.5, 0.0])
    traj = [state]
    policy_interp = RegularGridInterpolator(
        solver.grids, Policy, method="nearest", bounds_error=False, fill_value=0
    )

    for _ in range(50):
        u_opt = policy_interp(state)
        # Use the ACTUAL discrete dynamics map for simulation
        state = discrete_dynamics(state.reshape(1, 2), np.array([u_opt])).flatten()
        traj.append(state)
        if np.linalg.norm(state) < 0.1:
            break

    traj = np.array(traj)
    ax[1].plot(traj[:, 0], traj[:, 1], "k.-", linewidth=2, label="Discrete Trajectory")
    ax[1].legend()

    plt.tight_layout()
    plt.show()
