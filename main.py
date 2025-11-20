import time
from typing import Callable, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator


Array = np.ndarray
DynamicsFn = Callable[[Array, Array], Array]
CostFn = Callable[[Array, Array], Array]
TerminalCostFn = Callable[[Array], Array]


class DiscreteGridVI:
    """
    Grid-based value iteration for systems with continuous state and discrete control.
    """

    def __init__(
        self,
        dynamics: DynamicsFn,
        cost_func: CostFn,
        grid_bounds: Sequence[Tuple[float, float]],
        grid_res: Sequence[int],
        control_space: Iterable[float],
        gamma: float,
    ) -> None:
        """
        Args:
            dynamics: f(x, u) -> x_{k+1} (vectorized over x, u)
            cost_func: g(x, u) -> stage cost (vectorized)
            grid_bounds: [(min, max), ...] for each state dim
            grid_res: [num_points_per_dim, ...]
            control_space: iterable of discrete control values
            gamma: discount factor (0 < gamma < 1)
        """
        self.f = dynamics
        self.g = cost_func
        self.gamma = gamma
        self.controls = np.asarray(list(control_space), dtype=float)

        # Build state grid and flattened view for vectorized computation.
        self.grids = [np.linspace(b[0], b[1], r) for b, r in zip(grid_bounds, grid_res)]
        self.mesh = np.meshgrid(*self.grids, indexing="ij")
        self.X_flat = np.stack([m.flatten() for m in self.mesh], axis=-1)
        self.grid_shape = self.mesh[0].shape

        # Value function and stationary policy (for infinite-horizon solve).
        self.V = np.zeros(self.grid_shape)
        self.policy = np.zeros(self.grid_shape)

    # ----------------------------------
    # Core Bellman update helpers
    # ----------------------------------
    def _interpolator(self, value_fn: Array) -> RegularGridInterpolator:
        return RegularGridInterpolator(
            self.grids, value_fn, bounds_error=False, fill_value=1e6
        )

    def _bellman_backup(self, value_next: Array) -> Tuple[Array, Array]:
        """
        Compute one Bellman backup given a next-step value function.
        Returns the updated value function and greedy policy.
        """
        interp = self._interpolator(value_next)
        V_new = np.full(self.grid_shape, np.inf)
        policy_new = np.zeros(self.grid_shape)

        for u in self.controls:
            u_vec = np.full((self.X_flat.shape[0], 1), u)
            X_next = self.f(self.X_flat, u_vec)
            V_future = interp(X_next)

            stage_cost = self.g(self.X_flat, u_vec).flatten()
            Q = stage_cost + self.gamma * V_future
            Q_grid = Q.reshape(self.grid_shape)

            improved = Q_grid < V_new
            V_new[improved] = Q_grid[improved]
            policy_new[improved] = u

        return V_new, policy_new

    # ----------------------------------
    # Infinite-horizon value iteration
    # ----------------------------------
    def step(self) -> float:
        """Perform one Bellman backup using the current value as V_{k+1}."""
        V_new, policy_new = self._bellman_backup(self.V)
        diff = np.max(np.abs(self.V - V_new))
        self.V = V_new
        self.policy = policy_new
        return diff

    def solve(self, tol: float = 1e-4, max_iter: int = 500, log_every: int = 10):
        """Run infinite-horizon value iteration until convergence or max_iter."""
        print(f"Starting infinite-horizon VI on grid {self.grid_shape} ...")
        for i in range(max_iter):
            diff = self.step()
            if i % log_every == 0:
                print(f"Iter {i:04d}: max diff = {diff:.6f}")
            if diff < tol:
                print(f"Converged at iteration {i}")
                break
        return self.V, self.policy

    # ----------------------------------
    # Finite-horizon backward DP
    # ----------------------------------
    def solve_finite(
        self, horizon: int, terminal_cost: TerminalCostFn
    ) -> Tuple[Array, List[Array]]:
        """
        Backward dynamic programming for finite horizon.

        Args:
            horizon: number of stages (t = 0, ..., T-1)
            terminal_cost: D(x) to set V_T(x). Receives flattened states.

        Returns:
            V0: value function at t=0 over the grid
            policies: list of greedy policies [pi_0, pi_1, ..., pi_{T-1}]
        """
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        V_next = terminal_cost(self.X_flat).reshape(self.grid_shape)
        policies: List[Array] = []

        print(f"Starting finite-horizon DP with T={horizon} ...")
        for t in range(horizon - 1, -1, -1):
            V_t, pi_t = self._bellman_backup(V_next)
            policies.append(pi_t)
            V_next = V_t
            print(f"Backward step t={t:03d}: max V = {V_t.max():.3f}")

        policies.reverse()  # Order from t=0 to t=T-1
        return V_next, policies


def discrete_dynamics(state, u):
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

    return 1.0 * p**2 + 0.1 * v**2 + accel**2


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
    V_inf, Policy = solver.solve()
    print(f"Solved in {time.time() - start_time:.2f} seconds")

    # Optional finite-horizon example
    def terminal_cost_D(state_batch):
        p = state_batch[:, 0]
        v = state_batch[:, 1]
        return 1.0 * p**2 + 0.1 * v**2

    horizon = 10
    V0_finite, policies_finite = solver.solve_finite(
        horizon=horizon, terminal_cost=terminal_cost_D
    )
    print(f"Computed finite-horizon solution with T={horizon}")

    # Visualization
    P_grid, V_grid = solver.grids
    PP, VV = solver.mesh

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))

    # Infinite-horizon value function
    c1 = ax[0].contourf(PP, VV, np.sqrt(V_inf), levels=50, cmap="viridis")
    fig.colorbar(c1, ax=ax[0])
    ax[0].set_title("Infinite-Horizon V(x)")
    ax[0].set_xlabel("Position")
    ax[0].set_ylabel("Velocity")

    # Infinite-horizon policy
    c2 = ax[1].pcolormesh(PP, VV, Policy, shading="auto", cmap="coolwarm")
    fig.colorbar(c2, ax=ax[1])
    ax[1].set_title("Infinite-Horizon Policy u(x)")
    ax[1].set_xlabel("Position")
    ax[1].set_ylabel("Velocity")

    # Finite-horizon V at t=0 and trajectory using time-varying policy
    c3 = ax[2].contourf(PP, VV, np.sqrt(V0_finite), levels=50, cmap="viridis")
    fig.colorbar(c3, ax=ax[2])
    ax[2].set_title("Finite-Horizon V0(x)")
    ax[2].set_xlabel("Position")
    ax[2].set_ylabel("Velocity")

    state = np.array([-1.5, 0.0])
    traj = [state]
    for t, pi_t in enumerate(policies_finite):
        pi_interp = RegularGridInterpolator(
            solver.grids, pi_t, method="nearest", bounds_error=False, fill_value=0
        )
        u_opt = pi_interp(state)
        state = discrete_dynamics(state.reshape(1, 2), np.array([u_opt])).flatten()
        traj.append(state)
        if np.linalg.norm(state) < 0.1:
            break

    traj = np.array(traj)
    ax[2].plot(
        traj[:, 0], traj[:, 1], "k.-", linewidth=2, label="Finite-Horizon Trajectory"
    )
    ax[2].legend()

    plt.tight_layout()
    plt.show()
