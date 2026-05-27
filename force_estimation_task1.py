#!/usr/bin/env python3
"""Task 1 simulation: estimate a planar 3R arm end-effector force from joint torques."""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Arm3R:
    lengths: np.ndarray

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        theta = np.cumsum(q)
        x = np.sum(self.lengths * np.cos(theta))
        y = np.sum(self.lengths * np.sin(theta))
        return np.array([x, y])

    def joint_positions(self, q: np.ndarray) -> np.ndarray:
        theta = np.cumsum(q)
        pts = [np.array([0.0, 0.0])]
        p = np.array([0.0, 0.0])
        for length, angle in zip(self.lengths, theta):
            p = p + length * np.array([np.cos(angle), np.sin(angle)])
            pts.append(p.copy())
        return np.vstack(pts)

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Return the 2 x 3 geometric Jacobian for end-effector translation."""
        theta = np.cumsum(q)
        jac = np.zeros((2, 3))
        for i in range(3):
            s = np.sin(theta[i:])
            c = np.cos(theta[i:])
            jac[0, i] = -np.sum(self.lengths[i:] * s)
            jac[1, i] = np.sum(self.lengths[i:] * c)
        return jac


def estimate_force(q: np.ndarray, tau_residual: np.ndarray, arm: Arm3R, damping: float = 1e-6) -> np.ndarray:
    """Solve min_F ||J(q).T F - tau_residual||^2 + damping ||F||^2."""
    jac = arm.jacobian(q)
    return np.linalg.solve(jac @ jac.T + damping * np.eye(2), jac @ tau_residual)


def condition_number(jac: np.ndarray) -> float:
    sv = np.linalg.svd(jac, compute_uv=False)
    if sv[-1] < 1e-12:
        return np.inf
    return float(sv[0] / sv[-1])


def sample_configuration(rng: np.random.Generator, arm: Arm3R, max_condition: float = 30.0) -> np.ndarray:
    """Sample a non-singular working posture."""
    for _ in range(10_000):
        q = np.array(
            [
                rng.uniform(-1.0, 1.15),
                rng.uniform(0.25, 1.85),
                rng.uniform(-1.35, 1.20),
            ]
        )
        if condition_number(arm.jacobian(q)) < max_condition:
            return q
    raise RuntimeError("Failed to sample a well-conditioned configuration")


def run_monte_carlo(n_trials: int = 5000, torque_noise_std: float = 0.03) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(7)
    arm = Arm3R(lengths=np.array([0.55, 0.45, 0.25]))

    true_forces = np.zeros((n_trials, 2))
    estimated_forces = np.zeros((n_trials, 2))
    residual_norms = np.zeros(n_trials)
    conditions = np.zeros(n_trials)

    for i in range(n_trials):
        q = sample_configuration(rng, arm)
        magnitude = rng.uniform(5.0, 35.0)
        direction = rng.uniform(-np.pi, np.pi)
        force = magnitude * np.array([np.cos(direction), np.sin(direction)])

        jac = arm.jacobian(q)
        tau_clean = jac.T @ force
        tau_measured = tau_clean + rng.normal(0.0, torque_noise_std, size=3)
        force_hat = estimate_force(q, tau_measured, arm)

        true_forces[i] = force
        estimated_forces[i] = force_hat
        residual_norms[i] = np.linalg.norm(jac.T @ force_hat - tau_measured)
        conditions[i] = condition_number(jac)

    err = estimated_forces - true_forces
    mag_true = np.linalg.norm(true_forces, axis=1)
    mag_est = np.linalg.norm(estimated_forces, axis=1)
    unit_true = true_forces / mag_true[:, None]
    unit_est = estimated_forces / np.maximum(mag_est[:, None], 1e-12)
    cos_angle = np.sum(unit_true * unit_est, axis=1).clip(-1.0, 1.0)
    angle_err_deg = np.degrees(np.arccos(cos_angle))

    return {
        "arm": arm,
        "true_forces": true_forces,
        "estimated_forces": estimated_forces,
        "force_rmse": float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
        "fx_rmse": float(np.sqrt(np.mean(err[:, 0] ** 2))),
        "fy_rmse": float(np.sqrt(np.mean(err[:, 1] ** 2))),
        "magnitude_mae": float(np.mean(np.abs(mag_est - mag_true))),
        "direction_mae_deg": float(np.mean(angle_err_deg)),
        "direction_p95_deg": float(np.percentile(angle_err_deg, 95)),
        "residual_mean": float(np.mean(residual_norms)),
        "condition_mean": float(np.mean(conditions)),
        "condition_p95": float(np.percentile(conditions, 95)),
    }


def save_figures(results: dict[str, np.ndarray | float]) -> None:
    arm = results["arm"]
    assert isinstance(arm, Arm3R)

    rng = np.random.default_rng(17)
    q = np.array([0.30, 1.05, -0.65])
    true_force = np.array([-18.0, 24.0])
    tau = arm.jacobian(q).T @ true_force + rng.normal(0.0, 0.03, size=3)
    estimated_force = estimate_force(q, tau, arm)
    pts = arm.joint_positions(q)
    ee = pts[-1]

    plt.figure(figsize=(7.2, 5.8))
    plt.plot(pts[:, 0], pts[:, 1], "o-", color="#1455d9", linewidth=4, markersize=8)
    scale = 0.012
    plt.arrow(
        ee[0],
        ee[1],
        scale * true_force[0],
        scale * true_force[1],
        color="#d7191c",
        width=0.004,
        length_includes_head=True,
        label="true force",
    )
    plt.arrow(
        ee[0],
        ee[1],
        scale * estimated_force[0],
        scale * estimated_force[1],
        color="#1a9641",
        width=0.0025,
        length_includes_head=True,
        label="estimated force",
        alpha=0.85,
    )
    plt.scatter([0], [0], c="black", s=18)
    plt.axis("equal")
    plt.grid(True, alpha=0.25)
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("3R end-effector force estimation example")
    plt.legend()
    plt.tight_layout()
    plt.savefig("task1_force_estimation_example.png", dpi=180)
    plt.close()

    true_forces = results["true_forces"]
    estimated_forces = results["estimated_forces"]
    assert isinstance(true_forces, np.ndarray)
    assert isinstance(estimated_forces, np.ndarray)

    true_mag = np.linalg.norm(true_forces, axis=1)
    est_mag = np.linalg.norm(estimated_forces, axis=1)
    err = np.linalg.norm(estimated_forces - true_forces, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    axes[0].scatter(true_mag, est_mag, s=8, alpha=0.28, color="#2b83ba")
    lim = [0, 38]
    axes[0].plot(lim, lim, color="#444444", linewidth=1.4)
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("true |F| [N]")
    axes[0].set_ylabel("estimated |F| [N]")
    axes[0].set_title("Force magnitude")
    axes[0].grid(True, alpha=0.25)

    axes[1].hist(err, bins=45, color="#fdae61", edgecolor="white")
    axes[1].set_xlabel("force vector error [N]")
    axes[1].set_ylabel("count")
    axes[1].set_title("Monte Carlo error")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig("task1_force_estimation_errors.png", dpi=180)
    plt.close(fig)


def write_summary(results: dict[str, np.ndarray | float]) -> None:
    lines = [
        "Task 1 Monte Carlo force-estimation summary",
        "Assumptions: planar 3R arm, massless/quasi-static links, tau_residual = J(q)^T Fe + noise.",
        "Trials: 5000",
        "Torque noise std: 0.03 N*m",
        f"Vector force RMSE: {results['force_rmse']:.4f} N",
        f"Fx RMSE: {results['fx_rmse']:.4f} N",
        f"Fy RMSE: {results['fy_rmse']:.4f} N",
        f"Magnitude MAE: {results['magnitude_mae']:.4f} N",
        f"Direction MAE: {results['direction_mae_deg']:.4f} deg",
        f"Direction 95th percentile error: {results['direction_p95_deg']:.4f} deg",
        f"Mean torque residual after fitting: {results['residual_mean']:.6f} N*m",
        f"Mean Jacobian condition number: {results['condition_mean']:.4f}",
        f"95th percentile Jacobian condition number: {results['condition_p95']:.4f}",
    ]
    with open("task1_simulation_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    results = run_monte_carlo()
    save_figures(results)
    write_summary(results)


if __name__ == "__main__":
    main()
