"""
3D Radiative Transfer Monte Carlo Simulation.

Simulates diffuse radiative emission, volumetric Beer–Lambert gas absorption,
and multi-bounce surface reflections on arbitrary 3D triangle meshes.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

from geometry import GEOMETRIES

STEFAN_BOLTZMANN: float = 5.670374419e-8
RAY_OFFSET_EPS: float = 1e-5


@dataclass(frozen=True)
class SimulationConfig:
    """Physical and numerical parameters for the 3D radiative transfer solver."""

    T_source: float = 1000.0
    kappa: float = 0.25
    emissivity: float = 0.85
    n_rays: int = 40_000
    max_bounces: int = 12
    seed: int = 42


def sample_cosine_hemisphere(
    n_rays: int,
    normals: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample unit directions following Lambert's cosine law around surface normals."""
    u1 = rng.random(n_rays)
    u2 = rng.random(n_rays)

    r = np.sqrt(u1)
    phi = 2.0 * np.pi * u2
    x_loc = r * np.cos(phi)
    y_loc = r * np.sin(phi)
    z_loc = np.sqrt(np.maximum(0.0, 1.0 - u1))

    # Build orthonormal local basis (tangent, bitangent, normal)
    reference_axis = np.where(
        np.abs(normals[:, 2:3]) < 0.9,
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 0.0]]),
    )
    tangent = np.cross(reference_axis, normals)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12
    bitangent = np.cross(normals, tangent)

    dirs = (
        x_loc[:, None] * tangent
        + y_loc[:, None] * bitangent
        + z_loc[:, None] * normals
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    return dirs


def initialize_rays(
    mesh: trimesh.Trimesh,
    source_face_mask: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Sample initial ray positions, directions, and power per bundle from emitter faces."""
    source_indices = np.flatnonzero(source_face_mask)
    if len(source_indices) == 0:
        raise ValueError("source_face_mask contains no active emitter faces.")

    source_areas = mesh.area_faces[source_indices]
    total_source_area = float(np.sum(source_areas))
    source_probs = source_areas / total_source_area

    total_power_W = (
        config.emissivity
        * STEFAN_BOLTZMANN
        * total_source_area
        * (config.T_source ** 4)
    )
    ray_power_W = total_power_W / config.n_rays

    chosen_faces = rng.choice(source_indices, size=config.n_rays, p=source_probs)
    v0 = mesh.vertices[mesh.faces[chosen_faces, 0]]
    v1 = mesh.vertices[mesh.faces[chosen_faces, 1]]
    v2 = mesh.vertices[mesh.faces[chosen_faces, 2]]

    # Uniform barycentric sampling across selected triangles
    r1 = rng.random(config.n_rays)
    r2 = rng.random(config.n_rays)
    sqrt_r1 = np.sqrt(r1)
    origins = (
        (1.0 - sqrt_r1)[:, None] * v0
        + (sqrt_r1 * (1.0 - r2))[:, None] * v1
        + (sqrt_r1 * r2)[:, None] * v2
    )

    emit_normals = mesh.face_normals[chosen_faces].copy()
    directions = sample_cosine_hemisphere(config.n_rays, emit_normals, rng)
    origins = origins + RAY_OFFSET_EPS * directions

    return origins, directions, total_power_W, ray_power_W


def run_radiative_monte_carlo_3d(
    mesh: trimesh.Trimesh,
    source_face_mask: np.ndarray,
    config: SimulationConfig | None = None,
) -> dict[str, Any]:
    """Execute 3D Monte Carlo ray tracing in a participating medium."""
    cfg = config or SimulationConfig()
    rng = np.random.default_rng(cfg.seed)

    origins, directions, total_power_W, ray_power_W = initialize_rays(
        mesh, source_face_mask, cfg, rng
    )

    face_areas = mesh.area_faces
    active = np.ones(cfg.n_rays, dtype=bool)
    face_absorbed_W = np.zeros(len(mesh.faces), dtype=np.float64)
    gas_absorbed_W = 0.0
    escaped_W = 0.0

    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)

    for _ in range(cfg.max_bounces):
        if not np.any(active):
            break

        active_idx = np.flatnonzero(active)
        act_origins = origins[active_idx]
        act_dirs = directions[active_idx]

        # 1. Nearest surface intersection query
        locations, ray_indices, tri_indices = intersector.intersects_location(
            ray_origins=act_origins,
            ray_directions=act_dirs,
            multiple_hits=False,
        )

        n_active = len(active_idx)
        has_hit = np.zeros(n_active, dtype=bool)
        hit_dist = np.full(n_active, np.inf, dtype=np.float64)
        hit_pos = np.zeros((n_active, 3), dtype=np.float64)
        hit_tri = np.full(n_active, -1, dtype=np.int64)

        if len(ray_indices) > 0:
            dists = np.linalg.norm(locations - act_origins[ray_indices], axis=1)
            has_hit[ray_indices] = True
            hit_dist[ray_indices] = dists
            hit_pos[ray_indices] = locations
            hit_tri[ray_indices] = tri_indices

        # 2. Sample Beer–Lambert volumetric free-path length
        if cfg.kappa > 0.0:
            u_abs = np.clip(rng.random(n_active), 1e-12, 1.0)
            s_abs = -np.log(u_abs) / cfg.kappa
        else:
            s_abs = np.full(n_active, np.inf, dtype=np.float64)

        absorbed_in_gas = s_abs < hit_dist
        hit_surface = (~absorbed_in_gas) & has_hit
        escaped = (~absorbed_in_gas) & (~has_hit)

        # 3. Account for gas absorption and domain escapes
        n_gas = int(np.sum(absorbed_in_gas))
        if n_gas > 0:
            gas_absorbed_W += n_gas * ray_power_W
            active[active_idx[absorbed_in_gas]] = False

        n_esc = int(np.sum(escaped))
        if n_esc > 0:
            escaped_W += n_esc * ray_power_W
            active[active_idx[escaped]] = False

        # 4. Resolve surface absorption vs. diffuse reflection
        if np.any(hit_surface):
            sf_local = np.flatnonzero(hit_surface)
            sf_global = active_idx[sf_local]
            tri_hit = hit_tri[sf_local]

            surf_normals = mesh.face_normals[tri_hit].copy()
            incoming_dirs = act_dirs[sf_local]
            flip_mask = np.sum(surf_normals * incoming_dirs, axis=1) > 0.0
            surf_normals[flip_mask] *= -1.0

            reflected = rng.random(len(sf_local)) > cfg.emissivity
            absorbed_on_wall = ~reflected

            if np.any(absorbed_on_wall):
                np.add.at(face_absorbed_W, tri_hit[absorbed_on_wall], ray_power_W)
                active[sf_global[absorbed_on_wall]] = False

            if np.any(reflected):
                refl_local = sf_local[reflected]
                refl_global = active_idx[refl_local]
                new_dirs = sample_cosine_hemisphere(
                    len(refl_local), surf_normals[reflected], rng
                )
                origins[refl_global] = hit_pos[refl_local] + RAY_OFFSET_EPS * new_dirs
                directions[refl_global] = new_dirs

    remaining_W = float(np.sum(active)) * ray_power_W
    face_flux_W_m2 = face_absorbed_W / np.maximum(face_areas, 1e-12)

    return {
        "total_source_power_W": total_power_W,
        "gas_absorbed_W": gas_absorbed_W,
        "wall_absorbed_total_W": float(np.sum(face_absorbed_W)),
        "escaped_W": escaped_W,
        "remaining_unterminated_W": remaining_W,
        "face_absorbed_W": face_absorbed_W,
        "face_flux_W_m2": face_flux_W_m2,
    }


def save_flux_plot(
    face_centers: np.ndarray,
    flux: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    """Save a 3D scatter visualization of absorbed surface radiative heat flux."""
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        face_centers[:, 0],
        face_centers[:, 1],
        face_centers[:, 2],
        c=flux,
        cmap="inferno",
        s=6,
    )
    plt.colorbar(sc, ax=ax, label="Flux [W/m²]")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run 3D Monte Carlo radiative transfer across predefined geometries."
    )
    parser.add_argument(
        "--geometry",
        default="box_baffle",
        choices=list(GEOMETRIES.keys()),
        help="Name of the geometry to simulate.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run simulations across all available geometries.",
    )
    parser.add_argument(
        "--n-rays",
        type=int,
        default=40_000,
        help="Number of Monte Carlo photon bundles to emit.",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=0.25,
        help="Volumetric absorption coefficient [1/m].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory where output flux figures will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = SimulationConfig(n_rays=args.n_rays, kappa=args.kappa)
    selected_geometries = list(GEOMETRIES.keys()) if args.all else [args.geometry]

    for geom_name in selected_geometries:
        t_start = time.perf_counter()
        mesh = GEOMETRIES[geom_name]()
        face_centers = mesh.triangles_center

        # Select faces in the lowest 5th percentile along X as the hot emitter
        source_mask = face_centers[:, 0] <= np.percentile(face_centers[:, 0], 5)
        results = run_radiative_monte_carlo_3d(mesh, source_mask, config=config)
        elapsed = time.perf_counter() - t_start

        print(
            f"{geom_name} ({elapsed:.2f}s): "
            f"emitted={results['total_source_power_W']:.1f} W | "
            f"gas={results['gas_absorbed_W']:.1f} W | "
            f"wall={results['wall_absorbed_total_W']:.1f} W | "
            f"max_flux={results['face_flux_W_m2'].max():.1f} W/m²"
        )

        save_flux_plot(
            face_centers=face_centers,
            flux=results["face_flux_W_m2"],
            title=geom_name,
            output_path=args.output_dir / f"{geom_name}.png",
        )


if __name__ == "__main__":
    main()
