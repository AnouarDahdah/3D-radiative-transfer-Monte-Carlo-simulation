# Transfer Radiatif

## Introduction

Radiative heat transfer in a 3D enclosure is solved by Monte Carlo ray tracing. A hot surface emits photon bundles; each bundle travels, may be absorbed by participating gas (Beer-Lambert), or hits a surface where it is absorbed with probability emissivity or diffusely reflected. Accumulated absorptions give surface heat flux.

Math:
- Stefan-Boltzmann: `P = eps * sigma * A * T^4`
- Beer-Lambert path: `s_abs = -ln(u)/kappa`
- Projection: `p_proj = p - phi(p)*n_hat` (not used here; direct tracing)
- Energy balance: `P_emitted = P_gas + P_wall + P_escaped`

3D radiative transfer Monte Carlo simulation (from notebook).

## Method (from code)

1. Build mesh: `trimesh.creation.box/sphere/cylinder/torus`, invert normals for cavity.
2. Source: leftmost 5% of faces (`face_centers[:,0] <= percentile(5)`).
3. Emitted power: `P = eps * sigma * A_source * T^4`, `sigma=5.670374419e-8`, power per ray `P/n_rays`.
4. Emit rays: sample triangles by area, uniform point on triangle, cosine-weighted hemisphere directions.
5. Trace: `RayMeshIntersector.intersects_location`, nearest hit.
6. Gas absorption (Beer-Lambert): `s_abs = -ln(u)/kappa`; if `s_abs < hit_dist` absorbed by gas.
7. Surface: with prob `emissivity` absorb on hit triangle, else diffuse reflect (cosine hemisphere), up to `max_bounces`.
8. Flux: `face_flux = face_absorbed_W / face_area`.
9. Energy balance: `emitted = gas_absorbed + wall_absorbed + escaped + remaining`.
10. Visualize: 3D scatter of face centers colored by flux, saved PNG.

## Run
```
python main.py --geometry box_baffle
python main.py --all
```
Requires: numpy, trimesh, matplotlib.
