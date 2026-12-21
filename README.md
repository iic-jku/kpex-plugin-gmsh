# kpex-plugin-gmsh

gmsh volume meshes of [KPEX](https://github.com/iic-jku/kpex) PEX25D scenes, for FEM field solvers:
- the exporter `gmsh`
- the mesh builder that [kpex-plugin-elmer](https://github.com/iic-jku/kpex-plugin-elmer) and [kpex-plugin-palace](https://github.com/iic-jku/kpex-plugin-palace) share

## Usage

This version (`0.4.0`) requires `kpex >= 0.15.0`.

```bash
pip install kpex-plugin-gmsh
pex25d export cell.pex25d --to gmsh --out_dir mesh
```

Output:
- `mesh.msh`: gmsh 2.2 ASCII, coordinates in µm, with physical groups
  - one volume per dielectric, the background included
  - one surface per net, floating conductor and ground plane: where it touches a dielectric
  - `outer_boundary`: the faces of the domain box
- `mesh.json`: tag, name and permittivity of every group
- `body_names.json`, when labels need disambiguation: the electrical identity of each solver label

Conductors are not meshed, as electrostatics only needs their surfaces.

## Finite PCB geometry

For a board with `ELECTRICAL_REFERENCE`, specify `EXTERIOR GROUNDED` and
the six enclosure faces. Set the independent physical window with `DOMAIN_BOX`
or `DOMAIN_MARGIN`. The mesh includes air below the board. The slab outlines
and holes set the dielectric volumes, including any solder-mask windows.
Only background fills the gap from the physical window to the walls.

The mesh retains the finite reference net as a terminal. The
`outer_boundary` group covers the enclosure faces. Apply zero potential to
that group in the field solver. The `body_names.json` map records the selected
reference net and identifies floating bodies.

A nonzero `exterior_padding_um` conflicts with explicit walls. The exporter
rejects an `OPEN` exterior because it has no finite boundary to mesh.

## Ground openings and electrical identity

`GROUND_CUTOUT` polygons remove parts of the reference plane. Overlapping openings
are unioned, and polygon holes retain ground islands. Films wrapping the ground
use its retained footprint. Removing the whole reference body is rejected.

The ground profile name identifies its geometry and coatings. Its explicit `NET`
identifies the electrical reference. Contacts on that net share its terminal group.
A floating conductor remains a separate body even when its name matches a net.
When this requires a different solver label, `body_names.json` records the mapping.
A filename prefix applies to that file too.

Scenes requiring capacitance accounting are rejected before output. Ground
openings and electrical ownership alone do not implement exclusion masks, charge
groups or filtered capacitance results.

## Options

Pass them with `pex25d export --option NAME=VALUE` or `options={...}` in Python. `--field_margin` sets `field_margin_um`.

| Option | Default | Meaning |
| --- | --- | --- |
| `field_margin_um` | 8.0 | Physical stack truncation beyond the geometry, sideways and above the stack; ignored when the scene specifies its extent |
| `exterior_padding_um` | 0.0 | Background material added on all six sides of the fixed physical stack window |
| `mesh_size_edge_um` | thinnest conductor layer | Element size at conductor edges, where the field concentrates; elements grow away from them |
| `mesh_size_max_um` | 20 × edge size | Largest element |
| `mesh_size_min_um` | gmsh | Smallest element |
| `verbose` | `False` | Show gmsh's output |

`mesh.json` records the mesh sizes used. `MeshResult.domain` records the physical
stack window and numerical box as a typed `ElectrostaticDomain`, in exact scene
grid coordinates. A positive `exterior_padding_um` rounds upward to that grid.

`DOMAIN_MARGIN` and `DOMAIN_BOX` determine where the finite substrate and process
dielectrics end. Exterior padding leaves those material boundaries unchanged and
fills the additional volume with the scene's background permittivity. It also
adds space below the substrate. Zero padding retains the original mesh domain.

```bash
pex25d export scene.pex25d --to gmsh --out_dir mesh-output \
  --option exterior_padding_um=16
```

Moving the numerical boundary does not extend the physical substrate or dielectric
slabs. These are separate convergence studies and must not be interchanged.

How the default edge size does on the ihp-sg13g2 test design `overlap_plates_100um_x_100um_m1_m2` (LOWER–UPPER, Elmer):

| Edge size | Tetrahedra | C |
| --- | --- | --- |
| 0.84 µm | 54k | 182.5 fF |
| 0.42 µm (default: Metal1) | 94k | 181.3 fF |
| 0.21 µm | ~180k | 180.7 fF |

## How the mesh is built

- **Occupancy:** KPEX `occupied_scene_solids` slices the domain at every z where a solid starts or ends. Per slab, conductors and the ground plane claim their regions first, then the dielectrics by wrap depth, then the background. The resulting prisms fill the domain exactly once. Where an interface crosses between grid points, OpenCASCADE forms it by exact booleans instead of rounding it to the grid.
- **Conformal films:** top and side thicknesses add along the WRAPS chain. `THICKNESS_ON_FIELD` is the cumulative height from the root conductor's bottom, including earlier films. An outer film adds material on the field only above the earlier films' occupied height. This field coverage also exists when the root layer has no conductor shapes.
- **Conformal mesh:** the prisms are extruded with OpenCASCADE and fragmented, so touching solids share faces.

## Migration

Moving from `klayout-pex-plugin-gmsh`? Install the renamed plugins in a fresh
environment with `kpex>=0.12.0` to avoid registering the same exporters twice.

## Internal integration surfaces

Python callers can request closed, axis-aligned box surfaces without introducing
conductors or changing the dielectric materials:

```python
from klayout_pex_plugins.gmsh import BoxPartition, GmshMeshOptions, write_mesh

mesh = write_mesh(
    scene, GmshMeshOptions(), "mesh-output",
    box_partitions=[BoxPartition("charge_A", (-0.5, -0.5, 0.9), (6.5, 8.5, 1.8))],
)
```

- Bounds are in micrometers and must be finite and strictly ordered
- Boxes must lie strictly inside the domain and must not overlap or touch each other
- Every box face must lie entirely in dielectric, with dielectric mesh cells on both sides
- A box may enclose a conductor, but may not intersect its surface
- Terminal and exterior boundary tags stay unchanged
- `MeshResult.internal_surfaces` returns the physical groups in request order

The caller records these groups' purpose and geometry in its own typed contract.
The existing `mesh.json` material and terminal mapping is unchanged. Palace uses
this API to integrate electric displacement on closed surfaces around conductors.

## Requirements

- `kpex>=0.15.0,<1` (plugin API `v1` is provisional)
- gmsh ≥ 4.12. IIC-OSIC-TOOLS provides 4.12.1 from APT, and PyPI has no Linux aarch64 wheel, so the code sticks to the 4.12 API.

For PCB meshes, `kpex` must provide `FINITE_REFERENCE`, `DIELECTRIC_SLABS`
and `DIELECTRIC_SLAB_FOOTPRINTS`. CI tests the exact core revision in
`.github/workflows/ci.yml`. Before tagging this plugin, publish the matching
core and replace the sibling source override with a dependency on that release.

## Development

```bash
poetry install
poetry run pytest
```

When `palace` is on `PATH`, the suite also solves two small layered
parallel-plate capacitors and checks their capacitance against
`C = epsilon_0 A / sum(d_i / epsilon_r_i)`. These tests check dielectric
geometry independently of another exporter. They skip when Palace is absent.
Run external simulations sequentially in a memory-limited container with
disabled swap and one thread.

## Acknowledgements

This project is funded by the JKU/SAL [IWS Lab](https://research.jku.at/de/projects/jku-lit-sal-intelligent-wireless-systems-lab-iws-lab/), a collaboration of [Johannes Kepler University](https://jku.at) and [Silicon Austria Labs](https://silicon-austria-labs.com).

This project is further funded by the European project [ODE4EC-AMS](https://ode4ec.eu/projects/ams/), which has received funding from the Chips Joint Undertaking (Chips JU) under Grant Agreement No 101252962.

Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the Chips Joint Undertaking. Neither the European Union nor the granting authority can be held responsible for them.

<p align="center">
  <a href="https://iic.jku.at" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/iic-jku.svg" alt="Johannes Kepler University: Institute for Integrated Circuits and Quantum Computing" width="300"/>
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://silicon-austria-labs.com" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/silicon-austria-labs-logo.svg" alt="Silicon Austria Labs" width="300"/>
  </a>
</p>

<p align="center">
  <a href="https://ode4ec.eu/projects/ams/" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/eu-cofunded.svg" alt="Co-funded by the European Union" width="300"/>
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.chips-ju.europa.eu" target="_blank">
    <img src="https://github.com/iic-jku/kpex-website/raw/main/figures/funding/chips-ju.png" alt="Chips Joint Undertaking" width="300"/>
  </a>
</p>
