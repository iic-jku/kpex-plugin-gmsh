#
# --------------------------------------------------------------------------------
# SPDX-FileCopyrightText: 2026 Martin Jan Köhler and Harald Pretl
# Johannes Kepler University, Institute for Integrated Circuits.
#
# This file is part of kpex-plugin-gmsh
# (see https://github.com/iic-jku/kpex-plugin-gmsh).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later
# --------------------------------------------------------------------------------
#

"""
Resolved PEX25D scene → disjoint prisms, one body per electrical body and per dielectric.

KPEX's :func:`~kpex.plugin_api.v1.occupied_scene_solids` applies the occupancy rule:
conductors and the ground plane first, then the dielectrics by ascending wrap depth,
the background last. Its disjoint prisms fill the fixed physical stack. Here they are
grouped into the bodies of the mesh: one per electrical body, one per dielectric and
the background. Numerical exterior padding then adds background around that stack.

Where an interface crosses between grid points, a prism keeps its footprint and the
earlier prisms to subtract, so that every volume shares the same interface.

Coordinates stay in integer grid units; :attr:`SceneSolids.grid_um` converts.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field, replace
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

import klayout.db as kdb

from kpex import pex25d
from kpex.plugin_api.v1.electrostatic_domain import domain_geometry, padding_grid_units
from kpex.plugin_api.v1 import (
    ExportError, GroundGeometryError, OccupiedSceneSolids, SolidKind, check_native_ground_coordinate,
    occupied_scene_solids, solver_body_names,
)

if TYPE_CHECKING:
    from kpex_protobuf.kpex.pex25d.pex25d_geometry_pb2 import Box3D
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
    from kpex_protobuf.kpex.result.electrostatic_domain_pb2 import ElectrostaticDomain


class BodyKind(Enum):
    CONDUCTOR = 'conductor'
    DIELECTRIC = 'dielectric'


@dataclass(frozen=True)
class Body:
    """One net (or floating conductor, or the ground plane), or one dielectric."""

    name: str
    kind: BodyKind
    permittivity: Optional[float] = None
    """Relative permittivity; dielectrics only."""


@dataclass(eq=False)
class Prism:
    """
    The region a body occupies from zlow to zhigh, rounded to the grid, which can lose a sliver.
    Meshing extrudes the footprint and subtracts the volumes of the earlier prisms.
    """

    body: Body
    region: kdb.Region
    zlow: int
    zhigh: int
    footprint: kdb.Region
    subtract: Tuple[Prism, ...] = ()


@dataclass
class SceneSolids:
    """The domain split into disjoint prisms; their union is ``field`` × [zlow, zhigh]."""

    grid_um: float
    field: kdb.Box
    zlow: int
    zhigh: int
    bodies: List[Body]
    """Conductors first, then dielectrics in occupancy order, the background last."""

    domain: ElectrostaticDomain
    """Fixed stack window and actual numerical exterior, on the exact scene grid."""

    prisms: List[Prism] = dataclass_field(default_factory=list)
    """Bottom up, each after the prisms it subtracts."""

    conductor_thickness: Optional[int] = None
    """The thinnest layer that carries conductor geometry, the ground plane aside."""

    def um(self, grid_units: int) -> float:
        return grid_units * self.grid_um


def scene_solids(scene: PEX25DScene, field_margin_um: float, *,
                 exterior_padding_um: float = 0.0) -> SceneSolids:
    """Split the fixed physical stack, then surround it with background only."""
    padding_grid_units(exterior_padding_um, scene.units)
    try:
        enclosure = None
        finite_reference = hasattr(scene, 'electrical_reference') and scene.HasField('electrical_reference')
        slabs = any(hasattr(d, 'footprint') and (
            d.kind == pex25d.proto.dielectric.DIELECTRIC_KIND_SLAB or d.HasField('footprint'))
            for d in scene.dielectrics)
        if finite_reference or slabs:
            # Callers of the public mesh helper can bypass exporter dispatch.
            report = pex25d.validate(scene)
            if report.num_errors:
                raise ExportError('Invalid PEX25D scene: ' +
                                  ', '.join(f'{d.code} {d.message}' for d in report.diagnostics))
        if finite_reference:
            ref = scene.electrical_reference
            if ref.exterior != ref.GROUNDED or not ref.HasField('box'):
                raise ExportError('A finite mesh needs a GROUNDED enclosure. OPEN has no finite boundary')
            if not scene.domain.HasField('box'):
                raise ExportError('Supply DOMAIN_BOX or DOMAIN_MARGIN for a finite reference mesh')
            if exterior_padding_um:
                raise ExportError('An explicit enclosure cannot be combined with exterior padding')
            enclosure = ref.box
        occupied = occupied_scene_solids(scene, field_margin_um=field_margin_um)
        if finite_reference and (occupied.zlow, occupied.zhigh) != (scene.domain.box.lower_left.z,
                                                                    scene.domain.box.upper_right.z):
            raise ExportError('Physical domain clips the finite stack')
        return _with_exterior(_grouped(scene, occupied), exterior_padding_um, enclosure)
    except GroundGeometryError as exc:
        raise ExportError(f"Gmsh ground geometry cannot be represented: {exc}") from exc


def _grouped(scene: PEX25DScene, occupied: OccupiedSceneSolids) -> SceneSolids:
    """One body per electrical body and per dielectric, in the order of the occupied solids."""
    names = solver_body_names(scene)
    bodies: Dict[Tuple[BodyKind, str], Body] = {}
    prisms: List[Prism] = []
    prism_of: Dict[int, Prism] = {}
    for item in occupied.solids:
        solid = item.solid
        if solid.kind in (SolidKind.GROUND_PLANE, SolidKind.CONDUCTOR):
            body = Body(names[solid.body], BodyKind.CONDUCTOR)
        elif solid.kind == SolidKind.DIELECTRIC:
            body = Body(solid.name, BodyKind.DIELECTRIC, solid.dielectric.permittivity)
        elif solid.kind == SolidKind.BACKGROUND:
            body = Body(solid.name, BodyKind.DIELECTRIC, solid.background.permittivity)
        else:
            raise NotImplementedError(f'Gmsh body of {solid.kind!r} solids')
        body = bodies.setdefault((body.kind, body.name), body)
        for occupied_prism in item.prisms:
            prism = Prism(body, occupied_prism.region, occupied_prism.zlow, occupied_prism.zhigh,
                          occupied_prism.footprint,
                          tuple(prism_of[id(earlier)] for earlier in occupied_prism.preceding))
            prism_of[id(occupied_prism)] = prism
            prisms.append(prism)

    field, zlow, zhigh = occupied.field, occupied.zlow, occupied.zhigh
    layers = {layer.name: layer for layer in scene.layers}
    thicknesses = [layers[region.layer].zhigh - layers[region.layer].zlow
                   for conductor in scene.conductors for region in conductor.regions]
    return SceneSolids(grid_um=float(occupied.grid_um), field=field, zlow=zlow, zhigh=zhigh,
                       bodies=list(bodies.values()),
                       domain=domain_geometry(scene.units, (field.left, field.bottom, zlow),
                                              (field.right, field.top, zhigh), 0.0,
                                              scene.background.permittivity),
                       prisms=_bottom_up(prisms), conductor_thickness=min(thicknesses, default=None))


def _bottom_up(prisms: List[Prism]) -> List[Prism]:
    """
    The prisms by height, in occupancy order at equal height, each after those it subtracts.

    OpenCASCADE fragments the volumes in this order. Gmsh's boundary recovery can
    depend on it, so it stays the order in which the slabs are stacked.
    """
    ordered: List[Prism] = []
    emitted: Set[int] = set()

    def emit(prism: Prism):
        if id(prism) in emitted:
            return
        for earlier in prism.subtract:
            emit(earlier)
        emitted.add(id(prism))
        ordered.append(prism)

    for prism in sorted(prisms, key=lambda p: p.zlow):
        emit(prism)
    return ordered


def _with_exterior(solids: SceneSolids, padding_um: float, enclosure: Optional[Box3D]) -> SceneSolids:
    if padding_um == 0 and enclosure is None:
        return solids
    physical = solids.domain.physical_stack_extent
    domain = domain_geometry(solids.domain.units,
        (physical.lower_left.x, physical.lower_left.y, physical.lower_left.z),
        (physical.upper_right.x, physical.upper_right.y, physical.upper_right.z),
        padding_um, solids.domain.background_relative_permittivity,
        **({'enclosure': enclosure} if enclosure is not None else {}))
    if domain.numerical_extent == physical:
        return solids
    box = domain.numerical_extent
    for coordinate in (box.lower_left.x, box.lower_left.y, box.lower_left.z,
                       box.upper_right.x, box.upper_right.y, box.upper_right.z):
        check_native_ground_coordinate(coordinate)
    outer = kdb.Box(box.lower_left.x, box.lower_left.y, box.upper_right.x, box.upper_right.y)
    background = solids.bodies[-1]
    # Keep every original prism unchanged. The annulus and two end slabs are
    # disjoint from the fixed window and from one another.
    extra = [Prism(background, region, low, high, region) for region, low, high in (
        (kdb.Region(outer) - kdb.Region(solids.field), solids.zlow, solids.zhigh),
        (kdb.Region(outer), box.lower_left.z, solids.zlow),
        (kdb.Region(outer), solids.zhigh, box.upper_right.z))
        if low < high and not region.is_empty()]
    return replace(solids, field=outer, zlow=box.lower_left.z, zhigh=box.upper_right.z,
                   domain=domain, prisms=[*solids.prisms, *extra])
