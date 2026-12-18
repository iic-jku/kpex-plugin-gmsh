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
Resolved PEX25D scene → disjoint 2.5D prisms, one body per net and per dielectric.

Every PEX25D solid is a 2D region extruded over a z range, so the whole scene is a
set of prisms. Where several solids claim a point, the occupancy rule decides:
conductors and the ground plane first, then the dielectrics by ascending wrap
depth (the order a resolved scene lists them in), the background last. Slicing
the domain at every z where a solid starts or ends makes that rule a sequence of
2D booleans per slab. Slab footprints can cross an edge between grid points.
Keep their subtractions as operands until extrusion so that every volume
shares the same interface.

Conformal films grow incrementally above and beside their chain's root
conductor. Their field heights are instead cumulative from its bottom face.
Earlier films retain occupancy, so an outer film only adds field material
where its own field height exceeds theirs; the field slab is never grown by
THICKNESS_OVER_WRAPPED.

Coordinates stay in integer grid units; :attr:`SceneSolids.grid_um` converts.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field, replace
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import klayout.db as kdb

from kpex import pex25d
from kpex.plugin_api.v1.electrostatic_domain import domain_geometry, grid_um, padding_grid_units
from kpex.plugin_api.v1 import (
    ExportError, GroundGeometryError, check_native_ground_coordinate, retained_ground_region,
    conductor_body, ground_body, solver_body_names, region_of,
    scene_solids as physical_solids, SolidKind,
)

if TYPE_CHECKING:
    from kpex_protobuf.kpex.pex25d.pex25d_geometry_pb2 import Box3D
    from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene, ResolvedDielectric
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
    """A footprint extruded over [zlow, zhigh], minus higher-priority prisms."""

    body: Body
    footprint: kdb.Region
    zlow: int
    zhigh: int
    subtract: Tuple[Prism, ...] = ()

    @property
    def region(self) -> kdb.Region:
        """Occupied region for grid-based inspection. Meshing uses the operands."""
        if not self.subtract:
            return self.footprint
        claimed = kdb.Region()
        for prism in self.subtract:
            claimed += prism.footprint
        return self.footprint - claimed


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

    conductor_thickness: Optional[int] = None
    """The thinnest layer that carries conductor geometry, the ground plane aside."""

    def um(self, grid_units: int) -> float:
        return grid_units * self.grid_um


Claim = Tuple[kdb.Region, int, int]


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
        solids = _SolidsBuilder(scene, field_margin_um, finite_reference=finite_reference, slabs=slabs).build()
        return _with_exterior(solids, exterior_padding_um, enclosure)
    except GroundGeometryError as exc:
        raise ExportError(f"Gmsh ground geometry cannot be represented: {exc}") from exc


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
    extra = [Prism(background, region, low, high) for region, low, high in (
        (kdb.Region(outer) - kdb.Region(solids.field), solids.zlow, solids.zhigh),
        (kdb.Region(outer), box.lower_left.z, solids.zlow),
        (kdb.Region(outer), solids.zhigh, box.upper_right.z))
        if low < high and not region.is_empty()]
    return replace(solids, field=outer, zlow=box.lower_left.z, zhigh=box.upper_right.z,
                   domain=domain, prisms=[*solids.prisms, *extra])


class _SolidsBuilder:
    def __init__(self, scene: PEX25DScene, field_margin_um: float, *, finite_reference: bool, slabs: bool):
        self.scene = scene
        self.grid_um = float(grid_um(scene.units))
        self.field_margin = int(round(field_margin_um / self.grid_um))

        self.layers = {layer.name: layer for layer in scene.layers}
        self.dielectrics = {d.name: d for d in scene.dielectrics}
        self.body_names = solver_body_names(scene)
        self._solids: Dict[str, List[Claim]] = {}
        self._bodies: Optional[Dict[str, List[Claim]]] = None
        # A finite slab can have several islands and drilled openings. Use
        # KPEX's material footprints and enclosure checks before subtracting
        # copper, so that panel and volume exports see the same material.
        self.finite_reference = finite_reference
        if finite_reference or slabs:
            physical = physical_solids(scene, field_margin_um=field_margin_um)
            self._bodies = {}
            self.field = physical.field
            for solid in physical.solids:
                claims = [(p.region, p.zlow, p.zhigh) for p in solid.prisms]
                if solid.kind == SolidKind.DIELECTRIC:
                    self._solids[solid.name] = claims
                elif solid.kind in (SolidKind.CONDUCTOR, SolidKind.GROUND_PLANE):
                    self._bodies.setdefault(self.body_names[solid.body], []).extend(claims)
                else:
                    raise NotImplementedError(f'Gmsh solid conversion for {solid.kind!r}')
        else:
            self.field = self._field_box()
            self.ground_region = (retained_ground_region(scene.ground_plane, self.field_region)
                                  if scene.HasField('ground_plane') else None)
            if self.ground_region is not None and self.ground_region.is_empty():
                raise ExportError("Ground cutouts remove the complete reference body inside the export field")

    # ---------------------------------------------------------------- field

    def _field_box(self) -> kdb.Box:
        """
        The lateral domain: the scene's domain box, or the finite geometry grown by
        the field margin, as the FasterCap exporter does.
        """
        domain = self.scene.domain
        explicit = self.scene.HasField('domain') and domain.origin != domain.ORIGIN_UNSPECIFIED
        bounds = domain.box if explicit else domain.geometry_bounds
        left, bottom = bounds.lower_left.x, bounds.lower_left.y
        right, top = bounds.upper_right.x, bounds.upper_right.y
        if not explicit:
            if right <= left or top <= bottom:
                raise ExportError("The scene has neither a domain nor finite geometry, so "
                                  "there is nothing to bound the unbounded materials with")
            left, bottom = left-self.field_margin, bottom-self.field_margin
            right, top = right+self.field_margin, top+self.field_margin
        # Check before constructing a native box: oversized protobuf coordinates
        # can otherwise wrap, and the upper sentinel hangs native subtraction.
        for coordinate in (left, bottom, right, top):
            check_native_ground_coordinate(coordinate)
        return kdb.Box(left, bottom, right, top)

    @property
    def field_region(self) -> kdb.Region:
        return kdb.Region(self.field)

    # --------------------------------------------------------------- claims

    def build(self) -> SceneSolids:
        claims: List[Tuple[Body, List[Claim]]] = []
        claims.extend(self._conductor_claims())
        for dielectric in self.scene.dielectrics:
            body = Body(dielectric.name, BodyKind.DIELECTRIC, dielectric.permittivity)
            claims.append((body, [(region & self.field_region, zlow, zhigh)
                                  for region, zlow, zhigh in self._solid(dielectric.name)]))

        zlow, zhigh = self._z_extent(claims)
        if not self.scene.HasField('background'):
            raise ExportError("The scene declares no background dielectric")
        background = self.scene.background
        claims.append((Body(background.name, BodyKind.DIELECTRIC, background.permittivity),
                       [(self.field_region, zlow, zhigh)]))

        solids = SceneSolids(grid_um=self.grid_um, field=self.field, zlow=zlow, zhigh=zhigh,
                             bodies=[body for body, _ in claims],
                             domain=domain_geometry(self.scene.units,
                                 (self.field.left, self.field.bottom, zlow),
                                 (self.field.right, self.field.top, zhigh), 0.0, background.permittivity))
        thicknesses = [self.layers[conductor_region.layer].zhigh
                       - self.layers[conductor_region.layer].zlow
                       for conductor in self.scene.conductors
                       for conductor_region in conductor.regions]
        solids.conductor_thickness = min(thicknesses, default=None)
        solids.prisms = self._disjoint_prisms(claims, zlow, zhigh)
        return solids

    def _conductor_claims(self) -> List[Tuple[Body, List[Claim]]]:
        if self._bodies is not None:
            return [(Body(name, BodyKind.CONDUCTOR), claims) for name, claims in self._bodies.items()]
        by_name: Dict[str, List[Claim]] = {}
        if self.scene.HasField('ground_plane'):
            plane = self.scene.ground_plane
            by_name[self.body_names[ground_body(self.scene)]] = [
                (self.ground_region, plane.zlow, plane.zhigh)]
        for conductor in self.scene.conductors:
            # A FLOATING conductor belongs to no net and is its own body.
            name = self.body_names[conductor_body(conductor)]
            for conductor_region in conductor.regions:
                layer = self.layers.get(conductor_region.layer)
                if layer is None:
                    raise ExportError(f"Conductor '{conductor.name}' has geometry on "
                                      f"'{conductor_region.layer}', which the scene "
                                      f"does not declare")
                by_name.setdefault(name, []).append(
                    (region_of(conductor_region), layer.zlow, layer.zhigh))
        return [(Body(name, BodyKind.CONDUCTOR), claims) for name, claims in by_name.items()]

    def _z_extent(self, claims: List[Tuple[Body, List[Claim]]]) -> Tuple[int, int]:
        """
        The whole stack, extended upward to the domain's top, or by the field margin
        when the scene has no domain, so that the background lies above the stack.
        """
        zs = [z for _, body_claims in claims for _, zlow, zhigh in body_claims
              for z in (zlow, zhigh)]
        if not zs:
            raise ExportError("The scene has no solids")
        zlow, zhigh = min(zs), max(zs)
        domain = self.scene.domain
        if self.scene.HasField('domain') and domain.origin != domain.ORIGIN_UNSPECIFIED:
            if self.finite_reference:
                if domain.box.lower_left.z > zlow or domain.box.upper_right.z < zhigh:
                    raise ExportError('Physical domain clips the finite stack')
                return domain.box.lower_left.z, domain.box.upper_right.z
            return zlow, max(zhigh, domain.box.upper_right.z)
        return zlow, zhigh + self.field_margin

    # ------------------------------------------------------------ profiles

    def _solid(self, name: str) -> List[Claim]:
        """The solid of a profile as overlapping prisms, before occupancy."""
        if name not in self._solids:
            self._solids[name] = self._compute_solid(name)
        return self._solids[name]

    def _compute_solid(self, name: str) -> List[Claim]:
        if name in self.layers:
            layer = self.layers[name]
            shapes = self._shapes_of_layer(name)
            return [] if shapes.is_empty() else [(shapes, layer.zlow, layer.zhigh)]

        plane = self.scene.ground_plane
        if self.scene.HasField('ground_plane') and name == plane.name:
            return [(self.ground_region, plane.zlow, plane.zhigh)]

        dielectric = self.dielectrics.get(name)
        if dielectric is None:
            raise ExportError(f"'{name}' is not a profile of the scene")

        kinds = pex25d.proto.dielectric
        if dielectric.kind == kinds.DIELECTRIC_KIND_SIMPLE:
            # A band spans the whole plane; the films it encloses win by depth.
            if dielectric.zhigh <= dielectric.zlow:
                return []
            return [(self.field_region, dielectric.zlow, dielectric.zhigh)]
        if dielectric.kind != kinds.DIELECTRIC_KIND_CONFORMAL:
            raise ExportError(f"Dielectric '{name}' has no kind")

        return self._conformal_solid(dielectric)

    def _conformal_solid(self, dielectric: ResolvedDielectric) -> List[Claim]:
        """Coat the root conductor independently of the film's cumulative field slab."""
        lateral = over = 0
        film = dielectric
        seen = set()
        while True:
            if film.name in seen:
                raise ExportError(f"WRAPS chain through '{film.name}' is cyclic")
            seen.add(film.name)
            lateral += film.thickness_beside_wrapped
            over += film.thickness_over_wrapped
            root = film.wraps
            if root not in self.dielectrics:
                break
            film = self.dielectrics[root]
            if film.kind != pex25d.proto.dielectric.DIELECTRIC_KIND_CONFORMAL:
                raise ExportError(f"Conformal dielectric '{dielectric.name}' wraps non-conformal '{root}'")

        if root in self.layers:
            profile = self.layers[root]
            footprint = self._shapes_of_layer(root)
        elif self.scene.HasField('ground_plane') and root == self.scene.ground_plane.name:
            profile = self.scene.ground_plane
            footprint = self.ground_region
        else:
            raise ExportError(f"Conformal dielectric '{dielectric.name}' has no conductor root '{root}'")

        grown = footprint.sized(lateral) if lateral else footprint
        top = profile.zhigh + over
        solid = [(grown, profile.zlow, top)]
        if dielectric.thickness_on_field > 0:
            field_top = profile.zlow + dielectric.thickness_on_field
            solid.append((self.field_region - grown, profile.zlow, field_top))
            if field_top > top:
                # The field also reaches this height beside the root, but it
                # must not increase the specified coating over the metal.
                solid.append((grown - footprint, top, field_top))
        return [(region, zlow, zhigh) for region, zlow, zhigh in solid
                if zhigh > zlow and not region.is_empty()]

    def _shapes_of_layer(self, layer_name: str) -> kdb.Region:
        """Every conductor's geometry on one layer, unioned across nets."""
        region = kdb.Region()
        for conductor in self.scene.conductors:
            for conductor_region in conductor.regions:
                if conductor_region.layer == layer_name:
                    region += region_of(conductor_region)
        return region.merged()

    # ----------------------------------------------------------- occupancy

    def _disjoint_prisms(self, claims: List[Tuple[Body, List[Claim]]],
                         zlow: int, zhigh: int) -> List[Prism]:
        """
        Apply the occupancy rule slab by slab, then merge each body's slabs back
        into taller prisms wherever its region does not change.
        """
        zs = sorted({zlow, zhigh} | {z for _, body_claims in claims
                                     for _, z0, z1 in body_claims if z0 < z1
                                     for z in (z0, z1) if zlow < z < zhigh})
        open_runs: Dict[Body, Prism] = {}
        prisms: List[Prism] = []
        for z0, z1 in zip(zs, zs[1:]):
            claimed = kdb.Region()
            conductors = kdb.Region()
            occupied: List[Prism] = []
            for body, body_claims in claims:
                region = kdb.Region()
                for claim_region, claim_zlow, claim_zhigh in body_claims:
                    if claim_zlow <= z0 and claim_zhigh >= z1:
                        region += claim_region
                region.merge()
                if body.kind == BodyKind.CONDUCTOR:
                    short = region & conductors
                    if not short.is_empty():
                        raise ExportError(
                            f"Conductor '{body.name}' overlaps another net "
                            f"at z {z0}…{z1} (grid units)")
                    conductors += region
                if self._bodies is not None:
                    # Intersecting a diagonal with a slab boundary can create
                    # fractional vertices. Rounding just one side of that
                    # interface would create a gap or an overlap.
                    if not region.is_empty():
                        cuts = tuple(occupied) if body.kind == BodyKind.DIELECTRIC else ()
                        prism = Prism(body, region, z0, z1, cuts)
                        prisms.append(prism)
                        occupied.append(prism)
                    continue
                region -= claimed
                claimed += region

                run = open_runs.get(body)
                if run is not None and run.zhigh == z0 and (run.region ^ region).is_empty():
                    run.zhigh = z1
                    continue
                if run is not None:
                    prisms.append(open_runs.pop(body))
                if not region.is_empty():
                    open_runs[body] = Prism(body, region, z0, z1)
        prisms.extend(open_runs.values())
        return prisms
