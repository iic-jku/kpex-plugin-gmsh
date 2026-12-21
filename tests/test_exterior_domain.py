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

"""Numerical padding preserves physical materials, grid units and source geometry."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import gmsh
from typing import Any, Optional

import klayout.db as kdb
import pytest

from kpex import pex25d
from kpex.plugin_api.v1 import ExportError
from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
from kpex.plugin_api.v1.electrostatic_domain import validate_domain_geometry
from klayout_pex_plugins.gmsh.options import GmshMeshOptions
from klayout_pex_plugins.gmsh.solids import scene_solids
from .test_solids import body_at
from .test_exporter import meshed_volumes, physical_groups
from klayout_pex_plugins.gmsh import write_mesh


@pytest.mark.parametrize('padding, grid', [(0, 0), (.0005, 1), (.001, 1), (.001000001, 2), (.5, 500)])
def test_exterior_padding_preserves_every_physical_prism(two_nets: PEX25DScene, padding: float, grid: int):
    # Just below/at/above one grid unit checks upward quantization. In particular,
    # extending the numerical box must not grow the finite substrate or dielectric.
    before = two_nets.SerializeToString(deterministic=True)
    base = scene_solids(two_nets, field_margin_um=8)
    padded = scene_solids(two_nets, field_margin_um=8, exterior_padding_um=padding)
    assert padded.domain.physical_stack_extent == base.domain.physical_stack_extent
    assert padded.domain.exterior_padding_grid == grid
    assert (padded.field.left, padded.field.bottom, padded.zlow) == (-2000-grid, -2000-grid, -400-grid)
    assert (padded.field.right, padded.field.top, padded.zhigh) == (5000+grid, 4000+grid, 3400+grid)
    assert len(padded.prisms) == len(base.prisms) + (3 if grid else 0)
    for old, new in zip(base.prisms, padded.prisms):
        assert old.body == new.body and (old.zlow, old.zhigh) == (new.zlow, new.zhigh)
        assert (old.region ^ new.region).is_empty()
    for prism in padded.prisms[len(base.prisms):]:
        assert prism.body.name == two_nets.background.name
    volume = sum(int(p.region.area()) * (p.zhigh-p.zlow) for p in padded.prisms)
    assert volume == int(padded.field.area()) * (padded.zhigh-padded.zlow)
    for a, b in combinations(padded.prisms, 2):
        if a.zlow < b.zhigh and b.zlow < a.zhigh:
            assert (a.region & b.region).is_empty()
    assert two_nets.SerializeToString(deterministic=True) == before
    validate_domain_geometry(padded.domain, padding)


def test_exterior_around_substrate_is_background_not_more_substrate(two_nets: PEX25DScene):
    padded = scene_solids(two_nets, 8, exterior_padding_um=.5)
    assert body_at(padded, -1.5, -1.5, -.2) == 'subs'
    for point in ((-2.25, 0, -.2), (5.25, 0, -.2), (0, -2.25, -.2),
                  (0, 4.25, -.2), (0, 0, -.65), (0, 0, 3.65)):
        assert body_at(padded, *point) == two_nets.background.name


@pytest.mark.parametrize('bad', [-1, float('nan'), float('inf'), -float('inf'), True, '1', 10**400])
def test_invalid_padding_fails_before_building_geometry(two_nets: PEX25DScene, bad: Any):
    with pytest.raises(ExportError, match='padding'):
        scene_solids(two_nets, 8, exterior_padding_um=bad)


@pytest.mark.parametrize('bad', [-1, float('nan'), float('inf'), True, '1'])
def test_invalid_exporter_padding_is_rejected(bad: Any):
    with pytest.raises((ValueError, TypeError), match='exterior_padding_um'):
        GmshMeshOptions(exterior_padding_um=bad)


def test_padding_rejects_native_coordinate_overflow_before_box_creation(two_nets: PEX25DScene):
    from unittest.mock import patch
    base = scene_solids(two_nets, 8)
    # The protobuf can hold this extent, but KLayout's native coordinate cannot.
    # Stop before a wrapped box could become apparently valid small geometry.
    with patch('klayout_pex_plugins.gmsh.solids.occupied_scene_solids'), \
            patch('klayout_pex_plugins.gmsh.solids._grouped', return_value=base), \
            patch('klayout_pex_plugins.gmsh.solids.kdb.Box', wraps=kdb.Box) as box:
        with pytest.raises(ExportError, match='cannot be represented'):
            scene_solids(two_nets, 8, exterior_padding_um=2147483.647)
        # The padded box is never constructed.
        box.assert_not_called()


def test_positive_padding_mesh_preserves_materials_and_closes_substrate_terminal(two_nets: PEX25DScene,
                                                                               tmp_path: Path):
    # One small mesh pair exercises the real boundary classifier used in CI.
    # Prism-only checks cannot detect a lost substrate side or bottom terminal.
    plain = write_mesh(two_nets, GmshMeshOptions(mesh_size_edge_um=.5, mesh_size_max_um=2),
                       str(tmp_path / 'plain'))
    padded = write_mesh(two_nets, GmshMeshOptions(mesh_size_edge_um=.5, mesh_size_max_um=2,
                                               exterior_padding_um=.5), str(tmp_path / 'padded'))
    assert set(physical_groups(plain.msh_path)) == set(physical_groups(padded.msh_path))
    before, after = meshed_volumes(plain.msh_path), meshed_volumes(padded.msh_path)
    for name in before:
        if name != two_nets.background.name:
            assert after[name] == pytest.approx(before[name], rel=1e-9, abs=0)
    # Physical bounds: [-2,-2,-.4]..[5,4,3.4] µm. Padding grows every face by .5 µm.
    extra_background = 8 * 7 * 4.8 - 7 * 6 * 3.8
    assert after[two_nets.background.name] - before[two_nets.background.name] == pytest.approx(
        extra_background, rel=1e-9, abs=0)
    substrate = next(group for group in padded.terminals if group.name == 'subs')
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.open(padded.msh_path)
        assert gmsh.model.getBoundingBox(-1, -1) == pytest.approx((-2.5, -2.5, -.9, 5.5, 4.5, 3.9),
                                                               rel=0, abs=1e-6)
        faces = gmsh.model.getEntitiesForPhysicalGroup(2, substrate.tag)
        assert len(faces) == 6
        # All six substrate faces must belong to this terminal, including the
        # side and bottom faces exposed by background padding.
        boxes = [gmsh.model.getBoundingBox(2, int(face)) for face in faces]
        for axis, lower, upper in ((0, -2, 5), (1, -2, 4), (2, -.4, 0)):
            for value in (lower, upper):
                assert any(abs(box[axis] - value) < 1e-6 and abs(box[axis+3] - value) < 1e-6 for box in boxes)
    finally:
        gmsh.finalize()


def pcb_scene(*, left_y: Optional[float] = None, pad: str = '', mask: Optional[str] = None) -> PEX25DScene:
    if left_y is None:
        mask = mask or '2 2.5 OUTER 0 0 2 0 2 6 0 6 HOLE 0.5 2 0.5 4 1.5 4 1.5 2'
        trace = 'BOX CONDUCTOR A LAYER top LL 0 0 UR 2 6'
    else:
        mask = mask or '1 2.5 OUTER 0 0 2 0 2 6 0 6'
        trace = f'POLYGON CONDUCTOR A LAYER top OUTER 0 0 6 0 6 6 0 {left_y}'
    source = f"""PEX25D 1.0 REQUIRES CAPABILITIES FINITE_REFERENCE,DIELECTRIC_SLABS,DIELECTRIC_SLAB_FOOTPRINTS
UNITS LENGTH um GRID 0.1
ELECTRICAL_REFERENCE NET GND EXTERIOR GROUNDED LL -2 -1 -4 UR 9 10 5
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
DIELECTRIC_SLAB core PERMITTIVITY 4.5 Z_OFFSETS -1 1 OUTER 0 0 6 0 6 6 0 6 HOLE 2 2 2 4 4 4 4 2
DIELECTRIC_SLAB mask PERMITTIVITY 3.8 Z_OFFSETS {mask}
METAL top Z_OFFSETS 1 2
METAL bottom Z_OFFSETS -2 -1
CONDUCTOR A SIG
CONDUCTOR B GND
{trace}
{pad}
BOX CONDUCTOR B LAYER bottom LL 0 0 UR 6 2
DOMAIN_BOX LL 0 0 -3 UR 6 6 3
"""
    return pex25d.resolve(pex25d.read_text(source.encode('utf-8')), strict=True)


@pytest.mark.parametrize('left_y, mask_volume', [(3.0, 11), (3.1, 65/6), (3.2, 32/3)])
def test_mesh_preserves_diagonal_mask_crossings(tmp_path: Path, left_y: float, mask_volume: float):
    # At x=2 the foil edge crosses the mask at y=4, 4.066... or 4.133... µm.
    # Snapping upward leaves a gap and snapping downward creates an overlap.
    # Subtract the copper trapezoid under the mask from the uncut 18 µm³.
    scene = pcb_scene(left_y=left_y)
    paths = pex25d.export(scene, 'gmsh', str(tmp_path),
                          options={'mesh_size_edge_um': .5, 'mesh_size_max_um': 2.0})
    groups = physical_groups(paths[0])
    assert groups[2, 'SIG'] > 0 and groups[2, 'GND'] > 0
    copper = 12 + 3 * (left_y + 6)
    assert meshed_volumes(paths[0]) == pytest.approx({
        'mask': mask_volume, 'core': 64, 'air': 11*11*9 - 64 - mask_volume - copper,
    }, rel=1e-9, abs=0)


def test_mesh_takes_overlapping_shapes_of_a_conductor_as_drawn(tmp_path: Path):
    # The pad crosses the foil's edge from (0, 3.1) to (6, 6) at x = 24/29 µm, between grid points,
    # and adds the 0.4 µm high triangle above it: 24/145 µm² of copper under the mask. Rounding the
    # union of pad and foil there would turn the whole edge about the crossing.
    scene = pcb_scene(left_y=3.1, pad='BOX CONDUCTOR A LAYER top LL 0 0 UR 1 3.5')
    paths = pex25d.export(scene, 'gmsh', str(tmp_path),
                          options={'mesh_size_edge_um': .5, 'mesh_size_max_um': 2.0})
    mask = 65/6 - 24/145
    copper = 12 + 3 * (3.1 + 6) + 24/145
    assert meshed_volumes(paths[0]) == pytest.approx({
        'mask': mask, 'core': 64, 'air': 11*11*9 - 64 - mask - copper,
    }, rel=1e-9, abs=0)


def test_mesh_takes_overlapping_shapes_of_a_slab_as_drawn(tmp_path: Path):
    # The mask repeats the foil, whose edge runs from (0, 3.1) to (6, 6) µm, and adds the pad of
    # the test above, which crosses that edge between grid points. Beside the foil, up to z = 2 µm,
    # it leaves only the pad's 24/145 µm² above the edge; above, to z = 2.5 µm, the union of both.
    # Rounding the mask's union would turn its edge about the crossing, above the foil's.
    scene = pcb_scene(left_y=3.1, mask='1 2.5 OUTER 0 0 6 0 6 6 0 3.1 OUTER 0 0 1 0 1 3.5 0 3.5')
    paths = pex25d.export(scene, 'gmsh', str(tmp_path),
                          options={'mesh_size_edge_um': .5, 'mesh_size_max_um': 2.0})
    mask = 24/145 + .5 * (3 * (3.1 + 6) + 24/145)
    copper = 12 + 3 * (3.1 + 6)
    assert meshed_volumes(paths[0]) == pytest.approx({
        'mask': mask, 'core': 64, 'air': 11*11*9 - 64 - mask - copper,
    }, rel=1e-9, abs=0)


@pytest.mark.parametrize('case', ['valid', 'zero-height', 'overlap', 'non-slab-footprint'])
def test_direct_mesh_validates_ground_plane_slabs(tmp_path: Path, case: str):
    # A finite slab can be used without a finite reference. Its 6×6 footprint
    # occupies only part of the 8×8 window, even with a ground plane.
    scene = pex25d.resolve(pex25d.read_text(b"""PEX25D 1.0 REQUIRES CAPABILITIES DIELECTRIC_SLABS,DIELECTRIC_SLAB_FOOTPRINTS
UNITS LENGTH um GRID 0.1
GROUND_PLANE bulk NET GND Z_OFFSETS -1 0
DIELECTRIC_BACKGROUND air PERMITTIVITY 1
DIELECTRIC_SLAB core PERMITTIVITY 4.5 Z_OFFSETS 0 1 OUTER 0 0 6 0 6 6 0 6
METAL top Z_OFFSETS 1 2
CONDUCTOR A SIG
BOX CONDUCTOR A LAYER top LL 1 1 UR 2 5
DOMAIN_BOX LL -1 -1 -1 UR 7 7 3
"""), strict=True)
    slab = scene.dielectrics[0]
    directory = tmp_path/'deck'
    settings = GmshMeshOptions(mesh_size_edge_um=.5, mesh_size_max_um=2)
    if case == 'valid':
        mesh = write_mesh(scene, settings, str(directory))
        assert meshed_volumes(mesh.msh_path)['core'] == pytest.approx(36, rel=1e-9, abs=0)
        return
    if case == 'zero-height':
        slab.zhigh = slab.zlow
    elif case == 'overlap':
        other = scene.dielectrics.add()
        other.CopyFrom(slab)
        other.name = 'other'
        other.permittivity = 1.5
    else:
        slab.kind = pex25d.proto.dielectric.DIELECTRIC_KIND_SIMPLE
    with pytest.raises(ExportError, match='PEX25D-E0214'):
        write_mesh(scene, settings, str(directory))
    assert not directory.exists()


def test_pcb_mesh_preserves_finite_copper_mask_window_bore_and_lower_air(tmp_path: Path):
    # The physical stack is offset inside the enclosure. Extending the core to
    # a wall or dropping the lower air would change the native mesh volumes.
    scene = pcb_scene()
    before = scene.SerializeToString(deterministic=True)
    solids = scene_solids(scene, 8)
    for position, expected in [((1, 1, 0), 'core'), ((3, 3, 0), 'air'),
                               ((1, 3, 2.2), 'air'), ((1, 1, 2.2), 'mask'),
                               ((1, 3, 1.5), 'SIG'), ((1, 1, -1.5), 'GND'),
                               ((1, 1, -3.5), 'air'), ((7, 1, 0), 'air')]:
        assert body_at(solids, *position) == expected
    mesh = write_mesh(scene, GmshMeshOptions(mesh_size_edge_um=.5, mesh_size_max_um=2), str(tmp_path))
    assert mesh.domain.physical_stack_extent == scene.domain.box
    assert mesh.domain.numerical_extent == scene.electrical_reference.box
    assert [group.name for group in mesh.terminals] == ['SIG', 'GND']
    assert mesh.outer_boundary is not None
    assert meshed_volumes(mesh.msh_path) == pytest.approx({
        'core': (36-4)*2, 'mask': (12-2)*.5, 'air': 11*11*9 - 2*12 - 64 - 5}, rel=1e-9, abs=0)
    assert scene.SerializeToString(deterministic=True) == before


@pytest.mark.parametrize('invalid', ['open', 'padding', 'contact', 'absent_net', 'flush_mask'])
def test_finite_mesh_rejects_mismatched_exterior_before_output(tmp_path: Path, invalid: str):
    scene = pcb_scene()
    reference = scene.electrical_reference
    if invalid == 'open':
        reference.exterior = reference.OPEN
        reference.ClearField('box')
    elif invalid == 'flush_mask':
        # The top of the mask projects beyond the foil. Air clearance must
        # include this material even when the physical window is flush.
        scene.domain.box.upper_right.z = reference.box.upper_right.z = 25
    elif invalid == 'absent_net':
        reference.net = 'missing'
    elif invalid == 'contact':
        reference.box.lower_left.x = 0
    settings = GmshMeshOptions(exterior_padding_um=.5 if invalid == 'padding' else 0)
    with pytest.raises(ExportError, match={'padding': 'padding', 'contact': 'touches',
                                            'open': 'OPEN', 'absent_net': 'missing',
                                            'flush_mask': 'clearance'}[invalid]):
        write_mesh(scene, settings, str(tmp_path/'invalid'))
    assert not (tmp_path/'invalid').exists()
