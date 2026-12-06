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
import math
from typing import Any

import klayout.db as kdb
import pytest

from kpex.plugin_api.v1 import ExportError
from kpex_protobuf.kpex.pex25d.pex25d_units_pb2 import Units
from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
from klayout_pex_plugins.gmsh.domain import domain_geometry, padding_grid_units, validate_domain_geometry
from klayout_pex_plugins.gmsh.options import GmshMeshOptions
from klayout_pex_plugins.gmsh.solids import scene_solids
from .test_solids import body_at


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


@pytest.mark.parametrize('unit, numerator, denominator', [
    (Units.LENGTH_UNIT_UM, 1, 1000), (Units.LENGTH_UNIT_NM, 1, 1), (Units.LENGTH_UNIT_M, 1, 10**9),
])
def test_padding_units_and_binary_roundoff(unit: int, numerator: int, denominator: int):
    units = Units(length=unit, grid_numerator=numerator, grid_denominator=denominator)
    assert padding_grid_units(.1, units) == 100
    assert padding_grid_units(math.nextafter(.1, math.inf), units) == 101


def test_domain_receipt_rejects_changed_extent_and_overflow(two_nets: PEX25DScene):
    domain = domain_geometry(two_nets.units, (-2000, -2000, -400), (5000, 4000, 3400), .5, 2.94)
    domain.numerical_extent.upper_right.x += 1
    with pytest.raises(ExportError, match='Numerical extent'):
        validate_domain_geometry(domain, .5)
    with pytest.raises(ExportError, match='64-bit'):
        domain_geometry(two_nets.units, (0, 0, 0), (2**63-1, 1, 1), .001, 2.94)
    with pytest.raises(ExportError, match='64-bit'):
        padding_grid_units(1e100, two_nets.units)


def test_padding_rejects_native_coordinate_overflow_before_box_creation(two_nets: PEX25DScene):
    from unittest.mock import patch
    from klayout_pex_plugins.gmsh.solids import _SolidsBuilder
    base = scene_solids(two_nets, 8)
    # The protobuf can hold this extent, but KLayout's native coordinate cannot.
    # Stop before a wrapped box could become apparently valid small geometry.
    with patch.object(_SolidsBuilder, 'build', return_value=base), patch(
            'klayout_pex_plugins.gmsh.solids.kdb.Box', wraps=kdb.Box) as box:
        with pytest.raises(ExportError, match='cannot be represented'):
            scene_solids(two_nets, 8, exterior_padding_um=2147483.647)
        # Only the original physical field is constructed, never the padded box.
        assert box.call_count == 1
