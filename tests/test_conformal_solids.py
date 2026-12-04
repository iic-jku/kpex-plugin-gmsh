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

"""Cumulative field heights must not grow with the coating above a conductor (#5)."""

from pathlib import Path

import klayout.db as kdb
import pytest

from kpex import pex25d
from klayout_pex_plugins.gmsh.solids import scene_solids
from .conftest import DATA
from .test_solids import body_at


def conformal_solids(tmp_path: Path, height: float, *, empty_root: bool = False,
                     third: bool = False, inner_height: float = .05):
    text = (DATA / 'conformal_field.pex25d').read_text(encoding='utf-8')
    text = text.replace('THICKNESS_ON_FIELD 0.3', f'THICKNESS_ON_FIELD {height}')
    text = text.replace('THICKNESS_ON_FIELD 0.05', f'THICKNESS_ON_FIELD {inner_height}', 1)
    if empty_root:
        text = text.replace('BOX CONDUCTOR A LAYER met1', 'BOX CONDUCTOR A LAYER met2')
    if third:
        text = text.replace('CONDUCTOR A a',
            'DIELECTRIC_CONFORMAL outer WRAPS cap PERMITTIVITY 4.0 '
            'THICKNESS_OVER_WRAPPED 0.1 THICKNESS_BESIDE_WRAPPED 0.1 '
            'THICKNESS_ON_FIELD 0.2\nCONDUCTOR A a')
    path = tmp_path / 'scene.pex25d'
    path.write_text(text, encoding='utf-8')
    return scene_solids(pex25d.resolve(pex25d.read(str(path))), field_margin_um=8.0)


@pytest.mark.parametrize('height', [0, .049, .05, .051, .1, .3])
@pytest.mark.parametrize('empty_root', [False, True])
def test_field_extent_is_cumulative(tmp_path: Path, height: float, empty_root: bool):
    # Zero and one grid step below/at/above the inner film's top distinguish an
    # absent outer film from a thin one. Films on the field also exist without metal.
    solids = conformal_solids(tmp_path, height, empty_root=empty_root)
    probe = kdb.Region(kdb.Box(-3000, -3000, -2999, -2999))
    intervals = [(p.zlow, p.zhigh) for p in solids.prisms
                 if p.body.name == 'cap' and not (p.region & probe).is_empty()]
    assert intervals == ([(1050, 1000 + round(height * 1000))] if height > .05 else [])
    assert body_at(solids, -3, -3, 1.025) == 'lint'
    assert body_at(solids, -3, -3, max(1.05, 1 + height) + .001) == 'air'
    assert sum(p.region.area() * (p.zhigh - p.zlow) for p in solids.prisms) == \
        solids.field.area() * (solids.zhigh - solids.zlow)


@pytest.mark.parametrize('height', [0, .05, .3, 1.0])
def test_top_and_side_coatings_keep_incremental_thickness(tmp_path: Path, height: float):
    solids = conformal_solids(tmp_path, height)
    assert body_at(solids, .5, .5, 1.45) == 'lint'
    assert body_at(solids, .5, .5, 1.55) == 'cap'
    assert body_at(solids, .5, .5, 1.601) == 'air'
    assert body_at(solids, 1.05, .5, 1.4) == 'lint'
    assert body_at(solids, 1.15, .5, 1.4) == 'cap'
    # A field taller than the top coating fills up to its own height beside
    # the root, including the side-coating footprint, but not over the metal.
    assert body_at(solids, 1.15, .5, 1.8) == ('cap' if height == 1.0 else 'air')


def test_three_films_keep_separate_field_and_coating_heights(tmp_path: Path):
    solids = conformal_solids(tmp_path, .1, third=True)
    for z, body in [(1.025, 'lint'), (1.075, 'cap'), (1.15, 'outer'), (1.201, 'air')]:
        assert body_at(solids, -3, -3, z) == body
    assert body_at(solids, .5, .5, 1.65) == 'outer'
    assert body_at(solids, 1.25, .5, 1.4) == 'outer'


def test_tall_inner_field_does_not_raise_outer_coating(tmp_path: Path):
    # Resolved profile extents include the field. Using that bounding height
    # for the next coating would put it too high above the metal.
    solids = conformal_solids(tmp_path, .3, inner_height=1.0)
    assert body_at(solids, -3, -3, 1.8) == 'lint'
    assert body_at(solids, .5, .5, 1.55) == 'cap'
    assert body_at(solids, .5, .5, 1.601) == 'air'
