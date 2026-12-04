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

"""Closed internal surfaces preserve materials and leave every terminal intact."""

import math
from pathlib import Path
from typing import Tuple

import gmsh
import numpy as np
import pytest

from kpex.plugin_api.v1 import ExportError
from kpex_protobuf.kpex.pex25d.pex25d_scene_pb2 import PEX25DScene
from klayout_pex_plugins.gmsh import BoxPartition, GmshMeshOptions, write_mesh
from klayout_pex_plugins.gmsh.mesh import _validate_partitions
from klayout_pex_plugins.gmsh.solids import scene_solids, BodyKind
from .test_exporter import meshed_volumes


@pytest.mark.parametrize('lower,upper', [
    ((0, 0, 0), (0, 1, 1)), ((0, 0, 0), (-1, 1, 1)),
    ((-1e308, 0, 0), (1e308, 1, 1)), ((0, 0, 0), (1e200, 1e200, 1e200)),
    ((0, 0, 0), (math.inf, 1, 1)), ((math.nan, 0, 0), (1, 1, 1)),
    ((0, 0), (1, 1, 1)), ((False, 0, 0), (1, 1, 1)),
])
def test_invalid_bounds_fail_without_gmsh(lower: Tuple[float, ...], upper: Tuple[float, ...]):
    with pytest.raises(ExportError, match='finite, strictly ordered'):
        BoxPartition('probe', lower, upper)


def test_domain_and_partition_boundaries_are_strict(two_nets: PEX25DScene):
    solids = scene_solids(two_nets, field_margin_um=0)
    low = solids.um(solids.field.left)
    for value, valid in [(low + 1e-6, True), (low, False), (low - 1e-6, False)]:
        partition = BoxPartition('probe', (value, 0, .5), (.5, .5, .75))
        if valid:
            _validate_partitions(solids, (partition,))
        else:
            with pytest.raises(ExportError, match='strictly inside'):
                _validate_partitions(solids, (partition,))
    first = BoxPartition('one', (0, 0, .1), (.2, .2, .3))
    for x, valid in [(.200001, True), (.2, False), (.199999, False)]:
        other = BoxPartition('two', (x, 0, .1), (.5, .2, .3))
        if valid:
            _validate_partitions(solids, (first, other))
        else:
            with pytest.raises(ExportError, match='overlap or touch'):
                _validate_partitions(solids, (first, other))
    with pytest.raises(ExportError, match='Duplicate'):
        _validate_partitions(solids, (first, first))


def test_closed_surface_preserves_dielectric_volumes_and_terminal_tags(two_nets: PEX25DScene, tmp_path: Path):
    partition = BoxPartition('probe', (1.9, -.1, .9), (3.1, 1.1, 1.6))
    result = write_mesh(two_nets, GmshMeshOptions(mesh_size_edge_um=.5, mesh_size_max_um=2),
                        str(tmp_path), box_partitions=(partition,))
    solids = scene_solids(two_nets, field_margin_um=0)
    expected = {}
    for prism in solids.prisms:
        if prism.body.kind == BodyKind.DIELECTRIC:
            volume = prism.region.area() * (prism.zhigh - prism.zlow) * solids.grid_um**3
            expected[prism.body.name] = expected.get(prism.body.name, 0) + volume
    assert meshed_volumes(result.msh_path) == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert [(g.tag, g.name) for g in result.terminals] == [(1, 'subs'), (2, 'neta'), (3, 'netb'), (4, 'F')]
    assert result.outer_boundary.tag == 5
    assert result.internal_surfaces[0].tag == 6
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.open(result.msh_path)
        triangles = []
        for face in gmsh.model.getEntitiesForPhysicalGroup(2, 6):
            _, nodes = gmsh.model.mesh.getElementsByType(2, face)
            triangles.extend(np.asarray(nodes).reshape(-1, 3))
        triangles = np.asarray(triangles)
        edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        edges.sort(axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert np.all(counts == 2), 'Every surface edge must meet two triangles'
        _, nodes = gmsh.model.mesh.getElementsByType(4)
        tetrahedra = np.asarray(nodes).reshape(-1, 4)
        faces = np.concatenate([tetrahedra[:, indices] for indices in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])])
        faces.sort(axis=1)
        keys = np.ascontiguousarray(faces).view(np.dtype((np.void, faces.dtype.itemsize * 3))).ravel()
        unique, counts = np.unique(keys, return_counts=True)
        triangles.sort(axis=1)
        lookup = np.ascontiguousarray(triangles).view(np.dtype((np.void, triangles.dtype.itemsize * 3))).ravel()
        positions = np.searchsorted(unique, lookup)
        assert np.all(unique[positions] == lookup)
        assert np.all(counts[positions] == 2), 'A partition must remain inside dielectric'
    finally:
        gmsh.finalize()


def test_partition_cutting_a_conductor_fails_before_meshing(two_nets: PEX25DScene, tmp_path: Path):
    with pytest.raises(ExportError, match='intersects a conductor'):
        write_mesh(two_nets, GmshMeshOptions(), str(tmp_path),
                   box_partitions=(BoxPartition('cut', (2.5, -.1, .9), (3.1, 1.1, 1.5)),))
