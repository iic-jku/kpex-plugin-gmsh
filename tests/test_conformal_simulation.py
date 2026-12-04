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

"""A stratified parallel-plate capacitor checks the meshed field films electrically.

Insulating side walls make the solution one-dimensional: C = epsilon_0 A / sum(d/k).
The root metal layer has no shapes; its films must still cover the field. Only a
native Palace executable is needed, not the Palace plugin. Runs are sequential.
"""

import csv
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from kpex import pex25d
from klayout_pex_plugins.gmsh import GmshMeshOptions, LENGTH_UNIT_M, write_mesh
from .conftest import DATA


@pytest.mark.skipif(shutil.which('palace') is None, reason='Palace executable is not installed')
@pytest.mark.parametrize('field_height', [.05, .3])
def test_conformal_field_capacitance(tmp_path: Path, field_height: float):
    text = (DATA / 'conformal_field_capacitor.pex25d').read_text(encoding='utf-8')
    path = tmp_path / 'scene.pex25d'
    path.write_text(text.replace('THICKNESS_ON_FIELD 0.3', f'THICKNESS_ON_FIELD {field_height}'), encoding='utf-8')
    scene = pex25d.resolve(pex25d.read(str(path)))
    mesh = write_mesh(scene, GmshMeshOptions(mesh_size_edge_um=.15, mesh_size_max_um=.3), str(tmp_path))
    assert len(mesh.terminals) == 2
    assert mesh.outer_boundary is not None
    ground, = (g for g in mesh.terminals if g.name == 'subs')
    terminal, = (g for g in mesh.terminals if g.name != 'subs')
    # This is Palace's native input format, not a KPEX-owned saved format.
    config = {
        'Problem': {'Type': 'Electrostatic', 'Output': 'postpro'},
        'Model': {'Mesh': Path(mesh.msh_path).name, 'L0': LENGTH_UNIT_M},
        'Domains': {'Materials': [{'Attributes': [g.tag], 'Permittivity': g.permittivity}
                                  for g in mesh.dielectrics]},
        'Boundaries': {
            'Terminal': [{'Index': terminal.tag, 'Attributes': [terminal.tag]}],
            'Ground': {'Attributes': [ground.tag]},
            'ZeroCharge': {'Attributes': [mesh.outer_boundary.tag]},
        },
        'Solver': {'Order': 1, 'Linear': {'Type': 'BoomerAMG', 'KSPType': 'CG', 'Tol': 1e-10, 'MaxIts': 200}},
    }
    config_path = tmp_path / 'palace.json'
    config_path.write_text(json.dumps(config), encoding='utf-8')
    result = subprocess.run(['palace', str(config_path)], cwd=tmp_path,
                            capture_output=True, encoding='utf-8', timeout=120)
    (tmp_path / 'solver.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    assert result.returncode == 0, result.stdout + result.stderr
    with (tmp_path / 'postpro/terminal-C.csv').open(encoding='utf-8') as stream:
        rows = list(csv.reader(stream))[1:]
    # One square micrometre, a 1 um gap: inner film k=2, outer k=5, then air.
    expected = 8.8541878128e-12 * 1e-12 / ((.05 / 2 + (field_height - .05) / 5 + 1 - field_height) * 1e-6)
    assert len(rows) == 1 and len(rows[0]) == 2
    assert int(float(rows[0][0])) == terminal.tag
    # A linear potential per layer is represented exactly by first-order
    # elements. The tolerance allows solver/constant rounding, not geometry errors.
    assert float(rows[0][1]) == pytest.approx(expected, rel=1e-5, abs=0)
