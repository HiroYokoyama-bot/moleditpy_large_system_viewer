"""The ``moleditpy_cell`` molecule property as a session box."""

import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
Chem = pytest.importorskip("rdkit.Chem")

from large_system_viewer import controller as ctl
from large_system_viewer import settings
from large_system_viewer.system import cell_box

LATTICE = [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]]


def _mol(record=None):
    mol = Chem.RWMol()
    conf = Chem.Conformer(2)
    for i, (z, xyz) in enumerate([(8, (0.0, 0.0, 0.0)), (1, (0.96, 0.0, 0.0))]):
        idx = mol.AddAtom(Chem.Atom(z))
        conf.SetAtomPosition(idx, Chem.rdGeometry.Point3D(*xyz))
    mol.AddConformer(conf)
    mol = mol.GetMol()
    if record is not None:
        mol.SetProp("moleditpy_cell", record)
    return mol


def _record(**overrides):
    record = {"lattice": LATTICE, "origin": [0.0, 0.0, 0.0], "pbc": [True, True, True]}
    record.update(overrides)
    return json.dumps(record)


def test_cell_box_reads_the_lattice():
    box = cell_box(_mol(_record()))
    assert box is not None
    assert np.allclose(box, np.array(LATTICE))


def test_cell_box_without_the_property():
    assert cell_box(_mol()) is None
    assert cell_box(None) is None


def test_cell_box_rejects_a_malformed_record():
    assert cell_box(_mol("not json")) is None
    assert cell_box(_mol(json.dumps({"lattice": [[1.0, 0.0]]}))) is None
    assert cell_box(_mol(_record(lattice=[[0.0] * 3] * 3))) is None


def test_cell_box_rejects_a_non_periodic_record():
    assert cell_box(_mol(_record(pbc=[False, False, False]))) is None
    assert cell_box(_mol(_record(pbc="yes"))) is None


def test_cell_box_rejects_a_shifted_origin():
    # Boxes are drawn from the coordinate origin; a record whose cell
    # starts elsewhere (the MD System Builder's padded solvation boxes)
    # would be drawn in the wrong place, so it is ignored.
    assert cell_box(_mol(_record(origin=[-24.8, -24.9, -24.5]))) is None
    assert cell_box(_mol(_record(origin=[1.0, 0.0, 0.0]))) is None


def test_adopted_molecule_carries_its_cell_as_the_session_box():
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    control = ctl.Controller(context, values=dict(settings.DEFAULTS))
    control._adopt_molecule(_mol(_record()))
    assert control.session is not None
    assert np.allclose(control.session.box(), np.array(LATTICE))


def test_adopted_molecule_without_a_cell_has_no_box():
    context = SimpleNamespace(
        get_main_window=lambda: object(), show_status_message=lambda *a: None
    )
    control = ctl.Controller(context, values=dict(settings.DEFAULTS))
    control._adopt_molecule(_mol())
    assert control.session is not None
    assert control.session.box() is None
