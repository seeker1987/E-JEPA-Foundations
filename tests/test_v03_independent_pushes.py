import importlib.util
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip("mujoco")
p=Path(__file__).resolve().parents[1]/"scripts"/"collect_v03_independent_pushes.py"
spec=importlib.util.spec_from_file_location("collector_v03",p); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def test_seed_controls_independent_episode_variation():
    s,e,a=mod.run_episode(1.,0.8,1000.,20.,123,0,0)
    _,_,b=mod.run_episode(1.,0.8,1000.,20.,124,1,0)
    assert a["initial_y_m"] != b["initial_y_m"] and a["push_amplitude"] != b["push_amplitude"]
    assert all(np.isfinite(v).all() for v in s.values()) and all(np.isfinite(v).all() for v in e.values())
def test_sweep_records_independent_episodes_and_keeps_labels_out(tmp_path):
    s,e,r=mod.collect_sweep(tmp_path,2,900,masses=(0.5,1.),frictions=(0.2,1.4),stiffnesses=(1000.,))
    assert len(r)==8 and set(np.unique(e["episode_id"]))==set(range(8))
    assert len(np.unique(e["condition_id"]))==4
    assert "condition_id" not in s and "mass" not in s
    assert all(x["contact_samples_above_0_01N"]>0 for x in r)
    assert all(np.isfinite(v).all() for v in s.values())

def test_same_seed_reproduces_episode_exactly():
    s1,e1,r1=mod.run_episode(1.,0.8,1000.,20.,777,0,2)
    s2,e2,r2=mod.run_episode(1.,0.8,1000.,20.,777,0,2)
    for key in s1:
        np.testing.assert_array_equal(s1[key],s2[key])
    for key in e1:
        np.testing.assert_array_equal(e1[key],e2[key])
    assert r1 == r2

def test_sweep_matches_nuisance_seeds_across_conditions(tmp_path):
    _,_,reports=mod.collect_sweep(
        tmp_path,2,base_seed=12000,
        masses=(0.5,1.0),frictions=(0.2,1.4),stiffnesses=(1000.0,)
    )
    by_condition={}
    for row in reports:
        by_condition.setdefault(row["condition_id"],[]).append(row)
    assert len(by_condition)==4
    for local_index in range(2):
        rows=[by_condition[cid][local_index] for cid in sorted(by_condition)]
        assert len({row["seed"] for row in rows})==1
        assert len({row["initial_y_m"] for row in rows})==1
        assert len({row["push_amplitude"] for row in rows})==1

def test_object_friction_changes_matched_episode_outcome():
    _, low, _ = mod.run_episode(1.0, 0.2, 1000.0, 20.0, 4242, 0, 0)
    _, high, _ = mod.run_episode(1.0, 0.8, 1000.0, 20.0, 4242, 1, 1)
    difference = np.max(np.abs(low["object_position"] - high["object_position"]))
    assert difference > 1e-6, "Object friction levels produced indistinguishable trajectories"
