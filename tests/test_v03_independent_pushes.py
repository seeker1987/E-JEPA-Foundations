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
