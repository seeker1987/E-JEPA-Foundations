"""Independent seeded pusher/object episodes; labels remain evaluation-only."""
from __future__ import annotations
import argparse,json
from itertools import product
from pathlib import Path
import numpy as np
import mujoco

def run_episode(mass,friction,stiffness,damping,seed,episode_id,condition_id):
    rng=np.random.default_rng(seed)
    xml=f"""<mujoco model="e_jepa_v03"><compiler angle="radian" autolimits="true"/>
    <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
    <default><joint damping="0.2" armature="0.01"/><geom friction="0.8 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001" condim="3"/></default>
    <worldbody><light pos="0 0 3" dir="0 0 -1"/><geom name="floor" type="plane" size="2 1 0.1" friction="0.05 0.005 0.0001"/>
    <body name="pusher" pos="-0.45 0 0.10"><joint name="pusher_slide" type="slide" axis="1 0 0" range="0 0.85"/>
    <geom type="box" size="0.08 0.14 0.10" mass="0.5"/><site name="pusher_touch_site" type="box" size="0.079 0.139 0.099"/></body>
    <body name="object" pos="0.12 0 0.09"><freejoint name="object_free"/>
    <geom name="object_geom" type="box" size="0.09 0.09 0.09" mass="{mass}" friction="{friction} 0.005 0.0001" solref="-{stiffness} -{damping}"/></body></worldbody>
    <actuator><position name="pusher_position" joint="pusher_slide" kp="350" kv="25" ctrlrange="0 0.85"/></actuator>
    <sensor><touch name="pusher_touch" site="pusher_touch_site"/></sensor></mujoco>"""
    model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model)
    pj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"pusher_slide")
    pq,pd=int(model.jnt_qposadr[pj]),int(model.jnt_dofadr[pj])
    oj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,"object_free")
    oq,od=int(model.jnt_qposadr[oj]),int(model.jnt_dofadr[oj])
    ob=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"object")
    si=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SENSOR,"pusher_touch"); sa=int(model.sensor_adr[si])
    mujoco.mj_resetData(model,data)
    y0=float(rng.uniform(-0.012,0.012)); amp=float(rng.uniform(0.66,0.78))
    data.qpos[oq:oq+3]=[0.12,y0,0.09]; data.qpos[pq]=0.; data.qvel[:]=0.
    mujoco.mj_forward(model,data)
    cmd=[]; ps=[]; touch=[]; times=[]; pos=[]; vel=[]
    for target,count in [(0.02,80),(amp,160),(amp,80),(0.02,120)]:
        for _ in range(count):
            data.ctrl[0]=target; mujoco.mj_step(model,data)
            cmd.append([target]); ps.append([data.qpos[pq],data.qvel[pd]])
            touch.append([data.sensordata[sa]]); times.append([data.time])
            pos.append(data.xpos[ob].copy()); vel.append(data.qvel[od:od+3].copy())
    n=len(cmd)
    s={"command":np.asarray(cmd,np.float32),"pusher_position_velocity":np.asarray(ps,np.float32),
       "touch_force":np.asarray(touch,np.float32),"time":np.asarray(times,np.float32)}
    e={"object_position":np.asarray(pos,np.float32),"object_velocity":np.asarray(vel,np.float32),
       "mass":np.full((n,1),mass,np.float32),"friction":np.full((n,1),friction,np.float32),
       "stiffness":np.full((n,1),stiffness,np.float32),"damping":np.full((n,1),damping,np.float32),
       "condition_id":np.full((n,1),condition_id,np.int32),"episode_id":np.full((n,1),episode_id,np.int32),
       "episode_seed":np.full((n,1),seed,np.int64)}
    r={"condition_id":condition_id,"episode_id":episode_id,"seed":seed,"mass_kg":mass,
       "friction":friction,"stiffness":stiffness,"damping":damping,"initial_y_m":y0,
       "push_amplitude":amp,"steps":n,"contact_samples_above_0_01N":int((s["touch_force"]>0.01).sum()),
       "maximum_touch_force_N":float(s["touch_force"].max()),
       "object_displacement_m":float(np.linalg.norm(e["object_position"][-1]-e["object_position"][0]))}
    return s,e,r

def collect_sweep(output_dir,episodes_per_condition=5,base_seed=7000,
                  masses=(0.5,1.,2.),frictions=(0.2,0.8,1.4),stiffnesses=(750.,1500.),damping=20.):
    if episodes_per_condition<2: raise ValueError("At least two independent episodes per condition are required")
    sp={}; ep={}; reports=[]; eid=0
    for cid,(m,f,k) in enumerate(product(masses,frictions,stiffnesses)):
        for local in range(episodes_per_condition):
            # Matched seed schedule: identical nuisance randomisation across
            # physical conditions for each replicate index. This isolates
            # material-parameter effects more cleanly while preserving
            # independent replicates across local episode indices.
            seed=int(base_seed+local*37)
            s,e,r=run_episode(m,f,k,damping,seed,eid,cid)
            for key,val in s.items(): sp.setdefault(key,[]).append(val)
            for key,val in e.items(): ep.setdefault(key,[]).append(val)
            reports.append(r); eid+=1
    sensors={k:np.concatenate(v) for k,v in sp.items()}
    evaluation={k:np.concatenate(v) for k,v in ep.items()}
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"sensor_inputs.npz",**sensors); np.savez_compressed(out/"evaluation_only.npz",**evaluation)
    report={"condition_count":len(set(x["condition_id"] for x in reports)),"episode_count":len(reports),
            "episodes_per_condition":episodes_per_condition,"total_steps":len(sensors["command"]),
            "split_warning":"Hold out condition_id for physical generalisation; episode_id for within-condition replication.",
            "episodes":reports}
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2)); return sensors,evaluation,reports

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,default=Path("runs/v0.3-independent"))
    p.add_argument("--episodes-per-condition",type=int,default=5); p.add_argument("--base-seed",type=int,default=7000)
    a=p.parse_args(); collect_sweep(a.output_dir,a.episodes_per_condition,a.base_seed)
if __name__=="__main__": main()
