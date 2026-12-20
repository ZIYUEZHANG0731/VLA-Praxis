"""Sample one LIBERO-PRO start and check replay in two independent simulators."""
import argparse
from hashlib import sha256
from pathlib import Path
import io
import json
import random
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenes.verify import NAMES, PARAMS, REGIONS, TAGS as OBJECTS, TASKS, case_spec, check as require


if __name__ == '__main__':
    # Let readers inspect the CLI without the optional native packages.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', type=int, choices=range(len(TASKS)))
    parser.add_argument('ordinal', type=int, help='Nonnegative index shared by paired layouts')
    parser.add_argument('--layout', help=f'Permutation of {OBJECTS}. Defaults to original placements.')
    parser.add_argument('--out', type=Path, required=True, help='New directory for one local start')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output directory exists')

import mujoco
import numpy as np
from liberopro.liberopro.envs import OffScreenRenderEnv

MODEL_FIELDS = PARAMS['scene_model_fields']
CONTROL = PARAMS['controller']
CAMERAS = PARAMS['cameras']
WIDTH = PARAMS['camera_pixels']
STEP_HZ = PARAMS['control_hz']
WARMUP = PARAMS['warmup_steps']


def array_hash(data):
    return sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def scene(env):
    fields = {k: array_hash(getattr(env.sim.model, k)) for k in MODEL_FIELDS}
    return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def make_env(bddl):
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl), controller=CONTROL, camera_heights=WIDTH, camera_widths=WIDTH,
        camera_names=list(CAMERAS), control_freq=STEP_HZ,
    )


def sample(env, seed):
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    env.reset()
    return np.asarray(env.get_sim_state()).copy(), bool(env.check_success())


def replay(env, seed, state):
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    warm = np.array([0., 0., 0., 0., 0., 0., -1.])
    for _ in range(WARMUP):
        observation, _, done, _ = env.step(warm)
        if done or env.check_success():
            raise ValueError("Initial state terminates in the reset warmup")
    images = {cam: array_hash(observation[f"{cam}_image"]) for cam in CAMERAS}
    body = {key: array_hash(observation[key]) for key in (
        "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
    )}
    return {"settled_state_sha256": array_hash(env.get_sim_state()), "cameras": images, "proprioception": body}


RANGE=re.compile(r"\((\w+)_region\s+\(:target main_table\)\s+\(:ranges\s*\(\s*\(([^)]+)\)")


def body_centers(env):
    out={}
    for tag,name in zip(OBJECTS,NAMES,strict=True):
        names=[str(n) for n in env.sim.model.body_names]
        matching=[n for n in names if re.fullmatch(rf'{name}_1_main',n)]
        if not matching:
            matching=[n for n in names if n.startswith(name+'_1') and ('_main' in n or n==name+'_1')]
        require(len(matching)==1,f'Could not uniquely attribute simulated body {name}: {matching}')
        positions=np.asarray(env.sim.data.body_xpos[env.sim.model.body_name2id(matching[0])]).copy()
        out[tag]=positions
    return out


def physical(env,layout,regions):
    centers=body_centers(env)
    workspace=np.asarray(env.env.workspace_offset)
    selection=dict(zip(OBJECTS,layout,strict=True))
    for tag in OBJECTS:
        low,high=regions[selection[tag]]
        xy=centers[tag][:2]-workspace[:2]
        if not (np.all(xy>=low-.012) and np.all(xy<=high+.012)):
            raise ValueError(f'Object placed outside requested native region {tag}: {xy.tolist()}')
    for contact in env.sim.data.contact[:env.sim.data.ncon]:
        if contact.dist < -.012:
            names=[env.sim.model.geom_id2name(idx) for idx in (contact.geom1,contact.geom2)]
            if all(name and any(obj in name for obj in NAMES) for name in names):
                raise ValueError(f'Native bodies deeply interpenetrate: {names}')
    return {'positions_xyz':{tag:value.tolist() for tag,value in centers.items()}}


def one_family(envs,layout,regions,reset,denied_raw=(),denied_settled=()):
    (a,goala),(b,goalb)=[sample(e,reset) for e in envs]
    raw=array_hash(a)
    if goala or goalb or not np.isfinite(a).all() or raw in denied_raw:
        raise ValueError('State already succeeds, is nonfinite, or repeats a protected identity')
    if raw!=array_hash(b):
        raise ValueError('Two independent native resets disagree')
    first,second=[scene(e) for e in envs]
    if first!=second:
        raise ValueError('The two native model scenes differ')
    views=[physical(e,layout,regions) for e in envs]
    if views[0]!=views[1]:
        raise ValueError('The realized placements differ between native replicas')
    results=[replay(e,reset,a) for e in envs]
    if results[0]!=results[1] or results[0]['settled_state_sha256'] in denied_settled:
        raise ValueError('Native warmup disagrees or reuses a protected settled fingerprint')
    if not all(scene(e)==first and not e.check_success() for e in envs):
        raise ValueError('Native scene changed or solved at warmup')
    warmed=physical(envs[0],layout,regions)
    if not np.isfinite(list(warmed['positions_xyz'].values())).all():
        raise ValueError('Warmup object locations nonfinite')
    for tag,center in warmed['positions_xyz'].items():
        baseline=np.asarray(views[0]['positions_xyz'][tag])
        if np.linalg.norm(np.asarray(center)[:2]-baseline[:2])>.045:
            raise ValueError(f'Object lost stable initialization during warmup: {tag}')
    return a,{'cpu_replay':results[0],'raw_placement':views[0],'warm_placement':warmed,'scene_sha256':first,'state_sha256':raw,
              'scene_state_sha256':sha256((first+':'+raw).encode()).hexdigest()}


JOINTS={0:'wooden_cabinet_1_middle_level',3:'wooden_cabinet_1_top_level',7:'flat_stove_1_button'}
TARGETS={
    0:('wooden_cabinet_1_middle_region',),1:('akita_black_bowl_1_default_site','flat_stove_1_cook_region'),
    2:('wine_bottle_1_default_site','wooden_cabinet_1_top_side'),
    3:('wooden_cabinet_1_top_region','akita_black_bowl_1_default_site'),
    4:('akita_black_bowl_1_default_site','wooden_cabinet_1_top_side'),
    5:('plate_1_default_site','main_table_stove_front_region'),
    6:('cream_cheese_1_default_site','akita_black_bowl_1_default_site'),
    7:('flat_stove_1_burner',),8:('akita_black_bowl_1_default_site','plate_1_default_site'),
    9:('wine_bottle_1_default_site','wine_rack_1_top_region'),
}
MOBILE=('wine_bottle_1','akita_black_bowl_1','plate_1','cream_cheese_1')


def contact_names(model,data):
    for contact in data.contact[:data.ncon]:
        names=[]
        for geom in (contact.geom1,contact.geom2):
            obj=int(model.geom_bodyid[geom])
            names.append(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,obj) or '')
        yield names,float(contact.dist)


def conflicts(model,data,kind):
    seen=set()
    for names,dist in contact_names(model,data):
        if dist>=-.005:
            continue
        left,right=names
        if kind=='hand':
            if any(x.startswith(('gripper','robot0')) for x in names) and not all(x.startswith(('gripper','robot0')) for x in names):
                seen.add(tuple(sorted(names)))
        else:
            furniture=kind.rsplit('_',2)[0]
            if any(name.startswith(furniture) for name in names) and any(name.startswith(MOBILE) for name in names):
                seen.add(tuple(sorted(names)))
    return seen


def check_sweep(model,data,joint):
    j=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,joint)
    require(j>=0 and model.jnt_limited[j],'Task articulation has no bounded workspace')
    slot=int(model.jnt_qposadr[j]); start=float(data.qpos[slot])
    low,high=map(float,model.jnt_range[j])
    end=high if abs(high-start)>abs(low-start) else low
    baseline=conflicts(model,data,joint)
    new=set()
    for value in np.linspace(start,end,13):
        data.qpos[slot]=value
        mujoco.mj_forward(model,data)
        new|=conflicts(model,data,joint)-baseline
    require(not new,f'Furniture sweep has new penetration with mobile objects: {sorted(new)}')
    return {'joint':joint,'from':start,'end':end,'samples':13,'new_mobile_penetrations':[]}


def solve_position(model,data,goal,arm_id,hand):
    qpos=np.asarray(model.jnt_qposadr[arm_id])
    dofs=np.asarray(model.jnt_dofadr[arm_id])
    limits=model.jnt_range[arm_id]
    jacp=np.zeros((3,model.nv))
    jacr=np.zeros((3,model.nv))
    for _ in range(85):
        delta=goal-data.site_xpos[hand]
        error=float(np.linalg.norm(delta))
        if error<.018:
            return error
        mujoco.mj_jacSite(model,data,jacp,jacr,hand)
        jac=jacp[:,dofs]
        dq=jac.T @ np.linalg.solve(jac@jac.T+np.eye(3)*.003,delta)
        data.qpos[qpos]=np.clip(data.qpos[qpos]+np.clip(dq,-.10,.10),limits[:,0]+.005,limits[:,1]-.005)
        mujoco.mj_forward(model,data)
    return float(np.linalg.norm(goal-data.site_xpos[hand]))


def qualify_reach(model,data,site,arm_id,hand):
    site_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,site)
    require(site_id>=0,f'Production target site changed: {site}')
    target=data.site_xpos[site_id].copy()
    start=data.site_xpos[hand].copy()
    baseline=conflicts(model,data,'hand')
    qpos=data.qpos.copy()
    supports=('cook_region','top_side','top_region','stove_front','burner')
    height=.17 if any(name in site for name in supports) else .10
    offsets=[(x,y,h) for h in (height,height+.06) for x,y in ((0,0),(.045,0),(-.045,0),(0,.045),(0,-.045))]
    for offset in offsets:
        previous=qpos.copy()
        data.qpos[:]=previous
        mujoco.mj_forward(model,data)
        requested=target+np.asarray(offset)
        clearance=max(requested[2]+.05,start[2])
        rising=start.copy()
        rising[2]=clearance
        high=requested.copy()
        high[2]=clearance
        trail=np.vstack((np.linspace(start,rising,6)[1:],np.linspace(rising,high,9)[1:],np.linspace(high,requested,6)[1:]))
        errors=[]
        for point in trail:
            errors.append(solve_position(model,data,point,arm_id,hand))
            if not errors[-1] < .025 or conflicts(model,data,'hand')-baseline:
                break
        else:
            # Reaching the final waypoint is insufficient if that pose collided.
            posture=data.qpos[model.jnt_qposadr[arm_id]].copy()
            data.qpos[:]=qpos
            mujoco.mj_forward(model,data)
            return {'native_site':site,'site_xyz':target.tolist(),'approach_xyz':requested.tolist(),
                    'interpolation_points':len(trail),'max_position_error_m':max(errors),
                    'solved_joint_pose':posture.tolist(),'new_robot_penetration':False}
    data.qpos[:]=qpos
    mujoco.mj_forward(model,data)
    raise RuntimeError(f'No collision-checked approach found for {site}')


def inspect(path, key, state):
    require(sha256(path.read_bytes()).hexdigest()==key["bddl_sha256"],'Variant changed during qualification')
    env=make_env(path)
    try:
        result = replay(env, key["reset_seed"], state)
        require(result == key["cpu_replay"] and scene(env) == key["scene_sha256"],
                "Simulator changed during geometric checks")
        model,data=env.sim.model._model,env.sim.data._data
        hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'gripper0_right_grip_site')
        joints=np.asarray([mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in env.env.robots[0].robot_model.joints])
        require(hand>=0 and len(joints)==7 and np.all(joints>=0),'Native Panda kinematics differ')
        task=key['task']
        reach=[]
        targets=TARGETS[task]
        if task==3:
            reach.append(qualify_reach(model,data,targets[-1],joints,hand))
            targets=targets[:-1]
        sweep=check_sweep(model,data,JOINTS[task]) if task in JOINTS else None
        reach.extend(qualify_reach(model,data,site,joints,hand) for site in targets)
        push=None
        if task==5:
            a=np.asarray(reach[0]['site_xyz']); b=np.asarray(reach[1]['site_xyz'])
            diff=b[:2]-a[:2]; distance=np.linalg.norm(diff)
            require(distance>.005,'Original push goal already reached')
            off={}
            for tag,p in body_centers(env).items():
                if tag=='P':
                    continue
                t=float(np.clip(np.dot(p[:2]-a[:2],diff)/(distance**2),0,1))
                off[tag]=float(np.linalg.norm(p[:2]-a[:2]-diff*t))
            require(min(off[tag] for tag in 'KSR')>.060,'Fixed obstacle intersects recorded push centerline')
            push={'centerline_m':float(distance),'fixed_center_clearance_m':{tag:off[tag] for tag in 'KSR'},
                  'mobile_center_clearance_m':{tag:off[tag] for tag in 'WAC'}}
        return {'case':key['id'],'scene_sha256':key['scene_sha256'],'task':task,
                'reach':reach,'articulation_sweep':sweep,'push_geometry':push}
    finally:
        env.close()


def check_case(path, key):
    require(sha256(path.read_bytes()).hexdigest() == key['bddl_sha256'], 'Unexpected BDDL')
    regions = {OBJECTS[REGIONS.index(name)]: np.asarray([float(x) for x in bounds.split()]).reshape(2, 2)
               for name, bounds in RANGE.findall(path.read_text().split('(:init')[0]) if name in REGIONS}
    require(set(regions) == set(OBJECTS), 'Missing placement region')
    envs = []
    try:
        for _ in range(2):
            envs.append(make_env(path))
        state, evidence = one_family(envs, key['layout'], regions, key['reset_seed'])
    finally:
        for env in envs:
            env.close()
    row = {**key, **evidence}
    row['geometry'] = inspect(path, row, state)
    stream = io.BytesIO()
    np.save(stream, state, allow_pickle=False)
    data = stream.getvalue()
    row['file_sha256'] = sha256(data).hexdigest()
    return row, data


def simulate(task, ordinal, layout, out):
    key, bddl = case_spec(task, ordinal, layout)
    name = TASKS[task]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(bddl)
        row, data = check_case(path, key)
    metadata = json.dumps(row, allow_nan=False, indent=2).encode()
    out.mkdir()
    for filename, content in ((name, bddl), ('state.npy', data), ('case.json', metadata)):
        with (out / filename).open('xb') as stream:
            stream.write(content)
    return row


if __name__ == '__main__':
    row = simulate(args.task, args.ordinal, args.layout, args.out)
    print(row['id'], 'verified and saved locally')
