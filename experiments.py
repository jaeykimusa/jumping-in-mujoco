"""Run the matched-reference experiments, write raw nominal data and per-trial scores."""
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import csv
import json
import mujoco
import numpy as np
from scipy import signal
from replay import replay, scene_model

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
SCENE = HERE / 'model/scene.xml'

def score(log, reference):
    t = log['t']
    n = np.searchsorted(t, reference['t'][-1])
    sim = log['qpos_mj']
    e = sim[:n+1,7:] - log['q_ref'][:n+1,6:]
    ev = log['qvel_mj'][:n+1,6:] - log['dq_ref'][:n+1,6:]
    fz = log['grf_world'][:,:,2].sum(axis=1)
    cf = (fz > 1)
    k = np.flatnonzero(~cf & (log['t_u'] > .4))
    new = k[np.r_[True,np.diff(k)>1]] if k.size else k
    ends = k[np.r_[np.diff(k)>1, True]] if k.size else k
    spans = [(i,j+1) for i,j in zip(new,ends) if j-i>=10]
    return dict(x=sim[n,0], hold_x=sim[-1,0], peak_z=sim[:n+1,2].max(), rms_q=np.sqrt(np.mean(e**2)),
                rms_v=np.sqrt(np.mean(ev**2)), tau_rms=np.sqrt(np.mean(log['u_sim'][:n]**2)),
                sat_ms=int(np.any(abs(log['u_cmd']) > reference['motor_range'][:,1]+1e-7,axis=1).sum()),
                other_ms=int(log['other_ground'].sum()),self_ms=int(log['self_contact'].sum()),
                liftoff=spans[0][0]/1000 if spans else None, touchdown=spans[0][1]/1000 if spans else None,
                flight_count=len(spans),hold_z=sim[-1,2],
                tilt_end_deg=float(np.rad2deg(np.arccos(np.clip(1-2*(sim[-1,4]**2+sim[-1,5]**2),-1,1)))))

def linear_model(model, rollout):
    data=mujoco.MjData(model)
    data.qpos[:]=rollout['qpos_mj'][0]
    mujoco.mj_forward(model,data)
    M=np.zeros((model.nv,model.nv))
    mujoco.mj_fullM(model,data,M)
    dof=model.jnt_dofadr[model.joint('FL_thigh_joint').id]
    J,b=M[dof,dof],model.dof_damping[dof]
    values={}
    for kd in [1,2,4]:
        kp=40
        coeffs=[J,b+kd,kp]
        poles=np.roots(coeffs)
        t=np.linspace(0,1,100001)
        _,y=signal.step(([kp],coeffs),T=t)
        times=lambda a:t[np.flatnonzero(y>=a)[0]]
        out=np.flatnonzero(abs(y-1)>.02)
        values[str(kd)] = dict(wn=np.sqrt(kp/J),zeta=(kd+b)/(2*np.sqrt(kp*J)),poles=[[p.real,p.imag] for p in poles],
            rise=times(.9)-times(.1),settle=t[out[-1]+1],overshoot=max(0,100*(max(y)-1)),peak=t[np.argmax(y)])
    (DATA/'linear.json').write_text(json.dumps(dict(J=J,b=b,cases=values),indent=2))

def main():
    results=[]
    for key,distance,kd,noisy,pulse in [
        ('open',45,0,False,0), ('pd',45,2,False,0),('lowD',45,1,False,0),('highD',45,4,False,0),
        ('long',65,2,False,0),('long_highD',65,4,False,0),
        ('pulse',45,2,False,-20),('noise',45,2,True,0),('both',45,2,True,-20)]:
        path=DATA/f'reference_0{distance}.npz'
        ref=np.load(path)
        kp=0 if key=='open' else 40
        for seed in range(10 if noisy else 1):
            with redirect_stdout(StringIO()):
                log=replay(path,SCENE,kp,kd,pulse_n=pulse,noisy=noisy,seed=seed)
            results.append(dict(case=key,target=distance/100,kp=kp,kd=kd,seed=seed,**score(log,ref)))
            if not noisy or seed==0:
                np.savez_compressed(DATA/f'{key}.npz',**log)
            if key=='pd':
                linear_model(scene_model(SCENE),log)
    with (DATA/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
if __name__=='__main__':
    main()
