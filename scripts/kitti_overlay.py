"""Re-draw a KITTI overlay for the converged draw with the largest start error.

Deterministically re-solves that draw (same seed as run_kitti_calibration.py).

    python scripts/kitti_overlay.py 2011_09_26_drive_0005_extract results/kitti/drive_0005 /path/to/2011_09_26
"""
import os,sys,json; os.environ["OMP_NUM_THREADS"]="1"; sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import numpy as np, cv2, multiprocessing as mp
import run_kitti_calibration as rk
from calib.kitti_data import *
from calib import joint_calib as jc
from calib.joint_data import prepare_frames
drive, out = sys.argv[1], sys.argv[2]
r=json.load(open(f'{out}/metrics.json'))
D=sys.argv[3] if len(sys.argv) > 3 else '/workspace/kitti_data/2011_09_26'
c=KittiCache(f'{D}/{drive}',D); traj=rk.odometry(c,c.cache_dir/'odometry_cw.npz'); K=c.K
Tg=gt_lidar_to_rect_cam2(c.calib); dref=rk.trigger_reference_dt(c)
n=len(c.lidar_t); idx=np.arange(2,n-2); blk=((idx-idx[0])//10)%2; tr,te=idx[blk==0],idx[blk==1]
rng=np.random.default_rng(2026); draws=[]
for i in range(len(r['draws']['base'])):
    dR,dtr,ddt=rk.random_perturbation(rng); draws.append((rk.perturb(Tg,dR,dtr),dref+ddt))
rows=r['draws']['base']; cand=[i for i,w in enumerate(rows) if w['success']]
wi=max(cand,key=lambda i: rows[i]['init']['rot_deg']+rows[i]['init']['trans_cm']/5)
T0,dt0=draws[wi]
rk.G.update(traj=traj,K=K,train_idx=tr,bounded_line_search=True,base={'cache':c})
with mp.get_context('fork').Pool(4) as p:
    res=p.map(rk._solve_task,[('base',T0,dt0,ds) for ds in (dt0,)+rk.START_DTS])
b=min(res,key=lambda q:q['cost'])
e=rk.errors(b['T'],b['dt'],Tg,dref); print(wi,e, rows[wi]['multi_start'])
test=prepare_frames(c,traj,te,K,Tg,dref,margin_px=100.0); P=jc.JointProblem(test,traj,K,Tg)
f=P.frames[int(np.argmax([len(q.q_point) for q in P.frames]))]
w=rows[wi]['init']
panels=[rk.overlay_img(c,P,f,T0,dt0,f"initial guess (draw {wi}: {w['rot_deg']:.1f} deg, {w['trans_cm']:.0f} cm, {w['dt_ms']:+.0f} ms)"),
        rk.overlay_img(c,P,f,b['T'],b['dt'],f"joint estimate ({e['rot_deg']:.2f} deg, {e['trans_cm']:.1f} cm, {e['dt_ms']:+.1f} ms vs GT)"),
        rk.overlay_img(c,P,f,Tg,dref,"KITTI ground truth")]
cv2.imwrite(f'{out}/overlay_before_after.jpg',np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,88])
