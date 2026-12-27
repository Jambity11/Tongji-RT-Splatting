"""Linux server, CPU-only. Run from the repository root."""
from pathlib import Path
from collections import Counter
import time, shutil, csv, os
import pycolmap as pc
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]/'work/Showcase'
images=root/'input'
files=sorted(images.glob('*.jpg'))
expected={'down':71,'middle':63,'up':66}
names={f'{clip}_{i:04d}.jpg' for clip,count in expected.items() for i in range(1,count+1)}
if {p.name for p in files}!=names:
    raise RuntimeError('Expected 200 original jpg files under '+str(images))
for p in files:
    with Image.open(p) as im:
        if im.size!=(1920,1080): raise ValueError(p)
        im.verify()
work=root/time.strftime('sfm-%Y%m%d-%H%M%S')
work.mkdir()
db=str(work/'features.db')
models=work/'models'
models.mkdir()
threads=min(6,len(os.sched_getaffinity(0)))
print('Working directory:',work,'CPU threads:',threads)
print('[1/4] SIFT on 200 frames',flush=True)
s=pc.SiftExtractionOptions()
s.num_threads=threads
s.max_image_size=1600
s.max_num_features=4096
pc.extract_features(db,str(images),camera_mode=pc.CameraMode.SINGLE,
                    camera_model='SIMPLE_RADIAL',sift_options=s,device=pc.Device.cpu)
print('[2/4] Exhaustive matching across all 3 camera paths',flush=True)
m=pc.SiftMatchingOptions()
m.num_threads=threads
pc.match_exhaustive(db,sift_options=m,device=pc.Device.cpu)
print('[3/4] Estimating camera poses',flush=True)
opt=pc.IncrementalPipelineOptions()
opt.num_threads=threads
opt.ba_use_gpu=False
maps=pc.incremental_mapping(db,str(images),str(models),options=opt)
if not maps: raise RuntimeError('No model registered. Keep features.db for diagnosis.')
for k,r in maps.items(): print('Model',k,r.num_reg_images(),'images',r.num_points3D(),'points')
idx=max(maps,key=lambda k:(maps[k].num_reg_images(),maps[k].num_points3D()))
best=maps[idx]
centers={best.images[i].name:np.asarray(best.images[i].projection_center()).reshape(3) for i in best.reg_image_ids()}
counts=Counter(n.split('_')[0] for n in centers)
lines=[f'Best model {idx}: {len(centers)}/200 registered, {best.num_points3D()} points',
       f'Mean reprojection error: {best.compute_mean_reprojection_error():.3f} px']
for c,n in expected.items(): lines.append(f'{c}: {counts[c]}/{n}')
print(*lines,sep='\n')
(work/'summary.txt').write_text('\n'.join(lines)+'\n')
(work/'missing.txt').write_text('\n'.join(sorted(names-set(centers))))
with (work/'centers.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['image','x','y','z'])
    for n in sorted(centers): w.writerow([n,*centers[n]])
print('[4/4] Undistorting registered images',flush=True)
scene=work/'scene'
scene.mkdir()
pc.undistort_images(str(scene),str(models/str(idx)),str(images))
sparse=scene/'sparse'
target=sparse/'0'
target.mkdir(exist_ok=True)
for p in sparse.glob('*.bin'): shutil.move(str(p),str(target/p.name))
for f in ['images.bin','cameras.bin','points3D.bin']:
    if not (target/f).is_file(): raise FileNotFoundError(target/f)
model=pc.Reconstruction(str(target))
if model.num_reg_images()!=len(centers): raise RuntimeError('Camera count mismatch')
for n in centers:
    if not (scene/'images'/n).is_file(): raise FileNotFoundError(n)
model.export_PLY(str(work/'preview.ply'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig=plt.figure(figsize=(9,7))
ax=fig.add_subplot(projection='3d')
pts=np.array([p.xyz for p in model.points3D.values()])
lo,hi=np.percentile(pts,[5,95],axis=0)
pts=pts[((pts>=lo)&(pts<=hi)).all(axis=1)]
if len(pts): ax.scatter(*pts[::max(1,len(pts)//5000)].T,color='gray',alpha=.2,s=1)
for key,color in [('up','#d65236'),('middle','#126aae'),('down','#208657')]:
    path=[centers[n] for n in sorted(centers) if n.startswith(key+'_')]
    if path: ax.plot(*np.array(path).T,'.-',color=color,label=key)
ax.legend()
ax.set_title('Showcase | Camera centers and sparse points')
ax.set_box_aspect([max(1e-6,b-a) for a,b in (ax.get_xlim(),ax.get_ylim(),ax.get_zlim())])
fig.savefig(work/'trajectory.png',dpi=150)
print(*lines,sep='\n')
print('Trajectory:',work/'trajectory.png')
print('SAM 2 input:',scene/'images')
print('SFM_DONE')
