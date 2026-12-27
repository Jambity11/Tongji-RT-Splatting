import sys,os,time,subprocess,json,hashlib,math,ast,fcntl
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import ExitStack,closing
import argparse
cli = argparse.ArgumentParser(description="Render three synchronized layers from a completed 61k run.")
cli.add_argument("scene", choices=["van", "showcase"])
cli.add_argument("run", type=Path)
cli.add_argument("output", type=Path)
options = cli.parse_args()
van = options.scene == "van"
repo = Path(__file__).resolve().parents[1] / "work/official"
run = options.run.resolve()
out = options.output.resolve()
out.mkdir(exist_ok=True, parents=True)
lock=(out/'render.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (out/'DONE').exists(): sys.exit('Tour already completed.')
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.chdir(repo)
sys.path.insert(0,str(repo))
def free():
    return int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
mem=free()
print('Free memory (MiB):',mem)
if mem<10240: sys.exit('Low headroom. Retry when the GPU is free.')
import numpy as np,torch,imageio_ffmpeg as ff
torch.cuda.set_per_process_memory_fraction(8*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
torch.set_num_threads(1)
from gaussian_renderer import GaussianModel,render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
cfg=ast.parse((run/'cfg_args').read_text().strip(),mode='eval').body
args=NS(**{p.arg:ast.literal_eval(p.value) for p in cfg.keywords})
pipe=NS(convert_SHs_python=False,compute_cov3D_python=False,depth_ratio=0.,debug=False,init_stage=False)
model=GaussianModel(args.sh_degree,args)
model.load_ply(str(run/'point_cloud/iteration_61000/point_cloud.ply'))
model.light_mlp.eval()
model.dir_encoding.eval()
bg=torch.full((3,),float(args.white_background),device='cuda')
cams={a['img_name']:a for a in json.loads((run/'cameras.json').read_text())}
if van:
    cams = {int(k): v for k, v in cams.items()}
W,H,FPS = (960,540,24) if van else (1280,720,30)
def unit(v):return v/np.linalg.norm(v)
def route(ids,n):
    # Bezier spline of positions and camera bases. Orthonormalize each basis.
    ctrls=[cams[i] for i in ids]
    a=ctrls[0]
    fx=2*math.atan(a['width']/(2*a['fx']))
    fy=2*math.atan(a['height']/(2*a['fy']))
    proj=getProjectionMatrix(znear=.01,zfar=100.,fovX=fx,fovY=fy).T.contiguous().cuda()
    d=len(ids)-1
    for t in (np.linspace(0,1,n) if van else (np.arange(n)+.5)/n):
        t=.65*t+.35*(3*t*t-2*t*t*t)
        weights=np.array([math.comb(d,i)*t**i*(1-t)**(d-i) for i in range(d+1)])
        p=weights@np.array([v['position'] for v in ctrls])
        a=np.einsum('i,ijk->jk',weights,np.array([v['rotation'] for v in ctrls]))
        f=unit(a[:,2]);right=unit(np.cross(a[:,1],f));down=np.cross(f,right)
        c=np.eye(4);c[:3,:3]=np.column_stack((right,down,f));c[:3,3]=p
        view=torch.tensor(np.linalg.inv(c).T,dtype=torch.float32,device='cuda').contiguous()
        yield MiniCam(W,H,fy,fx,.01,100.,view,view@proj),c.tolist()
def shot(name,keys,count):
    return ([f'{name}_{i:04d}' for i in keys],count)
shots=[shot('middle',[4,10,16,23,30,37,44,50,55,60],240),
       shot('up',[6,12,18,25,32,39,45,51,57,62],210),
       shot('down',[22,28,34,41,47,53,59,64],150)]
if van:
    shots = [([1,3,5,7,9,11,13,14],192),([165,166,167,168,169],144),([184,185,186,187],96)]
layers={'Composite':'final_rendering','Reflection':'render_spec','Transmission':'render_tran'}
def encode(name):
    stream=ff.write_frames(str(out/(name+'.part.mp4')),(W,H),fps=FPS,codec='libx264',quality=None,macro_block_size=1,pix_fmt_out='yuv420p',output_params=['-crf','16','-preset','veryfast','-threads','2','-movflags','+faststart'])
    stream.send(None)
    return stream
paths=[]
with ExitStack() as stack,torch.no_grad():
    streams={n:stack.enter_context(closing(encode(n))) for n in layers}
    for s,(ids,n) in enumerate(shots,1):
        for j,(cam,pose) in enumerate(route(ids,n)):
            if j%60==0 and free()<5120:sys.exit('Low memory: stopped tour only. Retry when the GPU is free.')
            a=render(cam,model,pipe,bg)
            for name,k in layers.items():
                im=(a[k].clamp(0,1)*255).byte().permute(1,2,0).contiguous().cpu().numpy()
                streams[name].send(im.tobytes())
            del a
            paths.append({'shot':s,'c2w':pose})
            if j%30==0:print('Shot',s,' frame',len(paths),'of',sum(size for _,size in shots),'Peak PyTorch MiB:',int(torch.cuda.max_memory_reserved()/2**20))

(out/'poses.json').write_text(json.dumps(paths))
records=[hashlib.sha256((out/'poses.json').read_bytes()).hexdigest()+'  poses.json']
for name in layers:
    tmp=out/(name+'.part.mp4')
    count,_=ff.count_frames_and_secs(str(tmp))
    if count!=len(paths):raise ValueError((name,count))
    path=out/(name+'.mp4')
    tmp.replace(path)
    records.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name)
(out/'tour.sha256').write_text('\n'.join(records)+'\n')
import zipfile
with zipfile.ZipFile(out/'tour.part','w') as z:
    for name in ['Composite.mp4','Reflection.mp4','Transmission.mp4','poses.json','tour.sha256']:
        z.write(out/name,name)
(out/'tour.part').replace(out/'tour.zip')
(out/'DONE').touch()
print('TOUR_OK',out)
