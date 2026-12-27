"""Estimate RT-Splatting scope on training views. Run after checking mask alignment."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys,json,argparse
import numpy as np
from PIL import Image, ImageDraw
root=Path(__file__).resolve().parents[1]/'work'
repo=root/'official'
sys.path.insert(0,str(repo/'scene'))
import colmap_loader as col
p=argparse.ArgumentParser()
p.add_argument('--scene',type=Path)
args=p.parse_args()
if args.scene: scene=args.scene.resolve()
else:
    folders=[f.parent for f in (root/'Showcase').glob('sfm-*/scene/transparent_masks') if f.is_dir()]
    if len(folders)!=1: sys.exit('Use --scene /path/to/scene. Found: '+str(folders))
    scene=folders[0]
work=root/'scope'
work.mkdir(parents=True,exist_ok=True)
print('Scene:',scene)
sparse=scene/'sparse/0'
cams=col.read_intrinsics_binary(sparse/'cameras.bin')
views=sorted(col.read_extrinsics_binary(sparse/'images.bin').values(),key=lambda v:Path(v.name).stem)
records=[]
for i,v in enumerate(views):
    if i%8==0: continue
    cam=cams[v.camera_id]
    if cam.model=='PINHOLE': fx,fy,cx,cy=cam.params
    elif cam.model=='SIMPLE_PINHOLE': fx,cx,cy=cam.params;fy=fx
    else: raise ValueError(cam.model)
    R=v.qvec2rotmat()
    C=-R.T@v.tvec
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    maskfile=scene/'transparent_masks'/(Path(v.name).stem+'.png')
    with Image.open(maskfile) as im:
        if im.size!=(cam.width,cam.height) or len(im.getbands())!=1: raise ValueError(maskfile)
        mask=np.asarray(im.resize((cam.width//4,cam.height//4),Image.Resampling.NEAREST))>0
    h,w=mask.shape
    y,x=np.nonzero(mask)
    if not len(x) or mask.all(): raise ValueError(maskfile)
    pix=np.array([(x.mean()+.5)*cam.width/w,(y.mean()+.5)*cam.height/h,1.])
    d=R.T@np.linalg.solve(K,pix)
    records.append((v.name,C,d/np.linalg.norm(d),R,np.diag([w/cam.width,h/cam.height,1])@K,mask))
if len(records)!=175: raise ValueError('Expected 175 training frames')
C=np.array([e[1] for e in records])
D=np.array([e[2] for e in records])
A=np.eye(3)-D[:,:,None]*D[:,None,:]
center=np.linalg.solve(A.sum(axis=0),np.einsum('ijk,ik->j',A,C))
extent=np.median(np.linalg.norm(C-center,axis=1))*.8
print('Estimating silhouette volume from',len(records),'training images...',flush=True)
for n in (37,51):
    grid=np.linspace(-1,1,n)
    X=center+extent*np.stack(np.meshgrid(grid,grid,grid),axis=-1).reshape(-1,3)
    score=np.zeros(len(X),dtype=np.int32)
    for name,c,d,R,K,mask in records:
        h,w=mask.shape
        a,b,z=(K@R)@(X-c).T
        i=np.floor(a/np.maximum(z,1e-8)).astype(int)
        j=np.floor(b/np.maximum(z,1e-8)).astype(int)
        ok=(z>0)&(i>=0)&(i<w)&(j>=0)&(j<h)
        score[ok]+=mask[j[ok],i[ok]]
    hull=X[score>=.94*len(records)]
    if len(hull)<30: sys.exit('Inconsistent silhouettes. Check masks before training.')
    if np.abs(hull-center).max()>=.999*extent: sys.exit('Unbounded estimate. Inspect camera paths and masks.')
    center=(hull.max(0)+hull.min(0))/2
    extent=np.max(np.abs(hull-center))*1.23
radius=float(np.linalg.norm(hull-center,axis=1).max()*1.07)
dist=np.linalg.norm(C-center,axis=1)
if radius>=dist.min(): sys.exit('Camera inside estimated sphere. Check masks and poses.')
up=-np.mean([r[3][1] for r in records],axis=0)
pole=int(np.argmax(abs(up)))
axis=[i for i in range(3) if i!=pole]+[pole]
params=dict(scene=str(scene),center=center.tolist(),radius=radius,axis=axis)
print('Candidate:',params)
print('Radius / median camera distance:',round(radius/np.median(dist),3))
tiles=Image.new('RGB',(1440,3*302),'#101923')
stats=[]
for route,row in zip(['up','middle','down'],range(3)):
    group=[r for r in records if r[0].startswith(route+'_')]
    chosen=list(np.round(np.linspace(0,len(group)-1,3)).astype(int))
    for j,(name,c,d,R,K,mask) in enumerate(group):
        h,w=mask.shape
        q=R@(center-c)
        y,x=np.nonzero(mask)
        rays=np.linalg.solve(K,np.stack([x+.5,y+.5,np.ones(len(x))]))
        rays/=np.linalg.norm(rays,axis=0)
        coverage=np.mean(q@rays>=np.sqrt(q@q-radius**2))
        stats.append((name,float(coverage)))
        if j not in chosen: continue
        img=Image.open(scene/'images'/name).convert('RGB').resize((480,270))
        alpha=Image.fromarray(mask.astype('uint8')*70).resize(img.size)
        img.paste((0,255,162),(0,0,*img.size),alpha)
        draw=ImageDraw.Draw(img)
        L=np.linalg.norm(q)
        u=q/L
        t=np.cross(u,np.eye(3)[np.argmin(abs(u))]);t/=np.linalg.norm(t)
        a=np.linspace(0,2*np.pi,181)
        edge=u[:,None]*np.sqrt(1-(radius/L)**2)+(radius/L)*(t[:,None]*np.cos(a)+np.cross(u,t)[:,None]*np.sin(a))
        proj=K@edge
        xy=(proj[:2]/proj[2]*np.array([[480/w],[270/h]])).T
        draw.line([tuple(pt) for pt in xy],fill='#ffae29',width=3)
        pos=(chosen.index(j)*480,row*302)
        tiles.paste(img,pos)
        ImageDraw.Draw(tiles).text((pos[0]+10,pos[1]+277),f'{name}    mask coverage {coverage:.1%}',fill='white')
tiles.save(work/'scope-preview.jpg',quality=93)
(work/'coverage.csv').write_text('image,coverage\n'+''.join(f'{f},{s:.6f}\n' for f,s in stats))
print('Min / median projected mask coverage:',np.round(np.percentile([s for f,s in stats],[0,50])*100,2),'%')
print('Lowest coverage:',sorted(stats,key=lambda v:v[1])[:3])
(work/'scope.json').write_text(json.dumps(params,indent=2))
print('SCOPE_READY',work/'scope-preview.jpg')
