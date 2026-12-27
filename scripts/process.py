import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from PIL import Image,ImageDraw,ImageFont,ImageFilter
import numpy as np,math,json,subprocess,sys,functools
from pathlib import Path
import argparse
cli = argparse.ArgumentParser(description="Rebuild the 25-second Showcase workflow video.")
cli.add_argument("scene", type=Path, help="Undistorted scene")
cli.add_argument("run", type=Path, help="RT training output")
cli.add_argument("middle", type=Path, help="The original middle.mp4")
cli.add_argument("tour", type=Path, help="Composite.mp4")
cli.add_argument("output", type=Path, help="New directory for the video and contact sheet")
cli.add_argument("--preview", action="store_true", help="Only write one still for each stage")
opt = cli.parse_args()
scene = opt.scene
D = opt.output
D.mkdir(exist_ok=False, parents=True)
W,H=1920,1080
dark=(10,18,24);mint=(110,242,211);white=(249,251,252)
colors=[(255,169,95),(81,212,255),mint]
cams=sorted(json.loads((opt.run/'cameras.json').read_text()),key=lambda v:v['img_name'])
C=np.array([v['position'] for v in cams]);R=np.array([v['rotation'] for v in cams])
def unit(a):return a/np.linalg.norm(a)
with (scene/'sparse/0/points3D.ply').open('rb') as f:
 for line in f:
  if line.strip() == b'end_header': break
 else: raise ValueError("Invalid PLY header")
 cloud=np.fromfile(f,dtype='3f4,3f4,3u1')
P=cloud['f0'];rgb=cloud['f2']
u=unit(C[134:].mean(0)-C[:71].mean(0))
f=R[:,:,2].mean(0);r=unit(np.cross(f,u));f=unit(np.cross(u,r))
import ast
cfg = ast.parse((opt.run/'cfg_args').read_text().strip(), mode='eval').body
center = np.array(next(ast.literal_eval(v.value) for v in cfg.keywords if v.arg == 'env_scope_center'), dtype=float)
if len(cams) != 200: raise ValueError('Expected 200 cameras')
@functools.lru_cache(None)
def font(n,b=True):
 name = ("segoeuib.ttf" if b else "segoeui.ttf") if os.name == "nt" else ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf")
 return ImageFont.truetype(name,n)
def text(d,x,y,s,n,col=white,b=True,anchor='lm'):d.text((x,y),s,font=font(n,b),fill=col,anchor=anchor)
def ease(x):
 x=max(0,min(1,x));return x*x*(3-2*x)
def cloudview(t):
 im=Image.new('RGB',(W,H),dark)
 ang=math.radians(-52+110*(.75*t+.25*ease(t)))
 right=r*math.cos(ang)+f*math.sin(ang);front=f*math.cos(ang)-r*math.sin(ang)
 el=math.radians(18+13*math.sin(math.pi*t));top=u*math.cos(el)+front*math.sin(el)
 forward=front*math.cos(el)-u*math.sin(el)
 def project(q):
  v=(q-center)@np.stack([right,-top,forward],1)
  return [1010,336]+v[:,:2]*1530/np.maximum(3,18+v[:,2:3])
 xy=project(P).astype(int)
 dist=np.linalg.norm(P-center,axis=1)
 sel=(dist<7.3)&(xy[:,0]>3)&(xy[:,0]<W-4)&(xy[:,1]>3)&(xy[:,1]<H-4)
 x,y=xy[sel].T
 color=np.clip(rgb[sel]*1.15+12,0,255)*np.clip(1.5-dist[sel,None]*.18,.25,1)
 a=np.array(im)
 for dx,dy in [(0,0),(1,0),(0,1),(1,1),(-1,0),(0,-1)]:a[y+dy,x+dx]=color
 im=Image.fromarray(a);d=ImageDraw.Draw(im)
 for j,ids in enumerate([range(134,200),range(71,134),range(71)]):
  pt=project(C[list(ids)]);col=colors[j]
  d.line([tuple(z) for z in pt],col,3)
  for i in list(ids)[::5]:
   corners=np.array([[-.15,-.085,.23],[.15,-.085,.23],[.15,.085,.23],[-.15,.085,.23]])
   q=project(C[i]+corners@R[i].T)
   d.line([tuple(z) for z in q[[0,1,2,3,0]]],col,2)
   for z in q:d.line([tuple(project(C[i:i+1])[0]),tuple(z)],col,1)
  z=pt[round(t*(len(pt)-1))]
  d.ellipse((z[0]-8,z[1]-8,z[0]+8,z[1]+8),col,white,2)
  d.ellipse((86,177+46*j,100,191+46*j),col)
  text(d,117,182+46*j,['High   66','Middle   63','Low   71'][j],26)
 return im
def grid():
 a=Image.new('RGB',(3840,2160),dark)
 for i,v in enumerate(cams):
  im=Image.open((scene/'images')/(v['img_name']+'.jpg'));im.draft('RGB',(236,131));im=im.resize((236,131))
  a.paste(im,(240*(i%16)+2+(960 if i>=192 else 0),135*(i//16)+2))
 a.save(D/'grid2.jpg',quality=96)
 return a
def montage(t):
 global wall
 if wall is None:wall=Image.open(D/'grid2.jpg') if (D/'grid2.jpg').exists() else grid()
 k=.0625**(1-ease(t*1.28))
 w=3840*k;h=2160*k;x=(3840-w)*(9/15);y=(2160-h)*(6/15)
 return wall.resize((W,H),Image.Resampling.BILINEAR,(x,y,min(3840,x+w),min(2160,y+h)))
wall=None
@functools.lru_cache(2)
def masked(i):
 name='middle_%04d'%i
 im=Image.open(scene/'images'/(name+'.jpg')).resize((W,H),Image.Resampling.BILINEAR)
 m=Image.open(scene/'transparent_masks'/(name+'.png')).resize((W,H),Image.Resampling.NEAREST)
 overlay=Image.blend(im,Image.new('RGB',im.size,(15,225,187)),.36)
 border=m.filter(ImageFilter.MaxFilter(7))
 result=im.copy();result.paste(mint,(0,0,W,H),border);result.paste(overlay,(0,0),m)
 return im,result
def seg(t):
 i=round(8+47*ease((t-.12)/.94))
 im,res=masked(i)
 if t>.23:return res.copy()
 x=int(W*ease(t/.23));a=im.copy();a.paste(res.crop((0,0,x,H)));ImageDraw.Draw(a).line((x,0,x,H),mint,4);return a
starts=[0,120,240,390,540,750]
titles=['On-site capture','Frame extraction','Camera tracking & sparse points','Glass segmentation','Novel-view rendering']
sub=['Three 4K videos at different heights','3 frames per second   /   200 images',f'COLMAP   /   200 views registered   /   {len(P):,} sparse points' ,'SAM 2   /   9 annotated frames   /   200 masks','RT-Splatting   /   175 training views   /   25 test views   /   61,000 iterations']
gradient=Image.fromarray(np.uint8(np.clip((np.arange(H)-702)/350,0,1)**.93*240).reshape(H,1)).resize((W,H))
shadow=Image.new('RGB',(W,H),(4,12,18))
def label(im,j,t):
 im.paste(shadow,(0,0),gradient)
 d=ImageDraw.Draw(im,'RGBA')
 d.rounded_rectangle((76,57,600,117),radius=12,fill=(7,16,22,228))
 text(d,99,85,'TONGJI UNIVERSITY',24,mint)
 text(d,357,85,'GLASS SHOWCASE',23)
 y=int(16*(1-ease(t*8)))
 d.rounded_rectangle((80,806+y,183,851+y),radius=8,fill=mint)
 text(d,131,827+y,f'0{j+1} / 05',22,dark,True,'mm')
 text(d,76,901+y,titles[j],68)
 text(d,81,974+y,sub[j],33,(224,233,239),False)
 for k in range(5):
  x=80+k*354;d.rectangle((x,1030,x+342,1035),(116,135,147,190))
  if k<=j:d.rectangle((x,1030,x+342*(1 if k<j else t),1035),mint)
 return im
def video(file,ss,n):
 p=subprocess.Popen(['ffmpeg','-v','error','-threads','3','-ss',str(ss),'-i',file,'-vf','fps=30,scale=1920:1080','-frames:v',str(n),'-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
 for i in range(n):yield Image.frombytes('RGB',(W,H),p.stdout.read(W*H*3))
 if p.wait():raise RuntimeError(file)
def main(test):
 if not test:
  out=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate','30','-i','-','-c:v','libx264','-preset','veryfast','-threads','5','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(D/'Showcase-Process.mp4')],stdin=subprocess.PIPE)
 for j in range(5):
  n=starts[j+1]-starts[j];print(j,flush=True)
  if j in (0,4):stream=video(str(opt.middle) if not j else str(opt.tour),7 if not j else .5,1 if test else n)
  for i in ([n//2] if test else range(n)):
   t=i/(n-1)
   im=next(stream) if j in (0,4) else [None,montage,cloudview,seg][j](t)
   im=label(im,j,t)
   if test:im.resize((640,360)).save(D/f'{j}.jpg',quality=91)
   else:out.stdin.write(im.tobytes())
  if j in (0,4): next(stream, None)
 if not test:
  out.stdin.close();assert out.wait()==0
if __name__=='__main__':main(opt.preview)
