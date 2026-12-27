"""Run on server in dedicated SAM 2 environment. Keep draft results separate."""
import sys,json,os,time,struct,shutil,csv,re
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent/'work/Showcase'
seeds=json.loads((here/'seeds.json').read_text())
tracks=['middle','up','down']
def polygon(points):
    canvas=Image.new('L',(1920,1080))
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in points],fill=255)
    return np.asarray(canvas)>0

def track():
    sys.path.insert(0, str(root.parent / 'sam2-src'))
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable in SAM venv')
    source=root/'input'
    if len(list(source.glob('*.jpg')))!=200: raise ValueError('Need the original 200 input frames')
    dest=root/time.strftime('tracking-%Y%m%d-%H%M%S')
    dest.mkdir()
    print('Tracking folder:',dest)
    shutil.copy(here/'seeds.json',dest)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        model=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_s.yaml',str(root.parent/'cache/sam2.1_hiera_small.pt'),hydra_overrides_extra=['++model.fill_hole_area=0'])
        for route in tracks:
            files=sorted(source.glob(route+'_*.jpg'))
            folder=dest/route
            folder.mkdir()
            for i,f in enumerate(files): (folder/f'{i:05d}.jpg').symlink_to(f)
            state=model.init_state(video_path=str(folder),offload_video_to_cpu=True)
            keys=[i for i,f in enumerate(files) if f.stem in seeds]
            if not keys: raise ValueError(route)
            for i in keys:
                model.add_new_mask(state,i,1,polygon(seeds[files[i].stem]))
            pivot=keys[len(keys)//2]
            for rev in [False,True]:
                for i,ids,logits in model.propagate_in_video(state,start_frame_idx=pivot,reverse=rev):
                    stem=files[i].stem
                    a=polygon(seeds[stem]) if stem in seeds else (logits[0,0]>0).cpu().numpy()
                    Image.fromarray(a.astype('uint8')*255).save(dest/(stem+'.png'))
            del state
            torch.cuda.empty_cache()
            print(route,'done',len(files))
    assert len(list(dest.glob('*.png')))==200
    (dest/'DONE').touch()
    print('TRACKING_OK',dest)

def camera(path):
    with path.open('rb') as f:
        count,cid,model,w,h=struct.unpack('<QiiQQ',f.read(32))
        if count!=1 or model not in [0,1,2]: raise ValueError(f'Unexpected camera model in {path}')
        params=struct.unpack('<3d' if model==0 else '<4d',f.read(24 if model==0 else 32))
        return model,w,h,params

def mapping(src,dst):
    m,w,h,(f,cx,cy,k)=camera(src)
    n,W,H,p=camera(dst)
    if m!=2 or n not in (0,1) or (w,h)!=(1920,1080): raise ValueError('Check COLMAP camera models')
    fx,fy,x0,y0=p if n==1 else (p[0],*p)
    x=(np.arange(W)[None,:]+.5-x0)/fx
    y=(np.arange(H)[:,None]+.5-y0)/fy
    scale=f*(1+k*(x*x+y*y))
    u=np.floor(x*scale+cx).astype(int)
    v=np.floor(y*scale+cy).astype(int)
    return v.clip(0,h-1),u.clip(0,w-1),(u>=0)&(v>=0)&(u<w)&(v<h)

def choose(work):
    if work: return Path(work).resolve()
    valid=[d for d in root.glob('sfm-*') if (d/'summary.txt').exists() and (d/'scene/sparse/0/cameras.bin').exists()]
    if len(valid)!=1: raise ValueError('Specify exactly one completed sfm folder as the second argument: '+str(valid))
    return valid[0]

def choose_tracking():
    completed = [p.parent for p in root.glob('tracking-*/DONE')]
    if len(completed) != 1:
        raise ValueError('Specify review SFM_DIR TRACKING_DIR')
    return completed[0]

def review(work):
    d=choose(work)
    idx=re.search(r'Best model (\d+)',(d/'summary.txt').read_text())[1]
    v,u,inside=mapping(d/f'models/{idx}/cameras.bin',d/'scene/sparse/0/cameras.bin')
    src=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else choose_tracking()
    if not (src/'DONE').is_file(): raise ValueError('Tracking incomplete')
    out=d/('review-'+src.name)
    masks=out/'transparent_masks'
    masks.mkdir(parents=True,exist_ok=True)
    print('Source:',src,'Review:',out)
    rows=[]
    for route in tracks:
        frames=sorted((d/'scene/images').glob(route+'_*.jpg'))
        prev=None
        for i,img in enumerate(frames):
            name=img.stem
            if i%16==0: sheet=Image.new('RGB',(1600,1000),'#18222e')
            a=(np.asarray(Image.open(src/(name+'.png')))[v,u]>0)&inside
            mask=Image.fromarray(a.astype('uint8')*255)
            pic=Image.open(img).convert('RGB')
            if pic.size!=mask.size: raise ValueError(name)
            mask.save(masks/(name+'.png'))
            area=a.mean()
            flag='CHECK' if area<.025 or area>.85 or (prev is not None and abs(area-prev)>.06) else ''
            rows.append((name,round(area,5),flag))
            prev=area
            pic=pic.resize((400,225))
            tint=Image.blend(pic,Image.new('RGB',pic.size,'#00ffbd'),.38)
            x=i%4*400
            y=(i%16)//4*250
            sheet.paste(Image.composite(tint,pic,mask.resize(pic.size)),(x,y))
            ImageDraw.Draw(sheet).text((x+8,y+228),f'{name}   {area:.1%}   {flag}',fill='orange' if flag else 'white')
            if i%16==15 or i==len(frames)-1: sheet.save(out/f'{route}-{i//16:02d}.jpg',quality=92)
    if not rows: raise ValueError('Missing scene/images/*.jpg')
    with (out/'coverage.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['frame','fraction','flag']);wr.writerows(rows)
    print('REVIEW_READY',len(rows),'masks;',sum(bool(r[2]) for r in rows),'area warnings. Review ALL sheets:',out)

if __name__=='__main__':
    if sys.argv[1:] == ['track']: track()
    elif sys.argv[1:2]==['review']: review(sys.argv[2] if len(sys.argv)>2 else None)
    else: raise SystemExit('Use track or review [sfm-directory] [tracking-directory]')
