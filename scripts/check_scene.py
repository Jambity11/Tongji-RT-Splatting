"""CPU-only validation of an RT-Splatting COLMAP scene. Requires numpy and Pillow."""
from pathlib import Path
import argparse
import sys
import csv
import struct
from PIL import Image
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'work/official/scene'))
import colmap_loader as colmap

def check(scene, report=None):
    sparse = scene / 'sparse/0'
    if all((sparse / f'{key}.bin').is_file() for key in ('cameras', 'images')):
        cams = colmap.read_intrinsics_binary(sparse / 'cameras.bin')
        views = colmap.read_extrinsics_binary(sparse / 'images.bin')
    else:
        cams = colmap.read_intrinsics_text(sparse / 'cameras.txt')
        views = colmap.read_extrinsics_text(sparse / 'images.txt')
    if len(views) < 2:
        raise ValueError('At least two registered views required')
    if (sparse / 'points3D.bin').is_file():
        with (sparse / 'points3D.bin').open('rb') as file:
            points, = struct.unpack('<Q', file.read(8))
        if not points:
            raise ValueError('No sparse points')
    elif any((sparse / f'points3D.{ext}').is_file() for ext in ['txt','ply']):
        points = 'text/PLY'
    else:
        raise ValueError('Missing sparse points')
    records = []
    names = set()
    for i, view in enumerate(sorted(views.values(), key=lambda v: Path(v.name).name.split('.')[0])):
        cam = cams[view.camera_id]
        if cam.model not in ('PINHOLE','SIMPLE_PINHOLE'):
            raise ValueError(f'{cam.model}: export undistorted images and poses with COLMAP first')
        name = Path(view.name).name
        if Path(name).stem in names:
            raise ValueError('Duplicate mask name: '+name)
        names.add(Path(name).stem)
        with Image.open(scene/'images'/name) as im:
            size = im.size
            im.verify()
        if size != (cam.width, cam.height):
            raise ValueError('COLMAP image size mismatch: '+name)
        with Image.open(scene/'transparent_masks'/(Path(name).stem+'.png')) as mask:
            if len(mask.getbands()) != 1:
                raise ValueError('Use a single-channel mask: '+name)
            fraction = float(np.mean(np.asarray(mask)>0))
            shape = mask.size
        records.append([name,'test' if i%8 == 0 else 'train',*size,*shape,round(fraction,5)])
    test = sum(row[1]=='test' for row in records)
    print(f'{scene.name}: {len(records)} registered, {len(records)-test} train, {test} test, {points} sparse points')
    print('Image/mask sizes:', sorted(set(tuple(row[2:6]) for row in records)))
    print('Nonzero mask fractions, min/median/max:', np.quantile([r[-1] for r in records],[0,.5,1]))
    if any(r[-1] in [0,1] for r in records):
        print('Review empty or full masks before training.')
    if report:
        with report.open('w',encoding='utf-8-sig',newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['name','split','width','height','mask_width','mask_height','mask_fraction'])
            writer.writerows(records)
    return records

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('--csv',type=Path)
    args = parser.parse_args()
    check(args.scene,args.csv)
