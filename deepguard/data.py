import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

FIELDS=['path','label','split','group','kind']
MEAN=torch.tensor([.485,.456,.406]).view(3,1,1)
STD=torch.tensor([.229,.224,.225]).view(3,1,1)

def image_tensor(rgb):
    return (torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float()/255-MEAN)/STD

def read_manifest(path):
    path=Path(path).resolve()
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []): raise ValueError(f'CSV requires {FIELDS}')
        rows=[]; groups={}; paths=set()
        for r in reader:
            r={k:r[k].strip() for k in FIELDS}
            if not r['group'] or r['label'] not in ('0','1') or r['split'] not in ('train','val','test') or r['kind'] not in ('image','video','audio'): raise ValueError(f'Invalid row: {r}')
            src=(path.parent/r['path']).resolve() if not Path(r['path']).is_absolute() else Path(r['path']).resolve()
            if not src.is_file(): raise FileNotFoundError(src)
            if src in paths: raise ValueError(f'Duplicate path: {src}')
            paths.add(src)
            if r['group'] in groups and groups[r['group']]!=r['split']: raise ValueError(f'Group leakage: {r["group"]}')
            groups[r['group']]=r['split']; r['path']=str(src); rows.append(r)
        if not rows: raise ValueError('Empty manifest')
        return rows

def write_manifest(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows)

class MediaDataset(Dataset):
    def __init__(self, rows, mode, split):
        self.mode=mode; self.samples=[]
        kinds={'image':('image','video'),'baseline':('image','video'),'video':('video',),'audio':('audio',)}[mode]
        for r in rows:
            if r['split']!=split or r['kind'] not in kinds: continue
            if mode in ('image','baseline'):
                with np.load(r['path'],allow_pickle=False) as z: n=len(z['x'])
                # Use a few frames per source to reduce correlation and disk reads.
                self.samples.extend((r,int(i)) for i in np.linspace(0,n-1,min(4,n),dtype=int))
            else: self.samples.append((r,None))
        labels={r['label'] for r,_ in self.samples}
        if labels!={'0','1'}: raise ValueError(f'{mode}/{split} needs both classes, got {labels}')
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        r,idx=self.samples[i]
        with np.load(r['path'],allow_pickle=False) as z: arr=z['x']
        if idx is not None: x=image_tensor(arr[idx])
        elif self.mode=='video': x=torch.stack([image_tensor(im) for im in arr])
        else: x=torch.from_numpy(arr).float()
        return x,torch.tensor(float(r['label'])),r['path']
