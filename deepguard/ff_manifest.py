"""Build manifest using official FaceForensics++ source-pair splits."""
import argparse,json
from pathlib import Path
from .data import write_manifest

def build(root, splits, compression='c23'):
    root=Path(root).resolve(); splits=Path(splits); rows=[]; ids={}
    for split in ('train','val','test'):
        pairs=json.loads((splits/f'{split}.json').read_text())
        for a,b in pairs:
            a,b=str(a),str(b); group='ffpp:'+':'.join(sorted([a,b]))
            for ident in (a,b):
                if ident in ids: raise ValueError(f'Unexpected repeated source ID {ident}; verify official splits')
                ids[ident]=(split,group)
                p=root/'original_sequences'/'youtube'/compression/'videos'/f'{ident}.mp4'
                if p.exists(): rows.append(dict(path=str(p),label='0',split=split,group=group,kind='video'))
    for method in ('Deepfakes','Face2Face','FaceSwap','NeuralTextures'):
        for p in sorted((root/'manipulated_sequences'/method/compression/'videos').glob('*.mp4')):
            parts=p.stem.split('_')
            if len(parts)!=2 or any(i not in ids for i in parts): raise ValueError(f'Unknown source pair: {p}')
            a,b=parts
            if ids[a]!=ids[b]: raise ValueError(f'Cross-split manipulation: {p}')
            split,group=ids[a]; rows.append(dict(path=str(p),label='1',split=split,group=group,kind='video'))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--splits',required=True); p.add_argument('--out',required=True); a=p.parse_args()
    rows=build(a.root,a.splits); write_manifest(a.out,rows); print('Manifest rows:',len(rows))
