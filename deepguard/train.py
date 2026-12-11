import argparse, json, random, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,average_precision_score
from .data import read_manifest,MediaDataset
from .models import build_model,load_model


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def aggregate(logits,labels,paths):
    groups=defaultdict(list); targets={}
    for z,y,p in zip(logits,labels,paths):
        groups[p].append(float(z)); targets[p]=int(y)
    return np.array([np.mean(v) for v in groups.values()]),np.array([targets[p] for p in groups]),list(groups)


def metrics(logits,labels,temperature=1.,threshold=.5):
    p=1/(1+np.exp(-np.clip(logits/temperature,-60,60))); pred=(p>=threshold).astype(int)
    return {'n':len(labels),'accuracy':float(accuracy_score(labels,pred)),'precision':float(precision_score(labels,pred,zero_division=0)),'recall':float(recall_score(labels,pred,zero_division=0)),'f1':float(f1_score(labels,pred,zero_division=0)),'roc_auc':float(roc_auc_score(labels,p)),'average_precision':float(average_precision_score(labels,p)),'brier':float(np.mean((p-labels)**2)),'confusion_matrix':confusion_matrix(labels,pred,labels=[0,1]).tolist()}


def calibrate(z,y):
    candidates=np.geomspace(.25,8,81)
    losses=[np.mean(np.logaddexp(0,z/t)-y*z/t) for t in candidates]
    return float(candidates[int(np.argmin(losses))])


def epoch(model,loader,device,lossfn,optimizer=None):
    model.train(optimizer is not None); total=0.; zs=[]; ys=[]; paths=[]
    with torch.set_grad_enabled(optimizer is not None):
        for x,y,p in loader:
            x=x.to(device); y=y.to(device)
            if optimizer: optimizer.zero_grad(set_to_none=True)
            z=model(x); loss=lossfn(z,y)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss; inspect inputs and lower learning rate')
            if optimizer:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); optimizer.step()
            total+=float(loss.detach())*len(y); zs.extend(z.detach().cpu().tolist()); ys.extend(y.cpu().tolist()); paths.extend(p)
    z,y,p=aggregate(zs,ys,paths)
    return total/len(loader.dataset),z,y,p


def train(a):
    seed_all(a.seed); device=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'); print('Device:',device)
    rows=read_manifest(a.manifest); tr=MediaDataset(rows,a.mode,'train'); va=MediaDataset(rows,a.mode,'val')
    train_dl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.workers,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(a.seed))
    val_dl=DataLoader(va,batch_size=a.batch,num_workers=a.workers)
    image=None
    if a.mode=='video':
        if not a.image_checkpoint: raise ValueError('Video requires a trained --image-checkpoint')
        image,ck=load_model(a.image_checkpoint,device)
        if ck['mode']!='image': raise ValueError('Expected hybrid image checkpoint')
    model=build_model(a.mode,not a.no_pretrained,image).to(device)
    pos=sum(int(r['label']) for r,_ in tr.samples); weight=(len(tr)-pos)/pos
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device)); opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=a.lr,weight_decay=1e-4)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); best=-math.inf; stale=0; history=[]
    for i in range(a.epochs):
        loss,*_=epoch(model,train_dl,device,lossfn,opt)
        vl,z,y,_=epoch(model,val_dl,device,lossfn); m=metrics(z,y); entry={'epoch':i+1,'train_loss':loss,'val_loss':vl,**m}; history.append(entry); print(json.dumps(entry),flush=True)
        if m['roc_auc']>best+1e-6:
            best=m['roc_auc']; stale=0; t=calibrate(z,y)
            ck={'mode':a.mode,'state':model.state_dict(),'temperature':t,'threshold':.5,'epoch':i+1,'val_metrics':metrics(z,y,t),'seed':a.seed}
            tmp=out.with_suffix('.tmp'); torch.save(ck,tmp); tmp.replace(out)
        else:
            stale+=1
            if stale>=a.patience: break
        out.with_suffix('.history.json').write_text(json.dumps(history,indent=2))
    out.with_suffix('.history.json').write_text(json.dumps(history,indent=2)); print('Saved best:',out)


def evaluate(a):
    device=torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'); model,ck=load_model(a.checkpoint,device)
    ds=MediaDataset(read_manifest(a.manifest),ck['mode'],a.split); dl=DataLoader(ds,batch_size=a.batch,num_workers=a.workers)
    _,z,y,paths=epoch(model,dl,device,nn.BCEWithLogitsLoss()); result=metrics(z,y,ck['temperature'],ck['threshold']); print(json.dumps(result,indent=2))
    if a.out:
        p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(result,indent=2)); p.with_suffix('.predictions.json').write_text(json.dumps([{'path':p,'label':int(yy),'logit':float(zz),'probability':float(1/(1+np.exp(-np.clip(zz/ck['temperature'],-60,60))))} for p,yy,zz in zip(paths,y,z)],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); subs=p.add_subparsers(dest='command',required=True)
    t=subs.add_parser('fit'); e=subs.add_parser('evaluate')
    for s in (t,e):
        s.add_argument('--manifest',required=True); s.add_argument('--batch',type=int,default=4); s.add_argument('--workers',type=int,default=0); s.add_argument('--cpu',action='store_true')
    t.add_argument('--mode',choices=['baseline','image','video','audio'],required=True); t.add_argument('--out',required=True); t.add_argument('--image-checkpoint'); t.add_argument('--epochs',type=int,default=15); t.add_argument('--lr',type=float,default=1e-4); t.add_argument('--patience',type=int,default=4); t.add_argument('--seed',type=int,default=42); t.add_argument('--no-pretrained',action='store_true')
    e.add_argument('--checkpoint',required=True); e.add_argument('--split',choices=['val','test'],default='test'); e.add_argument('--out')
    a=p.parse_args(); train(a) if a.command=='fit' else evaluate(a)
