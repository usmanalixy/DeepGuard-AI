from pathlib import Path
import base64,io,json,threading
import numpy as np
import torch
from PIL import Image
import cv2
from .preprocess import read_image,read_video,read_audio
from .data import image_tensor
from .models import load_model
from .fusion import predict as fuse

def probability(logit,temp): return float(torch.sigmoid(torch.as_tensor(logit)/temp))
def verdict(p): return 'likely manipulated' if p>=.6 else 'likely genuine' if p<=.4 else 'uncertain'


def gradcam(model,x,rgb):
    activations=[]
    handle=model.backbone.features[-1].register_forward_hook(lambda m,i,o: activations.append(o))
    try:
        with torch.enable_grad():
            logit=model(x.detach().requires_grad_(True)); activation=activations[-1]; gradient=torch.autograd.grad(logit.sum(),activation)[0]
            heat=torch.relu((gradient.mean((2,3),keepdim=True)*activation).sum(1))[0].detach().cpu().numpy()
        heat=cv2.resize(heat,(rgb.shape[1],rgb.shape[0])); peak=float(heat.max())
        if peak<=1e-9: return None
        heat=(heat/peak*255).astype(np.uint8); color=cv2.cvtColor(cv2.applyColorMap(heat,cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB); overlay=cv2.addWeighted(rgb,.65,color,.35,0)
        buf=io.BytesIO(); Image.fromarray(overlay).save(buf,format='PNG'); return base64.b64encode(buf.getvalue()).decode()
    finally: handle.remove()

class Engine:
    def __init__(self,root='artifacts',device=None):
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu')); self.models={}; self.lock=threading.Lock()
        self.fusion=None
        fusion_path=Path(root)/'fusion.json'
        if fusion_path.is_file(): self.fusion=json.loads(fusion_path.read_text())
        for name in ('image','video','audio'):
            p=Path(root)/(name+'.pt')
            if p.is_file():
                model,ck=load_model(p,self.device)
                if ck['mode']!=name and (name, ck['mode'])!=('image','baseline'): raise ValueError(f'Wrong checkpoint at {p}')
                self.models[name]=(model,ck)
    def predict(self,path,kind):
        with self.lock:
            if kind=='image':
                rgb=read_image(path); x=image_tensor(rgb).unsqueeze(0).to(self.device); model,ck=self.models['image']
                with torch.no_grad(): p=probability(model(x)[0],ck['temperature'])
                cam=gradcam(model,x,rgb)
                return {'kind':kind,'score':p,'verdict':verdict(p),'components':{'image':p},'heatmap_png_base64':cam,'scope':'Largest detected frontal face; heatmap is model attention, not proof.'}
            if kind=='audio':
                x=torch.from_numpy(read_audio(path)).unsqueeze(0).to(self.device); model,ck=self.models['audio']
                with torch.no_grad(): p=probability(model(x)[0],ck['temperature'])
                return {'kind':kind,'score':p,'verdict':verdict(p),'components':{'audio':p},'scope':'First four seconds only; not a whole-recording guarantee.'}
            frames,times=read_video(path); x=torch.stack([image_tensor(im) for im in frames]).to(self.device)
            components={}; result={'kind':'video','sample_times':times,'scope':'12 sampled visual frames; embedded audio is not analysed. Largest face per frame; identity tracking not implemented.'}
            with torch.no_grad():
                if 'image' in self.models:
                    m,c=self.models['image']; z=torch.cat([m(chunk) for chunk in x.split(4)]); p=torch.sigmoid(z/c['temperature']).cpu().tolist(); result['frame_scores']=p; indices=np.linspace(0,len(z)-1,min(4,len(z)),dtype=int).tolist(); components['image']=probability(z[indices].mean(),c['temperature'])
                if 'video' in self.models:
                    m,c=self.models['video']; components['video']=probability(m(x.unsqueeze(0))[0],c['temperature'])
            # Prefer the verified spatial baseline when installed; retain the
            # temporal score as a diagnostic, not an unvalidated ensemble.
            spatial = self.models.get('image')
            primary = 'image' if spatial and spatial[1]['mode']=='baseline' else 'video' if 'video' in components else 'image'
            p=components[primary]
            if self.fusion is not None and {'video','image'}.issubset(components):
                p=fuse(components,self.fusion); components['fusion']=p; primary='fusion'
            if 'image' in self.models:
                m,_=self.models['image']; i=int(np.argmax(result['frame_scores'])); result['heatmap_png_base64']=gradcam(m,x[i:i+1],frames[i]); result['heatmap_time']=times[i]
            result.update(score=p,verdict=verdict(p),components=components,primary_component=primary); return result
