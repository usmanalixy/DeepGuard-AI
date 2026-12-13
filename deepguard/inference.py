from pathlib import Path
import base64,hashlib,io,json,math,threading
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


VIDEO_SCORE_LABELS = {
    "video": "Temporal GRU model score",
    "image": "Spatial model score (GRU unavailable)",
    "fusion": "Combined visual model score",
}
SPATIAL_HEATMAP_NOTE = "This heatmap explains the spatial model on one frame, not the temporal GRU or combined video score."

PHOTO_LIMITATION = 'This check cannot tell whether the entire photo was AI-generated.'


def photo_verdict(score):
    if score >= .6:
        return 'Possible face swap'
    if score <= .4:
        return 'No strong face-swap signal detected'
    return 'Uncertain face-swap result'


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
        self.fusion=None; self.visual_policy=None
        fusion_path=Path(root)/'fusion.json'
        if fusion_path.is_file(): self.fusion=json.loads(fusion_path.read_text())
        for name in ('image','video','audio'):
            p=Path(root)/(name+'.pt')
            if p.is_file():
                model,ck=load_model(p,self.device)
                if ck['mode']!=name and (name, ck['mode'])!=('image','baseline'): raise ValueError(f'Wrong checkpoint at {p}')
                self.models[name]=(model,ck)
        policy_path=Path(root)/'visual_policy.json'
        if policy_path.is_file():
            image=self.models.get('image')
            if not image or image[1]['mode']!='baseline':
                raise ValueError('Visual policy needs the matching baseline image.pt')
            saved=json.loads(policy_path.read_text())
            policy=saved['policy']
            with (Path(root)/'image.pt').open('rb') as f:
                checksum=hashlib.file_digest(f,'sha256').hexdigest()
            if saved['checkpoint_sha256']!=checksum:
                raise ValueError('Visual policy does not match image.pt')
            if (policy['frame_count'] not in (4,12)
                or not math.isfinite(policy['temperature']) or policy['temperature']<=0
                or not math.isfinite(policy['logit_boundary'])):
                raise ValueError('Invalid visual policy parameters')
            self.visual_policy=policy
    def predict(self,path,kind):
        with self.lock:
            if kind=='image':
                rgb=read_image(path); x=image_tensor(rgb).unsqueeze(0).to(self.device); model,ck=self.models['image']
                with torch.no_grad(): p=probability(model(x)[0],ck['temperature'])
                cam=gradcam(model,x,rgb)
                return {'kind':kind,'score':p,'verdict':photo_verdict(p),'score_label':'Face-swap model score','limitation':PHOTO_LIMITATION,'components':{'image':p},'heatmap_png_base64':cam,'scope':'Largest detected frontal face only; heatmap is model attention, not proof.'}
            if kind=='audio':
                x=torch.from_numpy(read_audio(path)).unsqueeze(0).to(self.device); model,ck=self.models['audio']
                with torch.no_grad(): p=probability(model(x)[0],ck['temperature'])
                return {'kind':kind,'score':p,'verdict':verdict(p),'components':{'audio':p},'scope':'First four seconds only; not a whole-recording guarantee.'}
            frames,times=read_video(path); x=torch.stack([image_tensor(im) for im in frames]).to(self.device)
            components={}; result={'kind':'video','sample_times':times,'scope':'12 sampled visual frames; embedded audio is not analysed. Largest face per frame; identity tracking not implemented.'}
            with torch.no_grad():
                if 'image' in self.models:
                    m,c=self.models['image']; z=torch.cat([m(chunk) for chunk in x.split(4)])
                    policy=self.visual_policy or dict(frame_count=4,temperature=c['temperature'],logit_boundary=0)
                    count=policy['frame_count']; temperature=policy['temperature']; boundary=policy['logit_boundary']
                    indices=np.linspace(0,len(z)-1,min(count,len(z)),dtype=int).tolist()
                    result['frame_scores']=torch.sigmoid(z/temperature).cpu().tolist()
                    result['aggregation_frames']=len(indices)
                    components['image']=probability(z[indices].mean()-boundary,temperature)
                if 'video' in self.models:
                    m,c=self.models['video']; components['video']=probability(m(x.unsqueeze(0))[0],c['temperature'])
            # Follow the guide: GRU first, spatial only when GRU is unavailable.
            # An explicitly installed fusion configuration can override this.
            primary = 'video' if 'video' in components else 'image'
            p=components[primary]
            if self.fusion is not None and {'video','image'}.issubset(components):
                p=fuse(components,self.fusion); components['fusion']=p; primary='fusion'
            if 'image' in self.models:
                m,_=self.models['image']; i=int(np.argmax(result['frame_scores'])); result['heatmap_png_base64']=gradcam(m,x[i:i+1],frames[i]); result['heatmap_time']=times[i]
            if result.get('heatmap_png_base64'):
                result['heatmap_component']='image'
                result['heatmap_note']=SPATIAL_HEATMAP_NOTE
            result.update(score=p,verdict=verdict(p),components=components,primary_component=primary,
                          score_label=VIDEO_SCORE_LABELS[primary],
                          limitation='This model score is not proof that the video is authentic or manipulated.')
            return result
