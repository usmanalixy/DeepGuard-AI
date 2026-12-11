import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class ImageDetector(nn.Module):
    def __init__(self,pretrained=False,frequency=True):
        super().__init__(); self.frequency=frequency
        self.backbone=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        self.backbone.classifier=nn.Identity()
        if frequency:
            self.freq=nn.Sequential(nn.Conv2d(1,16,5,stride=2,padding=2),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.dim=1280+(32 if frequency else 0)
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(self.dim,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1)); self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def embed(self,x):
        spatial=self.backbone(x)
        if not self.frequency: return spatial
        rgb=x*self.std+self.mean; gray=rgb.mean(1,keepdim=True)
        fft=torch.log1p(torch.fft.fftshift(torch.fft.fft2(gray.float()),dim=(-2,-1)).abs())
        fft=(fft-fft.mean((-2,-1),keepdim=True))/(fft.std((-2,-1),keepdim=True)+1e-6)
        return torch.cat([spatial,self.freq(fft)],dim=1)
    def forward(self,x): return self.head(self.embed(x)).squeeze(-1)

class VideoDetector(nn.Module):
    def __init__(self,image=None):
        super().__init__(); self.encoder=image if image is not None else ImageDetector()
        self.encoder.requires_grad_(False); self.encoder.eval()
        self.gru=nn.GRU(self.encoder.dim,128,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(128,1))
    def train(self,mode=True):
        super().train(mode); self.encoder.eval(); return self
    def forward(self,x):
        b,t,c,h,w=x.shape
        with torch.no_grad():
            feat=torch.cat([self.encoder.embed(chunk) for chunk in x.reshape(b*t,c,h,w).split(8)],dim=0).reshape(b,t,-1)
        _,hidden=self.gru(feat); return self.head(hidden[-1]).squeeze(-1)

class AudioDetector(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def build_model(mode,pretrained=False,image=None):
    if mode=='baseline': return ImageDetector(pretrained,False)
    if mode=='image': return ImageDetector(pretrained,True)
    if mode=='video': return VideoDetector(image)
    if mode=='audio': return AudioDetector()
    raise ValueError('Unknown model mode')

def load_model(path,device):
    ck=torch.load(path,map_location=device,weights_only=True)
    model=build_model(ck['mode']); model.load_state_dict(ck['state']); model.to(device).eval()
    return model,ck
