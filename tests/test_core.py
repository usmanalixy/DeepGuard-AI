import csv
import numpy as np
import pytest
import torch
from deepguard.data import image_tensor,read_manifest,write_manifest
from deepguard.models import build_model
from deepguard.preprocess import face_crop,MediaError
from deepguard.inference import verdict,probability,Engine
from deepguard.train import aggregate,calibrate,metrics

def test_tensor():
    x=image_tensor(np.zeros((224,224,3),dtype=np.uint8)); assert x.shape==(3,224,224); assert torch.isfinite(x).all()
def test_no_face():
    with pytest.raises(MediaError): face_crop(np.zeros((224,224,3),dtype=np.uint8))
def test_group_leak(tmp_path):
    for f in ('a.mp4','b.mp4'): (tmp_path/f).touch()
    p=tmp_path/'m.csv'; write_manifest(p,[dict(path='a.mp4',label='0',split='train',group='g',kind='video'),dict(path='b.mp4',label='1',split='test',group='g',kind='video')])
    with pytest.raises(ValueError,match='leakage'): read_manifest(p)
def test_metrics():
    z,y,_=aggregate([-2,-4,3],[0,0,1],['a','a','b']); assert len(z)==2; assert metrics(z,y)['roc_auc']==1.; assert calibrate(z,y)>0
    assert verdict(.5)=='uncertain'; assert probability(0,1)==.5
@pytest.mark.parametrize('mode,shape',[('baseline',(1,3,224,224)),('image',(1,3,224,224)),('video',(1,2,3,224,224)),('audio',(1,1,64,401))])
def test_model_shape(mode,shape):
    torch.set_num_threads(2); m=build_model(mode).eval()
    with torch.no_grad(): z=m(torch.zeros(shape))
    assert z.shape==(1,) and torch.isfinite(z).all()
def test_api_no_weights(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from deepguard.api import app
    monkeypatch.setenv('MODEL_DIR',str(tmp_path))
    with TestClient(app) as c:
        assert c.get('/health').json()['models']==[]
        assert c.post('/predict',files={'file':('a.jpg',b'x')}).status_code==503
        assert c.post('/predict',files={'file':('a.exe',b'x')}).status_code==415
def test_gradcam():
    from deepguard.inference import gradcam
    m=build_model('image').eval(); rgb=np.full((224,224,3),128,dtype=np.uint8); out=gradcam(m,image_tensor(rgb).unsqueeze(0),rgb)
    assert out is None or isinstance(out,str)
def test_audio_features(tmp_path):
    import soundfile as sf
    from deepguard.preprocess import read_audio
    p=tmp_path/'sample.wav'; sf.write(p,np.sin(np.arange(16000)*2*np.pi*220/16000).astype('float32')*.1,16000)
    arr=read_audio(p); assert arr.shape==(1,64,401) and np.isfinite(arr).all()
