from pathlib import Path
import argparse, csv, json, hashlib
import cv2
import numpy as np
from PIL import Image, ImageOps

SIZE = 224
FRAMES = 12
MAX_PIXELS = 20_000_000
MAX_VIDEO_SECONDS = 120
AUDIO_SECONDS = 4
SR = 16000

class MediaError(ValueError):
    pass

class NoFaceError(MediaError):
    """No sufficiently clear frontal face was detected."""

def face_crop(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0]*rgb.shape[1] > MAX_PIXELS:
        raise MediaError('Invalid or oversized image')
    # A separate detector per call avoids unsafe concurrent shared state.
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    if cascade.empty():
        raise RuntimeError('OpenCV cascade unavailable')
    h,w = rgb.shape[:2]
    scale = min(1., 960/max(h,w))
    small = cv2.resize(rgb, (max(1,int(w*scale)), max(1,int(h*scale))))
    gray = cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(35,35))
    if len(boxes)==0:
        raise NoFaceError('No sufficiently clear frontal face detected')
    x,y,bw,bh = max(boxes, key=lambda b:b[2]*b[3])
    x,y,bw,bh = [int(v/scale) for v in (x,y,bw,bh)]
    p=int(.15*max(bw,bh)); crop=rgb[max(0,y-p):min(h,y+bh+p),max(0,x-p):min(w,x+bw+p)]
    return cv2.resize(crop,(SIZE,SIZE),interpolation=cv2.INTER_AREA if max(crop.shape[:2])>SIZE else cv2.INTER_LINEAR)

def read_image(path):
    try:
        with Image.open(path) as im:
            if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>MAX_PIXELS or getattr(im,'n_frames',1)>1:
                raise MediaError('Unsupported, animated or oversized image')
            im=ImageOps.exif_transpose(im).convert('RGB')
            return face_crop(np.array(im))
    except (OSError, Image.DecompressionBombError) as exc:
        raise MediaError('Invalid image') from exc

def read_video(path):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened(): raise MediaError('Video cannot be opened')
        total_f=cap.get(cv2.CAP_PROP_FRAME_COUNT); fps=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(total_f) or not np.isfinite(fps) or fps<=0 or total_f<FRAMES or total_f/fps>MAX_VIDEO_SECONDS or total_f>36000:
            raise MediaError('Video must contain at least 12 frames and be at most 120 seconds')
        w=cap.get(cv2.CAP_PROP_FRAME_WIDTH); h=cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not np.isfinite(w*h) or w<=0 or h<=0 or w*h>MAX_PIXELS: raise MediaError('Oversized or invalid video dimensions')
        frames=[]; times=[]
        # Uniform sampling, chronological order. Fail rather than silently padding missed faces.
        for i in np.linspace(0,int(total_f)-1,FRAMES,dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)); ok,bgr=cap.read()
            if not ok: raise MediaError('Could not decode sampled frame')
            frames.append(face_crop(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))); times.append(float(i/fps))
        return np.stack(frames),times
    finally:
        cap.release()

def read_audio(path):
    import soundfile as sf
    import librosa
    try:
        info=sf.info(str(path))
        if info.samplerate<8000 or info.samplerate>192000 or info.channels<1 or info.channels>8 or info.duration<1 or info.duration>120:
            raise MediaError('Audio must be 1–120 seconds, 8–192 kHz, up to 8 channels')
        # Analyse first four seconds, explicitly reported to user.
        y,sr=sf.read(str(path), frames=AUDIO_SECONDS*info.samplerate, dtype='float32',always_2d=True)
        y=y.mean(axis=1)
        if not np.isfinite(y).all() or np.sqrt(np.mean(y*y))<1e-5: raise MediaError('Silent or invalid audio')
        if sr!=SR: y=librosa.resample(y,orig_sr=sr,target_sr=SR)
        y=librosa.util.fix_length(y,size=SR*AUDIO_SECONDS)
        mel=librosa.feature.melspectrogram(y=y,sr=SR,n_fft=512,hop_length=160,n_mels=64,fmin=20,fmax=8000)
        db=librosa.power_to_db(mel,ref=np.max)
        return ((np.clip(db,-80,0)+80)/80).astype(np.float32)[None,:,:]
    except (RuntimeError, OSError) as exc:
        raise MediaError('Audio cannot be decoded') from exc

def prepare_manifest(manifest, output, errors):
    from .data import read_manifest, write_manifest
    rows=read_manifest(manifest); out=[]; failures=[]
    output=Path(output).resolve(); output.mkdir(parents=True,exist_ok=True)
    for row in rows:
        src=Path(row['path']); key=hashlib.sha256(str(src.resolve()).encode()).hexdigest()[:24]
        dest=output/(key+'.npz')
        try:
            if row['kind']=='video': arr,_=read_video(src)
            elif row['kind']=='image': arr=read_image(src)[None,...]
            else: arr=read_audio(src)
            np.savez_compressed(dest,x=arr)
            out.append({**row,'path':str(dest)})
        except (MediaError, OSError, cv2.error) as e:
            failures.append({'path':str(src),'split':row['split'],'label':row['label'],'error':str(e)})
    errors=Path(errors); errors.parent.mkdir(parents=True,exist_ok=True)
    errors.write_text(json.dumps(failures,indent=2))
    if not out: raise SystemExit('No media processed; inspect rejection report')
    write_manifest(output/'manifest.csv',out)
    print(f'Prepared {len(out)} / {len(rows)}; rejected {len(failures)}. Check class-wise rejection rates.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--output',required=True); p.add_argument('--errors',default='artifacts/rejected.json'); a=p.parse_args()
    prepare_manifest(a.manifest,a.output,a.errors)
