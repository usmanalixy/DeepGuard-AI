from contextlib import asynccontextmanager
from pathlib import Path
import logging,os,tempfile
from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.responses import FileResponse
from .inference import Engine
from .preprocess import MediaError, NoFaceError

ROOT=Path(__file__).resolve().parents[1]; MAX_BYTES=50*1024*1024
EXTS={'.jpg':'image','.jpeg':'image','.png':'image','.webp':'image','.mp4':'video','.mov':'video','.avi':'video','.wav':'audio','.flac':'audio','.mp3':'audio'}
log=logging.getLogger(__name__)
@asynccontextmanager
async def lifespan(app):
    app.state.engine=Engine(os.getenv('MODEL_DIR',str(ROOT/'artifacts')))
    yield
app=FastAPI(title='DeepGuard AI',lifespan=lifespan)
@app.get('/')
def index(): return FileResponse(ROOT/'web'/'index.html')
@app.get('/health')
def health(): return {'status':'ok','models':list(app.state.engine.models)}
@app.post('/predict')
def predict(file:UploadFile=File(...)):
    ext=Path(file.filename or '').suffix.lower(); kind=EXTS.get(ext)
    if kind is None: file.file.close(); raise HTTPException(415,'Unsupported file extension')
    engine=app.state.engine
    if kind not in engine.models and not(kind=='video' and 'image' in engine.models): file.file.close(); raise HTTPException(503,'Train and install the required model first')
    try:
        with tempfile.TemporaryDirectory(prefix='deepguard-') as tmp:
            path=Path(tmp)/('upload'+ext); n=0
            with path.open('wb') as f:
                while chunk:=file.file.read(1024*1024):
                    n+=len(chunk)
                    if n>MAX_BYTES: raise HTTPException(413,'File exceeds 50 MiB')
                    f.write(chunk)
            if n==0: raise HTTPException(400,'Empty file')
            return engine.predict(path,kind)
    except NoFaceError as exc:
        detail = 'Image not assessed: no sufficiently clear frontal face was detected.' if kind == 'image' else str(exc)
        raise HTTPException(422,detail) from exc
    except MediaError as exc: raise HTTPException(422,str(exc)) from exc
    except HTTPException: raise
    except Exception as exc:
        log.exception('Analysis failed'); raise HTTPException(500,'Analysis failed; check server logs') from exc
    finally: file.file.close()
