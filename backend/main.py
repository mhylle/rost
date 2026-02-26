import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import soundfile as sf
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from transformers import pipeline

MODELS = {
    "wav2vec2-315m": "CoRal-project/roest-v3-wav2vec2-315m",
    "whisper-1.5b": "CoRal-project/roest-v3-whisper-1.5b",
}

DEFAULT_MODEL = "wav2vec2-315m"

asr_pipeline = None
current_model = None


def load_model(name: str):
    global asr_pipeline, current_model
    if name == current_model:
        return
    repo = MODELS[name]
    print(f"Loading {repo}...")
    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model=repo,
        device="cpu",
    )
    current_model = name
    print(f"Model {name} loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model(DEFAULT_MODEL)
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_frontend():
    return FileResponse("../frontend/index.html", media_type="text/html")


@app.get("/models")
async def get_models():
    return JSONResponse({
        "models": list(MODELS.keys()),
        "current": current_model,
    })


@app.post("/load-model")
async def switch_model(name: str = Form(...)):
    if name not in MODELS:
        return JSONResponse({"error": f"Unknown model: {name}"}, status_code=400)
    load_model(name)
    return JSONResponse({"current": current_model})


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    audio_bytes = await file.read()

    # Use ffmpeg to convert any browser audio format (webm/opus) to 16kHz mono WAV
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp_in:
        tmp_in.write(audio_bytes)
        tmp_in_path = tmp_in.name

    tmp_out_path = tmp_in_path.replace(".webm", ".wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_in_path, "-ar", "16000", "-ac", "1", tmp_out_path],
            capture_output=True,
            check=True,
        )
        audio, sr = sf.read(tmp_out_path, dtype="float32")
    finally:
        Path(tmp_in_path).unlink(missing_ok=True)
        Path(tmp_out_path).unlink(missing_ok=True)

    result = asr_pipeline({"raw": audio, "sampling_rate": 16000})
    return JSONResponse({"text": result["text"], "model": current_model})
