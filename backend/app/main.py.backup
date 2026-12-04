from pathlib import Path
import sys, tempfile, subprocess, asyncio, time, json, csv, sqlite3, math
from datetime import datetime, timezone

import numpy as np
import soundfile as sf
import librosa

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
REPORTS = ROOT / "experiments" / "reports"
PLOTS = ROOT / "experiments" / "plots"
TEMP = ROOT / "backend" / "temp"
DB_PATH = ROOT / "backend" / "voiceguard_history.sqlite3"
sys.path.insert(0, str(SCRIPTS))
from predict_aasist import load_model, predict

SAMPLE_RATE = 16000
TARGET_SAMPLES = 64600
MAX_UPLOAD_SIZE = 100 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm", ".mp4", ".mov", ".mkv"}
TEMP.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VoiceGuard AI API", description="Research prototype for audio deepfake detection", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)
model = None
model_lock = asyncio.Lock()

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            filename TEXT NOT NULL, prediction TEXT NOT NULL,
            bonafide_score REAL, spoof_score REAL, duration_seconds REAL,
            processing_time_seconds REAL, features_json TEXT
        )""")

@app.on_event("startup")
async def startup_event():
    global model
    init_db()
    print("Loading VoiceGuard AI model...")
    model = await run_in_threadpool(load_model)
    print("VoiceGuard AI backend is ready.")

@app.get("/")
def home():
    return {"project": "VoiceGuard AI", "status": "running", "model_loaded": model is not None, "version": "2.0.0"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None, "sample_rate": SAMPLE_RATE}

def convert_to_wav(input_path: Path, output_path: Path):
    command = ["ffmpeg", "-y", "-i", str(input_path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(output_path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if result.returncode != 0:
        raise RuntimeError("FFmpeg conversion failed: " + result.stderr[-1200:])
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Converted audio file is empty.")

async def detect_audio(audio_path: Path):
    if model is None:
        raise RuntimeError("AASIST model is not loaded.")
    async with model_lock:
        return await run_in_threadpool(predict, model, audio_path)

def extract_audio_features(path: Path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    y = np.nan_to_num(y)
    if len(y) == 0:
        raise ValueError("Audio contains no samples.")
    duration = len(y) / sr
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    try:
        f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr)
        pitch = f0[np.isfinite(f0)]
        pitch_mean = float(np.mean(pitch)) if len(pitch) else 0.0
        pitch_std = float(np.std(pitch)) if len(pitch) else 0.0
    except Exception:
        pitch_mean, pitch_std = 0.0, 0.0
    return {
        "duration_seconds": round(float(duration), 3),
        "sample_rate": int(sr),
        "samples": int(len(y)),
        "mfcc_mean": [round(float(v), 5) for v in np.mean(mfcc, axis=1)],
        "mfcc_std": [round(float(v), 5) for v in np.std(mfcc, axis=1)],
        "pitch_mean_hz": round(pitch_mean, 3),
        "pitch_std_hz": round(pitch_std, 3),
        "spectral_centroid_mean_hz": round(float(np.mean(spectral_centroid)), 3),
        "spectral_rolloff_mean_hz": round(float(np.mean(spectral_rolloff)), 3),
        "zero_crossing_rate_mean": round(float(np.mean(zcr)), 6),
        "rms_mean": round(float(np.mean(rms)), 6)
    }

def save_analysis(filename, result, features, elapsed):
    with db() as con:
        cur = con.execute(
            "INSERT INTO analyses(created_at,filename,prediction,bonafide_score,spoof_score,duration_seconds,processing_time_seconds,features_json) VALUES(?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), filename, result["prediction"],
             float(result["bona_fide_score"]), float(result["spoof_score"]),
             features["duration_seconds"], elapsed, json.dumps(features))
        )
        return cur.lastrowid

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="Maximum upload size is 100 MB.")
    started = time.time()
    try:
        with tempfile.TemporaryDirectory(dir=str(TEMP)) as temp_dir:
            temp_dir = Path(temp_dir)
            input_path, wav_path = temp_dir / f"input{extension}", temp_dir / "processed.wav"
            input_path.write_bytes(content)
            await run_in_threadpool(convert_to_wav, input_path, wav_path)
            features = await run_in_threadpool(extract_audio_features, wav_path)
            result = await detect_audio(wav_path)
            elapsed = round(time.time() - started, 3)
            analysis_id = save_analysis(file.filename or "recording", result, features, elapsed)
            return {
                "id": analysis_id, "project": "VoiceGuard AI", "filename": file.filename,
                "prediction": result["prediction"],
                "bonafide_score": float(result["bona_fide_score"]),
                "spoof_score": float(result["spoof_score"]),
                "duration_seconds": features["duration_seconds"],
                "sample_rate": SAMPLE_RATE, "processing_time_seconds": elapsed,
                "features": features,
                "model": "AASIST pretrained checkpoint",
                "limitations": "Experimental research prototype; prediction is not proof of authenticity."
            }
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="Audio conversion timed out.")
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {error}")

@app.get("/history")
def history(limit: int = 20):
    limit = max(1, min(limit, 100))
    with db() as con:
        rows = con.execute("SELECT id,created_at,filename,prediction,bonafide_score,spoof_score,duration_seconds,processing_time_seconds FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"items": [dict(r) for r in rows]}

@app.get("/history/{analysis_id}")
def history_item(analysis_id: int):
    with db() as con:
        row = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    item = dict(row)
    item["features"] = json.loads(item.pop("features_json") or "{}")
    return item

@app.get("/research/summary")
def research_summary():
    metrics_path = REPORTS / "ml_baseline_metrics.json"
    robustness_path = REPORTS / "robustness_summary.csv"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    robustness = []
    if robustness_path.exists():
        with robustness_path.open("r", encoding="utf-8", newline="") as f:
            robustness = list(csv.DictReader(f))
    plots = [p.name for p in PLOTS.glob("*.png")] if PLOTS.exists() else []
    return {"ml_baselines": metrics, "robustness": robustness, "plots": sorted(plots),
            "dataset_note": "Current exploratory dataset contains 40 source recordings (20 bona fide, 20 synthetic); do not interpret pilot metrics as generalizable performance."}

@app.get("/research/plots")
def research_plots():
    return {"plots": [p.name for p in sorted(PLOTS.glob("*.png"))] if PLOTS.exists() else []}

@app.websocket("/ws/audio")
async def audio_stream(websocket: WebSocket):
    await websocket.accept()
    if model is None:
        await websocket.send_json({"type": "error", "error": "AASIST model is not loaded."})
        await websocket.close()
        return
    buffer = np.empty(0, dtype=np.float32)
    await websocket.send_json({"type": "status", "status": "connected", "message": "Send mono 16 kHz float32 PCM. Detection runs on complete 4.04-second windows."})
    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) % 4:
                await websocket.send_json({"type": "error", "error": "Audio chunk must contain float32 samples."})
                continue
            chunk = np.frombuffer(data, dtype="<f4").copy()
            if not np.all(np.isfinite(chunk)):
                await websocket.send_json({"type": "error", "error": "Non-finite audio samples rejected."})
                continue
            buffer = np.concatenate((buffer, np.clip(chunk, -1, 1)))
            while len(buffer) >= TARGET_SAMPLES:
                segment, buffer = buffer[:TARGET_SAMPLES], buffer[TARGET_SAMPLES:]
                tmp = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(TEMP)) as f:
                        tmp = Path(f.name)
                    sf.write(str(tmp), segment, SAMPLE_RATE, subtype="PCM_16")
                    pred = await detect_audio(tmp)
                    await websocket.send_json({"type": "detection", "prediction": pred["prediction"],
                        "bonafide_score": float(pred["bona_fide_score"]), "spoof_score": float(pred["spoof_score"]),
                        "window_seconds": round(TARGET_SAMPLES / SAMPLE_RATE, 2)})
                finally:
                    if tmp:
                        tmp.unlink(missing_ok=True)
    except Exception:
        pass
