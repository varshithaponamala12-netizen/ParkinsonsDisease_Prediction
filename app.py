import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from pd_cnn_lstm_pipeline import predict_video

BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "templates" / "index.html"
WEIGHTS_PATH = BASE_DIR / "pd_cnn_lstm_best.pt"

app = FastAPI(title="Facial Motor Screening API")


@app.get("/", response_class=HTMLResponse)
async def home():
    if not HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="templates/index.html not found.")
    return FileResponse(str(HTML_PATH), media_type="text/html")


@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...), num_frames: int = 30):
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        weights = str(WEIGHTS_PATH) if WEIGHTS_PATH.exists() else None
        result = predict_video(
            video_path=tmp_path,
            weights_path=weights,
            num_frames=num_frames,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)