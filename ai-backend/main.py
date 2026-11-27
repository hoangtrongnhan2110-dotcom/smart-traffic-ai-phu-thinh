import os, tempfile, time, threading
from pathlib import Path
import cv2
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI(title="SMART TRAFFIC AI Video Analysis API", version="0.3.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
MODEL_NAME = os.getenv("VEHICLE_MODEL", "yolov8n.pt")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
_thread_models = threading.local()

def get_model():
    # One model instance per worker thread: two submitted videos can infer concurrently
    # without sharing an Ultralytics predictor object between threads.
    if not hasattr(_thread_models, "model"):
        _thread_models.model = YOLO(MODEL_NAME)
    return _thread_models.model

@app.get("/health")
def health():
    return {"status":"ok", "vehicle_model":MODEL_NAME, "inference_workers":"thread-local", "plate_model_configured":bool(os.getenv("PLATE_MODEL_PATH")), "helmet_model_configured":bool(os.getenv("HELMET_MODEL_PATH")), "note":"Plate and helmet models require separately trained/validated weights."}

@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), camera_id: str = Form("UNKNOWN")):
    if not file.filename or not file.filename.lower().endswith((".mp4",".mov",".avi",".mkv")):
        raise HTTPException(400, "Chỉ chấp nhận video MP4/MOV/AVI/MKV.")
    suffix = Path(file.filename).suffix or ".mp4"
    tmp_path = None
    start = time.time()
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            size = 0
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"Video vượt quá giới hạn {MAX_UPLOAD_MB} MB.")
                tmp.write(chunk)
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(400, "Không đọc được video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = round(total_frames / fps, 2) if fps else 0
        sample_every = max(1, int(fps))  # sample approximately one frame per second
        events = []
        vehicle_detections = person_detections = 0
        frame_idx = sampled = 0
        model = get_model()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every == 0:
                sampled += 1
                result = model.predict(frame, conf=0.35, verbose=False)[0]
                names = result.names
                if result.boxes is not None:
                    for box in result.boxes:
                        cls = int(box.cls.item())
                        label = str(names.get(cls, cls))
                        conf = float(box.conf.item())
                        if label in ("car","motorcycle","bus","truck"):
                            vehicle_detections += 1
                            events.append({"timestamp":round(frame_idx/fps,2),"camera_id":camera_id,"label":label,"confidence":round(conf,4),"bbox":[round(float(v),1) for v in box.xyxy[0].tolist()]})
                        elif label == "person":
                            person_detections += 1
                            events.append({"timestamp":round(frame_idx/fps,2),"camera_id":camera_id,"label":"person","confidence":round(conf,4),"bbox":[round(float(v),1) for v in box.xyxy[0].tolist()]})
            frame_idx += 1
        cap.release()
        return {"camera_id":camera_id,"filename":file.filename,"duration_seconds":duration,"frames_analyzed":sampled,"processing_seconds":round(time.time()-start,2),"counts":{"vehicles":vehicle_detections,"persons":person_detections,"plates":0},"events":events,"capabilities":{"vehicle_detection":"YOLO COCO pretrained model","license_plate":"not_configured","helmet_detection":"not_configured","tracking":"not_configured"},"disclaimer":"Counts are detections per sampled frame, not unique vehicles. AI output requires human verification."}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
