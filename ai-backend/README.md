# SMART TRAFFIC AI – AI Backend v0.3

## What this service actually does
- Accepts two independent video uploads concurrently at `POST /api/analyze`.
- Samples approximately one frame per second.
- Runs Ultralytics YOLOv8n pretrained on COCO to detect `person`, `car`, `motorcycle`, `bus`, and `truck`.
- Uses a separate YOLO model instance per request worker so two submitted videos can be inferred concurrently (subject to available CPU/RAM/GPU resources).
- Deletes temporary uploaded video files after processing.

## Not implemented yet
- License-plate localization and OCR: requires a dedicated plate detector and OCR pipeline validated on the camera's resolution/angle.
- Helmet / no-helmet classification: requires a helmet-specific trained model and validation dataset.
- Persistent database, evidence retention, vehicle re-identification/tracking, user authentication, audit logging, and production security.

The API intentionally reports plate and helmet capabilities as `not_configured`. It does not invent plate readings or helmet classifications.

## Run locally
Requires Docker and sufficient RAM/CPU. First start downloads the YOLO model weights.

```bash
docker compose up --build
```

Health check: `http://localhost:8000/health`

For the web page, open `../dual-video-test.html` locally and keep the backend URL as `http://localhost:8000`. For a public website, deploy the static frontend and the API separately; set the API URL field to the HTTPS backend URL.

## Configuration
- `VEHICLE_MODEL`: default `yolov8n.pt`
- `CORS_ORIGINS`: comma-separated allowed frontend origins (set to the deployed site origin in production; current compose default is permissive for local testing)
- `MAX_UPLOAD_MB`: upload limit, default 500

Do not expose this demo API publicly without authentication, rate limiting, TLS, storage controls, access logs, and a retention policy. Do not upload sensitive footage to an unapproved server.
