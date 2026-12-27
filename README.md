# Sentinel — AI ANPR & Multi-Camera Surveillance System

**One-line pitch:** A GPU-accelerated Automatic Number Plate Recognition (ANPR) and multi-camera surveillance platform that tracks vehicles across video streams, selects sharp full-vehicle frames, extracts license plates, and dispatches watchlist alerts in real time.

**Tech Stack:** Python 3.11 • FastAPI • Uvicorn • YOLOv8 (`ultralytics`) • ONNX Runtime GPU (FP16) • `supervision` (ByteTrack) • OpenCV • FastPlateOCR (CCT-XS) • RapidOCR (PP-OCRv4) • Async SQLAlchemy • PostgreSQL (PostGIS) • SQLite • Redis • React 18 • Vite • Leaflet • Nginx • Docker Compose

---

> **Note:** This is a showcase repository only. The source code is kept in a private repository, and access is available on request to engineering teams and recruiters.
>
> **Contact:** Parth Santoki — `parthsantoki5834@gmail.com`

---

## Demo Video

https://github.com/user-attachments/assets/97e74c16-ee54-4c2c-a7df-e36bda71b7eb

---

## The Problem, Users & Usefulness

### The Problem
Standard multi-camera surveillance systems face four practical bottlenecks when running automated license plate recognition:
- **Bounding-box jitter and duplicate detections:** Frame-by-frame object detection produces flickering boxes and overlapping class predictions on the same vehicle.
- **Unreadable crops:** Fast-moving vehicles or vehicles clipped at frame edges yield motion-blurred or partial plates that cause OCR errors.
- **Resource exhaustion:** Running OCR on every frame or queuing unbounded jobs saturates GPU VRAM and CPU memory under multi-camera load.
- **Alert latency:** Querying a disk-backed database on every plate read slows down watchlist matching.

### Target Users
- **Traffic & Surveillance Operators:** Monitor live or recorded multi-camera grids, inspect vehicle detections, and respond to watchlist hits.
- **Fleet & Security Analysts:** Search historical plate sightings, reconstruct multi-camera transit routes on a map, and export detection or coverage reports.

### Why It Is Useful
Sentinel separates **tracking** from **recognition**: it tracks vehicles continuously, waits for an unclipped, sharp full-vehicle frame before running OCR, bounds GPU/CPU concurrency, and checks plates against an in-memory Redis watchlist set.

---

## Key Features

- **Multi-Camera Video Wall & Full-Screen Inspector:** Displays configurable camera grids (`2x3`, `2x4`, `3x4`, `All`), single-feed isolation mode, global pause/resume controls, local MP4 feed selection/upload, and a split-screen inspector with real-time ANPR overlays.
  - `[Screenshot or Demo Video: Live Video Wall & Full-Screen Inspector]`
- **Jitter-Free Vehicle Tracking & Sweet-Spot Capture:** Combines YOLOv8, Class-Agnostic NMS, and ByteTrack to maintain stable track IDs across fast and slow vehicles, archiving full-vehicle snapshots alongside 4x upscaled plate crops.
  - `[Screenshot or Demo Video: Captured Vehicles & 4x Plate Crops Gallery]`
- **Watchlist Management & Real-Time Threat Alerts:** Syncs target plates into a Redis Set for `O(1)` lookup, deduplicates repeat alerts, filters hits by severity (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), and displays live toast notifications.
  - `[Screenshot or Demo Video: Watchlist Manager & Active Threats Notification]`
- **GIS Tracking & Vehicle Route Reconstruction:** Plots camera nodes, live vehicle detections, and multi-camera transit polylines on an interactive Leaflet map, paired with a plate search timeline.
  - `[Screenshot or Demo Video: GIS Map Route Reconstruction & Vehicle Search]`
- **Camera Registry & Frame-Verified System Health:** Supports bulk CSV camera onboarding, live frame-arrival health checks, and CSV exports for coverage gap analysis and detection logs.
  - `[Screenshot or Demo Video: System Health Dashboard & Camera Registry]`

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Video Ingestion"]
        LIVE["Live Streams (RTSP / WebRTC / Webcam)"]
        FILE["Local Video Feeds (MP4 / AVI / MKV)"]
    end

    subgraph Backend["FastAPI Backend & AI Pipeline"]
        HUB["Stream Hub & Capture Workers"]
        YOLO["YOLOv8 Detector (ONNX CUDA / PyTorch)"]
        TRK["Class-Agnostic NMS & ByteTrack"]
        GATE["Quality Gate (VoL & 2D FFT) + Sweet-Spot Scorer"]
        OCR["4x Plate Upscale + FastPlateOCR & RapidOCR"]
        API["REST, MJPEG, SSE & WHEP Proxy"]
    end

    subgraph Storage["Data & Cache"]
        REDIS[("Redis Watchlist Set")]
        DB[("PostgreSQL / SQLite")]
        DISK["Captured Frame Archive"]
    end

    subgraph Frontend["React Command Center (Nginx)"]
        UI["Video Wall, GIS Map, Alerts, Watchlist, Search, Health"]
    end

    LIVE & FILE --> HUB
    HUB --> YOLO
    YOLO --> TRK
    TRK --> GATE
    GATE -->|"Accepted Sharp Crop"| OCR
    GATE -->|"Snapshot + 4x Crop"| DISK
    OCR --> API
    API <-->|"O(1) Lookup"| REDIS
    API <-->|"Async SQLAlchemy"| DB
    API -->|"/api/* Reverse Proxy"| UI
```

### Component Explanations
- **Stream Hub & Capture Workers:** Manage OpenCV/FFmpeg stream loops, per-camera pause/isolation state, and MJPEG/video delivery.
- **YOLOv8 Detector (`OnnxYolo`):** Runs fixed-shape vehicle (`640x640`) and plate (`320x320`) inference on CUDA ONNX Runtime with FP16 internal weights and CPU recovery.
- **Class-Agnostic NMS & ByteTrack (`CameraTrackers`):** Suppresses overlapping class boxes and maintains per-camera `ByteTrack` state with monotonic process-wide track IDs.
- **Quality Gate & Sweet-Spot Scorer:** Filters out undersized, blurred (Variance of Laplacian + 2D FFT), or edge-clipped vehicles before OCR runs.
- **4x Plate Upscale & Dual OCR:** Deskews and enhances plate crops, then runs FastPlateOCR (CCT-XS) and RapidOCR (PP-OCRv4) with optional Cloud Vision LLM fallback.
- **Redis & Async SQLAlchemy:** Stores watchlist plates in a Redis Set for `O(1)` matching and persists cameras, events, alerts, and routes in PostgreSQL or SQLite.
- **React Command Center & Nginx:** Serves the 7-view single-page application and proxies `/api/*` requests to FastAPI.

---

## Main Workflow & Failure Handling

```mermaid
sequenceDiagram
    participant S as Video Stream
    participant D as YOLOv8 + ByteTrack
    participant Q as Quality Gate & Scorer
    participant O as Bounded OCR Executor
    participant R as Redis Watchlist
    participant DB as PostgreSQL / SQLite
    participant UI as React Dashboard

    S->>D: Decoded frame
    D->>Q: Tracked vehicle + localized plate

    alt Frame is blurry, too small, or edge-clipped
        Q-->>D: Reject crop (hold track for sharper frame)
    else Frame passes VoL, FFT, and framing checks
        Q->>O: Submit crop (try_submit)
        alt OCR queue saturated
            O-->>Q: Shed load (return None without blocking)
        else Slot acquired
            O->>O: 4x upscale + FastPlateOCR / RapidOCR
            alt Local OCR fails and Cloud LLM configured
                O->>O: Fallback to Cloud Vision LLM (with cooldown)
            end
            O->>R: Check plate in watchlist
            alt Redis unavailable
                R-->>O: Fall back to in-memory set
            end
            O->>DB: Persist sighting and route
            opt Watchlist match
                O->>DB: Persist alert (10s per-camera dedup)
                UI->>DB: Poll /api/alerts/history
                UI-->>UI: Display Active Threats & live toast
            end
        end
    end
```

---

## Engineering Challenges, Solutions & Design Decisions

1. **Bounding GPU VRAM & Preventing CUDA OOM**
   - *Challenge:* Multi-camera inference can fragment GPU memory or exceed laptop/edge VRAM limits.
   - *Solution:* Implemented `OnnxYolo` using static batch-1 ONNX graphs (FP32 I/O, FP16 internals), pre-allocated CUDA `OrtValue` IO-bindings with an explicit `gpu_mem_limit` arena cap, and a `.to("cpu")` fallback that releases the CUDA session before loading CPU weights.
2. **Eliminating Frame-to-Frame Jitter & Half-Cut Captures**
   - *Challenge:* Raw detections flicker between frames and often capture vehicles partially entering or leaving the frame.
   - *Solution:* Applied Class-Agnostic NMS prior to `ByteTrack` association, paired with a `_quality` scorer that penalizes edge-touching boxes (`0.35x`–`0.65x`) and rewards optimal scale and localized plate confidence.
3. **Preventing OCR Backlog & Thermal Throttling**
   - *Challenge:* Bursts of vehicles can flood OCR worker threads and overheat mobile/edge GPUs.
   - *Solution:* Built `BoundedExecutor` using a `threading.BoundedSemaphore` (`max_workers + max_queue`) for non-blocking load shedding, alongside `ThermalThrottle` polling NVML (`nvidia-smi` fallback) to monitor GPU temperature and free VRAM.
4. **Resilient Watchlist Matching & Browser Connection Limits**
   - *Challenge:* Database queries per frame add latency, and persistent SSE connections across multiple browser tabs can exhaust HTTP/1.1 connection pools.
   - *Solution:* Mirrored watchlist plates in a Redis Set (`SADD`/`SISMEMBER`) with automatic in-memory fallback, and used non-blocking JSON polling intervals in the React shell for alerts, events, and camera health.

---

## Security, Testing & Observability (As Implemented)

- **Security & Configuration Hygiene:**
  - Secrets and API keys (database credentials, Redis URL, optional Cloud Vision keys) are injected via environment variables (`.env` / Docker Compose `env_file`) and excluded from version control via `.gitignore`.
  - FastAPI CORS middleware is configured for frontend-to-backend communication, and Nginx proxies `/api/*` internally over the Docker network.
- **Testing:**
  - `pytest` unit and integration suites in `backend/tests/` and `tests/` covering API endpoints, camera stream health, capture metadata, ONNX inference, read lifecycle/ranking, ByteTrack association, and quality-gate/executor bounds.
  - Production frontend bundle verification via `npm run build` (Vite).
- **Observability:**
  - Health and runtime endpoints: `/api/health`, `/api/health/detailed`, `/api/cameras/health` (frame-verified within 8 seconds), `/api/anpr/runtime` (queue, thermal, and worker state), and `/api/logs`.
  - Structured Python logging across stream workers, OCR results, track finalization, and watchlist alerts, plus `prometheus-client` included in backend dependencies.

---

## My Role

**Lead Engineer & Sole Developer** — Responsible for architecture, implementation, and containerization across the full stack:

- **System Design:** Architected the decoupled tracking-vs-OCR pipeline, bounded queue/VRAM model, Redis watchlist caching strategy, and 4-service container topology.
- **Backend & Computer Vision:** Built the FastAPI application, async SQLAlchemy models and repository layer, `OnnxYolo` CUDA wrapper, `CameraTrackers` ByteTrack manager, `quality_gate` / `BoundedExecutor` / `ThermalThrottle` runtime controls, `ReadCoordinator` lifecycle, and `video_streamer` OCR/capture engine.
- **Frontend:** Built the React 18 + Vite Command Center UI across 7 views (`VideoWall`, `GISMap`, `AlertPanel`, `WatchlistManager`, `VehicleSearch`, `CameraRegistry`, `SystemHealth`) and unified the dark theme styling.
- **Deployment:** Configured the multi-stage React/Nginx `Dockerfile`, CUDA Python `Dockerfile`, `nginx.conf` reverse proxy, and `docker-compose.yml` orchestration with healthchecks.
