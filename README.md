# Sentinel — Real-Time AI ANPR & Multi-Camera Surveillance System

> **A production-grade, GPU-accelerated Automatic Number Plate Recognition (ANPR), multi-object vehicle tracking, and real-time watchlist intelligence platform.**

> **Access Note:** *This repository is kept private. Happy to share a private repository invite or a live technical walkthrough with recruiters and engineering teams.*

---

## Demo Video



https://github.com/user-attachments/assets/97e74c16-ee54-4c2c-a7df-e36bda71b7eb

>
> **What You'll See:** Live Multi-Camera Surveillance Matrix • Full-Screen ANPR Inspector • YOLOv8 + ByteTrack • Sweet-Spot Full-Vehicle Capture • 4x Plate Super-Resolution • Instant Redis Watchlist Intercepts • GIS Route Reconstruction

---

## The Engineering Problem & Solution

### Why Naive ANPR Pipelines Fail in Production
1. **Bounding-Box Jitter & Duplicate Detections:** Running raw object detection frame-by-frame causes flickering boxes, overlapping class predictions (e.g., `car` and `suv` on the same vehicle), and unstable track IDs.
2. **Blurry & Clipped Captures:** Fast-moving vehicles or vehicles entering/exiting frame edges produce motion-blurred or half-cut crops that cause OCR hallucinations.
3. **Unbounded GPU Memory & Latency Spikes:** Spawning unrestricted OCR threads or un-capped ONNX/CUDA sessions leads to VRAM exhaustion and queue backlogs under multi-camera load.
4. **Slow Watchlist Matching:** Querying a relational database on every frame's OCR output adds unacceptable latency to real-time threat alerting.

### How Sentinel Solves It
Sentinel implements a **bounded, quality-gated computer vision pipeline** backed by an **asynchronous FastAPI + Redis + PostgreSQL** architecture:
- **Tracks first, OCRs smartly:** Associates vehicles with `supervision.ByteTrack` + **Class-Agnostic NMS**, scoring each frame for sharpness and full-vehicle framing before dispatching OCR.
- **Bounds every resource:** Uses fixed-shape CUDA ONNX IO-binding with explicit VRAM arena caps, `BoundedExecutor` semaphore queues, and NVML GPU thermal throttling.
- **Matches in `O(1)`:** Syncs watchlist targets into a Redis Set (`SISMEMBER`) for sub-millisecond threat interception and instant HUD toast + alert persistence.

---

## System Architecture

### 1. High-Level Platform Topology

```mermaid
flowchart TD
    subgraph Ingestion["1. Multi-Source Video Ingestion"]
        RTSP["Live Camera Streams (RTSP / WebRTC WHEP / Webcam)"]
        MP4["Recorded Project Feeds (MP4 / AVI / MKV)"]
    end

    subgraph Backend["2. Sentinel Backend (FastAPI + GPU AI Pipeline)"]
        HUB["CameraStreamHub & Bounded Frame Queues"]
        DET["YOLOv8 Vehicle & Plate Detectors (CUDA ONNX / FP16)"]
        TRK["Class-Agnostic NMS + ByteTrack Tracker"]
        GATE["Sweet-Spot Capture & Quality Gate (VoL + 2D FFT)"]
        OCR["4x Super-Resolution + Dual OCR (FastPlateOCR + RapidOCR)"]
        API["FastAPI REST, MJPEG, SSE & WHEP Proxy"]
    end

    subgraph Data["3. Persistence & Sub-Millisecond Cache"]
        REDIS[("Redis 7 (O(1) Watchlist Set + Memory Fallback)")]
        PG[("PostgreSQL 15 / PostGIS (Cameras, Events, Alerts, Routes)")]
        DISK["Capture Archive (Full-Vehicle + 4x Plate Crops)"]
    end

    subgraph Frontend["4. Command Center UI (React 18 + Nginx)"]
        VW["Live Video Wall & Full-Screen ANPR Inspector"]
        GIS["GIS Tracking & Multi-Hop Route Map (Leaflet)"]
        TH["Active Threats, Watchlist Manager & Vehicle Search"]
        SYS["Camera Registry & Frame-Verified System Health"]
    end

    RTSP & MP4 --> HUB
    HUB --> DET
    DET --> TRK
    TRK --> GATE
    GATE -->|"Best Sharp Full-Vehicle Crop"| OCR
    GATE -->|"Archived Snapshots"| DISK
    OCR --> API
    API <-->|"O(1) Watchlist Check"| REDIS
    API <-->|"Async SQLAlchemy"| PG
    API -->|"Nginx /api/* Reverse Proxy"| Frontend
```

### 2. Real-Time ANPR & Quality-Gated Pipeline

```mermaid
flowchart TD
    F["Decoded Frame (BGR uint8)"] --> V["YOLOv8 Vehicle Detection (640x640)"]
    V --> NMS["Class-Agnostic NMS (Eliminates Duplicate Boxes)"]
    NMS --> BT["ByteTrack Multi-Object Tracker (Monotonic Track IDs)"]
    BT --> P["YOLOv8 Plate Localization (320x320)"]
    P --> Q{"Quality Gate & Sweet-Spot Scorer"}
    Q -->|"Blurry (VoL / FFT) or Edge-Clipped"| HOLD["Hold Track & Wait for Sharper Frame"]
    Q -->|"Sharp Full-Vehicle + Plate"| CROP["Deskew + 4x Upscale + CLAHE"]
    CROP --> OCR["FastPlateOCR (CCT-XS) + RapidOCR (+ Optional Cloud LLM)"]
    OCR --> NORM["Plate Normalization & Multi-Frame Consensus"]
    NORM --> WL{"Redis O(1) Watchlist Match?"}
    WL -->|"Match"| ALERT["Persist Alert + Dispatch Live HUD Toast"]
    WL -->|"Normal"| LOG["Persist Sighting + Update VehicleRoute"]
```

---

## Core Engineering Deep Dive

### 1. Fixed-Shape CUDA ONNX Inference & VRAM Bounding
- Built a custom `OnnxYolo` wrapper over **ONNX Runtime GPU** with **FP16 internal tensors / FP32 I/O** (`yolov8n.onnx` at `640x640`, `license_plate_detector.onnx` at `320x320`).
- Pre-allocates CUDA `OrtValue` buffers via **IO-Binding** with an explicit `gpu_mem_limit` arena cap (`kSameAsRequested`), preventing unbounded VRAM fragmentation across long-running streams.
- Includes seamless **CPU recovery** (`.to("cpu")`) that cleanly releases CUDA sessions before falling back to Ultralytics CPU inference.

### 2. Jitter-Free Tracking & Class-Agnostic NMS
- Applies **Class-Agnostic Non-Maximum Suppression (NMS)** before tracking so overlapping vehicle class predictions never spawn duplicate boxes.
- Isolates `supervision.ByteTrack` (`supervision==0.25.0`) per camera behind thread-safe `RLock`s, assigning **process-wide monotonic track IDs** that are never reused.
- Emits ordered `(observed, lost)` track lifecycle events so downstream OCR knows exactly when a vehicle leaves the scene.

### 3. Sweet-Spot Framing & VoL/FFT Quality Gate
- **CPU Quality Gate:** Rejects undersized or motion-blurred crops using **Variance of Laplacian (VoL)** and **centered 2D FFT high-frequency magnitude ratio** before any OCR compute is spent.
- **Sweet-Spot Framing Scorer:** Penalizes vehicles touching frame boundaries (`0.35x`–`0.65x` penalty) so half-cut vehicles never beat full-vehicle captures, while rewarding optimal scale (`y2` in `0.50..0.96`) and localized plate confidence.

### 4. 4x Super-Resolution, Dual-Engine OCR & Consensus
- Deskews tilted plates, applies **4x cubic super-resolution + CLAHE contrast + unsharp masking**, and runs **FastPlateOCR (CCT-XS ONNX)** + **RapidOCR (PP-OCRv4)** locally, with optional **Cloud Vision LLM** fallback (Gemini / Groq / OpenAI) with rate-limit cooldowns.
- Normalizes plate strings (including Indian HSRP 10-character recovery) and requires multi-frame consensus or best-read ranking (`confidence * sharpness`) before finalizing a track.

### 5. Sub-Millisecond `O(1)` Redis Watchlist & Async Persistence
- Watchlist plates are stored in **PostgreSQL** and mirrored into a **Redis Set** (`SADD`, `SISMEMBER`, `SREM`) for sub-millisecond `O(1)` lookup on every OCR read (with automatic in-memory fallback if Redis is unavailable).
- Persists `cameras`, `watchlist`, `anpr_events`, `alerts` (with 10-second per-camera deduplication), and `vehicle_routes` (JSON coordinate sequences) via **Async SQLAlchemy**.

### 6. Bounded Concurrency & NVML Thermal Protection
- **`BoundedExecutor`:** Wraps `ThreadPoolExecutor` with a `threading.BoundedSemaphore(max_workers + max_queue)` so `try_submit()` sheds load immediately on saturation rather than queuing unbounded frames in RAM.
- **`ThermalThrottle`:** Polls NVIDIA **NVML** (`nvidia-ml-py` / `nvidia-smi` fallback) to monitor GPU temperature and free VRAM, pacing inference if thermal thresholds are approached.

---

## Command Center UI Capabilities

- **Live Video Wall:** Configurable `2x3` / `2x4` / `3x4` / `All` camera matrix, **Single Feed Only** isolation, global **Stop All / Resume**, **My Project Videos** uploader/selector, **Custom Cam Captures** gallery (full-vehicle + 4x plate crops), and a **Full-Screen Split Inspector** with live ANPR event stream.
- **GIS Tracking:** Interactive **Leaflet** map plotting camera nodes, live vehicle detection markers, and multi-camera route polylines.
- **Active Threats & Watchlist Manager:** Severity-filtered alert stream (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) with one-click map route tracing and instant Redis watchlist sync.
- **Vehicle Search, Camera Registry & System Health:** Plate transit timeline lookup, bulk CSV camera onboarding, frame-verified camera health KPIs, and CSV report exports.

---

## Tech Stack & Infrastructure

| Layer | Technologies |
|---|---|
| **Computer Vision & AI** | Python 3.11, YOLOv8 (`ultralytics`), `supervision==0.25.0` (ByteTrack), ONNX Runtime GPU (FP16), OpenCV, FastPlateOCR (CCT-XS), RapidOCR (PP-OCRv4) |
| **Backend & Streaming** | FastAPI, Uvicorn, Async SQLAlchemy, Pydantic v2, SSE, MJPEG, WebRTC WHEP |
| **Data & Caching** | PostgreSQL 15 (PostGIS), Redis 7 (`O(1)` Watchlist), SQLite fallback |
| **Frontend** | React 18, Vite 5, Leaflet, Lucide Icons, `hls.js` |
| **Infrastructure** | Docker, Docker Compose (4-service stack), Nginx reverse proxy, NVIDIA CUDA, Kubernetes & DeepStream manifests |

---

## Contact & Repository Access

**Parth Santoki** — Lead Engineer  
Email: `parthsantoki5834@gmail.com`  
*Reach out anytime for a private repository invite or a live technical walkthrough.*
