# MetroPulse — MP197 Frontend

A cinematic introduction and light Liquid Glass dashboard for the G242 MP197 Metro Station Crowd Prediction project.

## Design

- Full-screen cinematic hero video with an explicit Explore Dashboard transition.
- Light, pearl-white Liquid Glass visual language.
- Asymmetric dashboard layout with a floating navigation rail.
- Overview, crowd analytics, prediction studio, model observatory and infrastructure views.
- Responsive layouts and reduced-motion support.

## Requirements

- Node.js 20.9 or newer
- npm
- The existing MP197 FastAPI service for live prediction requests

## Setup

```bash
npm install
cp .env.example .env.local
npm run dev
```

The frontend runs at `http://localhost:3000`.

## Connect the existing MP197 API

From the repository root, start the API:

```bash
uvicorn src.mp197.api:app --host 0.0.0.0 --port 8000
```

Set `MP197_API_BASE_URL=http://127.0.0.1:8000` in `frontend/.env.local`.

The Next.js route handlers proxy `/api/health` and `/api/predict` to FastAPI. This keeps the browser on the frontend origin and avoids requiring a CORS change in the existing Python API.

## Hero video

Place the supplied cinematic metro video at:

```text
public/videos/hero-metro.mp4
```

The video element is muted, autoplaying, looping and inline. Until the video is supplied, the hero uses its CSS cinematic fallback background.

## Project data shown in the UI

Monitoring and evaluation figures are sourced from the repository reports:

- `reports/findings.yaml`
- `reports/metrics/drift_report.json`
- `reports/metrics/retraining_decision.json`
- `reports/metrics/candidate_validation.json`
- `reports/metrics/holdout_prediction_report.json`

The overview's passenger-flow curve is explicitly illustrative; no time-series passenger data is fabricated. The Prediction Studio only displays a result returned by the real FastAPI endpoint.

## Build

```bash
npm run build
```
