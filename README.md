# Aeterna

> **AI-driven nutritional and metabolic tracking — built from first principles.**

Aeterna is a modular, production-grade system that combines real-time metabolic risk modeling, computer-vision food identification, and anomaly-aware monitoring into a single cohesive platform. It is designed around the principle that nutritional intelligence should be **continuous, adaptive, and explainable** — not a lookup table.

---

## Architecture Overview

Aeterna is composed of four independently deployable modules that communicate over well-defined interfaces. Each module owns its domain completely.

```
┌─────────────────────────────────────────────────────────────────┐
│                          Aeterna Platform                        │
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │   Frontend   │───▶│   Backend    │───▶│   ML Compute     │  │
│  │  (UI / UX)   │    │  (API Core)  │    │  (AI Pipelines)  │  │
│  └──────────────┘    └──────┬───────┘    └──────────────────┘  │
│                             │                                    │
│                      ┌──────▼───────┐                           │
│                       │  Monitoring  │                           │
│                       │ (Drift/Logs) │                           │
│                       └─────────────┘                           │
└─────────────────────────────────────────────────────────────────┘
```

---

### `backend/` — API & Core Services

The backend exposes the system's surface area. It is responsible for:

- **API layer** — RESTful endpoints (e.g., `meal_endpoint.py`) that ingest user data and serve model outputs.
- **Core logic** — Business rules for metabolic calculations, meal validation, and user state management.
- **Data fusion** — Merges inputs from the vision pipeline, manual entry, and nutrition databases into a unified representation.
- **Database connections** — Persistence layer for user profiles, meal history, and longitudinal metabolic data.
- **Services** — Thin orchestration layer coordinating between ML compute jobs and API responses.

---

### `ml_compute/` — AI & ML Pipelines

The intelligence layer. All model inference, training, and evaluation lives here.

| Sub-module | Responsibility |
|---|---|
| `anomaly_detection/` | Flags abnormal metabolic patterns using time-series anomaly models |
| `metabolic_risk/` | Models risk pathways (e.g., glycemic load trajectories, macro imbalance) |
| `vision/` | Computer vision pipeline for food identification from images |
| `weights/` | Versioned model checkpoints (`.pt`, `.h5`, `.onnx`) — not tracked in git |
| `training/` | Scripts for fine-tuning and re-training models on new data |

**Design principle:** Models are treated as artifacts with versioned contracts. The API backend consumes them through a stable inference interface — model internals are never exposed upstream.

---

### `monitoring/` — Observability & Drift Detection

Aeterna treats model degradation as a first-class operational concern.

- **Drift detection dashboard** — Monitors statistical drift in incoming data distributions against training baselines.
- **Log management** — Structured logging for all inference events, API calls, and anomaly triggers.
- **Tests** — Integration and regression tests for the monitoring pipeline itself.

---

### `frontend/` — User Interface

Built under `lib/` with a clear separation of:

- **UI** — Declarative component layer rendering nutritional summaries, meal logs, and risk indicators.
- **State management** — Centralized application state for user sessions and real-time data.
- **Client services** — Typed API client layer communicating with the backend.

---

### `shared/` — Cross-module Schemas

Data contracts that cross module boundaries (e.g., `meal.py`) live here. No business logic — only schema definitions and validators. This prevents implicit coupling between modules.

---

### `data/` — Data Storage

| Path | Contents |
|---|---|
| `data/raw/` | Unprocessed source datasets — not tracked in git |
| `data/processed/` | Cleaned, feature-engineered datasets — not tracked in git |
| `data/nutrition_db/` | Versioned nutrition reference databases |

---

## Quick Start

**Prerequisites:** Docker ≥ 24, Docker Compose ≥ 2.x

### 1. Clone the repository

```bash
git clone https://github.com/<your-org>/aeterna.git
cd aeterna
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your database credentials, API keys, and model paths
```

### 3. Start all services

```bash
docker compose up --build
```

This will spin up the backend API, frontend dev server, ML compute workers, and monitoring stack as defined in `docker-compose.yml`.

### 4. Access the services

| Service | URL |
|---|---|
| Frontend | `http://localhost:3000` |
| Backend API | `http://localhost:8000` |
| Monitoring Dashboard | `http://localhost:8080` |
| API Docs (Swagger) | `http://localhost:8000/docs` |

### 5. Run in development mode (without Docker)

```bash
# Backend
cd backend && python -m uvicorn main:app --reload

# Frontend
cd frontend && npm install && npm run dev

# ML Compute (individual pipeline)
cd ml_compute && python -m vision.inference --config config.yaml
```

---

## Repository Structure

```
aeterna/
├── backend/                  # API, core logic, DB, data fusion, services
├── frontend/                 # UI, state management, client services (lib/)
├── ml_compute/               # AI models, weights, training scripts
│   ├── anomaly_detection/
│   ├── metabolic_risk/
│   ├── vision/
│   └── training/
├── monitoring/               # Drift dashboard, log management, tests
├── data/                     # Raw, processed, and nutrition DB files
├── shared/                   # Cross-module schemas (e.g., meal.py)
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## Contributing

1. Fork the repository and create a feature branch from `main`.
2. Follow the existing module boundary conventions — do not import across module boundaries except through `shared/`.
3. All ML model changes must include updated evaluation metrics in the PR description.
4. Run the monitoring test suite before opening a PR: `cd monitoring && pytest tests/`.

---

## License

MIT © Aeterna Contributors. See [LICENSE](./LICENSE) for details.
