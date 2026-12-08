# DeepFake Image Detector

Upload or capture an image and get one of four results (Likely Real, Likely AI-Generated,
Likely Edited, Result Unclear) with a confidence score, a heatmap of the suspicious areas and a
plain-language explanation. Images are analysed in memory and deleted after each analysis.

| Part | Folder | Stack |
|---|---|---|
| Web app | `deepfake-mern/client` | React + Vite |
| API | `deepfake-mern/server` | Node.js / Express, calls the Python model |
| Model and training | `src/`, `scripts/` | PyTorch (EfficientNet-B0 + ELA) |
| Production proxy | `deploy/` | nginx with TLS 1.3 |

## Requirements

- Python 3.11+ and Node.js 20+
- Trained weights at `models/best_model.pth` (not in git; train them or copy them in)

## Configuration

Every setting is listed in [`.env.example`](.env.example). For local development copy the API
settings into `deepfake-mern/server/.env` and the web app settings into
`deepfake-mern/client/.env`:

```bash
cp deepfake-mern/server/.env.example deepfake-mern/server/.env
cp deepfake-mern/client/.env.example deepfake-mern/client/.env
```

Set the same random value as `API_KEY` (server) and `VITE_API_KEY` (client). It is required when
`NODE_ENV=production`.

## Run locally

```bash
# 1. Python model and dependencies
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. API (http://localhost:5000, health check at /health)
cd deepfake-mern/server
npm install
npm start

# 3. Web app (http://localhost:5173), in a second terminal
cd deepfake-mern/client
npm install
npm run dev
```

## Run with Docker

```bash
cp .env.example .env              # then set API_KEY
docker compose up --build         # web app on :5173, API on :5000
```

Production (nginx with HTTPS on ports 80/443):

```bash
docker compose -f docker-compose.prod.yml up -d --build
```

## Tests

```bash
cd deepfake-mern/server && npm test     # API: health, API key, file validation (FR-9)
```

GitHub Actions runs the API tests and the web app build on every push (`.github/workflows/ci.yml`).

## Model scripts

```bash
python scripts/run.py --mode train                       # train on Dataset/real and Dataset/fake
python scripts/run.py --mode evaluate                    # evaluate on the test split
python scripts/run.py --mode predict --image photo.jpg   # one prediction in the terminal
python scripts/run.py --mode app                         # Gradio demo app
```
