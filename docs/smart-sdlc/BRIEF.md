# Smart SDLC implementation brief: Deepfake Image Detector

Exported from the Smart SDLC platform (project *deepfake image detection using AI*). Everything here was approved in the platform: Requirements v1, Design v1, Code review v1, Tests v2, Deployment v2 (NO-GO, score 47, approved with accepted risks). Baseline commit: `8405422`.

**Goal:** implement the approved requirements following the approved design, so that the next Smart SDLC cycle (re-analyse in Development → regenerate and run tests → deployment check) moves from NO-GO towards GO.

## Files in this folder

| File | Contents |
|---|---|
| `requirements.v1.json` | All 16 approved requirements with category and quality data |
| `design.v1.json` | Full approved design: architecture, tech stack, data model, API, classes, sequences, deployment, SQL schema |
| `diagrams.v1.md` | The approved diagrams as Mermaid (architecture, ER, class, use case, activity, DFD, deployment, sequences) |
| `test-cases.v1.json` | 19 acceptance test cases (TC-1…TC-19) linked to requirements |
| `findings.v1.json` | 211 open code-review findings (63 critical/high), sorted by severity |
| `../../tests/smart-sdlc/*.test.js` | The generated automated tests (Jest). **All currently fail.** |

## Requirements (approved v1)

| ID | Priority | Requirement |
|---|---|---|
| FR-1 | High | The system shall allow users to upload an image file from local storage on desktop or mobile devices, accepting JPEG, PNG, and WebP formats up to 10 MB in size, and display the uploaded image on screen within 1 second of selection. |
| FR-2 | High | The system shall provide a camera capture option that accesses the device camera with user permission, captures a still image, and displays the captured image on screen within 2 seconds of capture. |
| FR-3 | High | The system shall display a clearly labeled 'Check Image' button that initiates deepfake analysis when pressed, and show a processing indicator with animated progress within 500 milliseconds of button press. |
| FR-4 | High | The system shall classify the analyzed image into exactly one of four categories: 'Likely Real', 'Likely AI-Generated', 'Likely Edited', or 'Result Unclear', and display the classification result within 10 seconds of analysis start for images up to 10 MB. |
| FR-5 | High | The system shall display a confidence score as a percentage (0-100%) alongside the classification result, where scores below 60% automatically trigger the 'Result Unclear' classification. |
| FR-6 | Medium | The system shall generate and display a visual heatmap overlay on the analyzed image highlighting suspicious regions with red color intensity proportional to anomaly probability, and provide a plain-language explanation of findings using non-technical terms. |
| FR-7 | Medium | The system shall maintain a local-only history of the last 50 analyzed images with their results, timestamps, and confidence scores, accessible via a history panel, and allow users to delete individual entries or clear the entire history. |
| FR-8 | High | The system shall allow users to remove the currently displayed image and return to the initial upload/capture state with a single 'Clear' button click, resetting all analysis results. |
| FR-9 | High | The system shall validate uploaded files and display a specific error message 'Unsupported file format. Please upload JPEG, PNG, or WebP images under 10 MB.' when file type or size constraints are violated. |
| NFR-1 | High | The system shall complete deepfake analysis and display results within 10 seconds for 95% of images up to 10 MB on a standard broadband connection (minimum 10 Mbps downstream). |
| NFR-2 | High | The system shall achieve WCAG 2.1 AA compliance for all user-facing interfaces, including keyboard navigation, screen reader compatibility, color contrast ratios of at least 4.5:1, and text resizing up to 200% without loss of functionality. |
| NFR-3 | High | The system shall encrypt all image data in transit using TLS 1.3 with AES-256-GCM cipher suites and ensure no persistent server-side storage of user images beyond the active analysis session, verified by annual third-party penetration testing. |
| NFR-4 | High | The system shall render and function correctly on Chrome, Firefox, Safari, and Edge browsers (latest two versions each) across Windows 10+, macOS 11+, iOS 15+, and Android 11+ with responsive layouts adapting to viewports from 320px to 1920px width. |
| NFR-5 | Medium | The system shall reject corrupted or non-image files with a specific error message within 2 seconds of upload attempt, and log validation failures for monitoring without storing the rejected file content. |
| NFR-6 | High | The system shall default to 'Result Unclear' classification when model confidence falls below 60%, and maintain a false positive rate below 5% for 'Likely Real' classifications on a benchmark dataset of 10,000 verified authentic images. |
| NFR-7 | High | The system shall ensure all uploaded images are processed client-side or transmitted via encrypted HTTPS/TLS 1.3 connections, never stored on servers beyond the analysis session, and never used for model training without explicit user consent. |

## Design summary (approved v1)

- **Style:** Client-Server. A web-based client-server system where a React frontend handles image upload, camera capture, and result display, while a modular backend (API gateway + inference service) performs validation, deepfake analysis, and audit logging. History is stored locally in the browser to maximize privacy.
- **Frontend:** React, TypeScript, Vite, Tailwind CSS
- **Backend:** Python, FastAPI, Uvicorn, TensorFlow/PyTorch
- **Database:** PostgreSQL
- **Infrastructure/DevOps:** Docker, GitHub Actions, AWS ECS/Fargate or similar, Nginx
- **Testing:** Jest, React Testing Library, PyTest, Cypress
- **Database:** PostgreSQL: Structured audit logs with timestamps, error codes, and request metadata require relational integrity and efficient querying for monitoring dashboards.
- **Entities:** User, ValidationLog, ModelVersion, BenchmarkRun, ConsentLog
- **API endpoints:**
  - `POST /api/auth/register`: Register a new user
  - `POST /api/auth/login`: Authenticate user and return JWT
  - `POST /api/images/upload`: Upload image file for analysis (FR-1, FR-9)
  - `POST /api/detection/analyze`: Run deepfake detection on uploaded image (FR-3, FR-4, FR-5, FR-6, NFR-1, NFR-6)
  - `GET /api/model/version`: Get currently deployed model version (NFR-6)
  - `POST /api/consent`: Record user consent for model training (NFR-7)
  - `GET /api/validation-logs`: Retrieve validation failure logs (admin) (NFR-5)
  - `POST /api/benchmark/run`: Trigger benchmark run on verified dataset (admin) (NFR-6)
  - `GET /api/benchmark/runs`: List benchmark runs with results (admin) (NFR-6)
  - `DELETE /api/images/:id`: Delete uploaded image and temporary data (FR-8)

See `design.v1.json` / `diagrams.v1.md` for fields, sequences and the deployment layout.

## What the code currently does (code review summary)

The repository implements a basic deepfake detection frontend with React/Vite/Tailwind and an Express.js backend that shells out to a Python inference script. Core analysis flow works (upload → analyze → display heatmap), but most functional requirements are incomplete (no camera capture, no history, no 4-category classification, no 'Result Unclear' logic, wrong error messages) and the architecture deviates significantly from the approved design (Express instead of FastAPI, no PostgreSQL, no auth, no consent, missing endpoints). Non-functional requirements are largely unaddressed in code.

The repository has two apps:
- **Python** (root): `src/` model, dataset, training, evaluation, features (ELA/LBP heatmap), predict; `scripts/app.py` (Gradio UI), `scripts/run.py` (CLI). Trained binary weights in `models/best_model.pth`.
- **MERN** (`deepfake-mern/`): React + Vite + Tailwind client and an Express server that calls `server/model/predict.py`.

## Deployment blockers to clear

- **3 critical finding(s) still open** (Code review): Model loading lacks error handling for missing/corrupted files (scripts/run.py:121); Evaluation implements binary classification but requirements specify 4-category classification (src/evaluate.py:1); Model architecture supports only binary classification but requirements mandate 4-category output (src/model.py:36)
- **High-priority requirement(s) fail their tests: FR-1, FR-4, FR-5, FR-8, FR-9, NFR-3, NFR-4** (Testing): FR-1: 2 failing test(s) confirmed as code bugs; FR-4: 5 failing test(s) confirmed as code bugs; FR-5: 2 failing test(s) confirmed as code bugs; FR-8: 1 failing test(s) confirmed as code bugs; FR-9: 3 failing test(s) confirmed as code bugs; NFR-3: 4 failing test(s) confirmed as code bugs; NFR-4: 2 failing test(s) confirmed as code bugs
- **High-priority requirement(s) not implemented: FR-2** (Code review): FR-2: The system shall provide a camera capture option that accesses the device camera with user permission, captures a still image, and displays the captured image on screen within 2 seconds of capture.

## Critical and high findings

- `scripts/run.py:121` [critical] Model loading lacks error handling for missing/corrupted files
- `src/evaluate.py:1` [critical] Evaluation implements binary classification but requirements specify 4-category classification
- `src/model.py:36` [critical] Model architecture supports only binary classification but requirements mandate 4-category output
- `deepfake-mern/client/src/App.jsx:60` [high] Hardcoded HTTP localhost URL for model metrics fetch
- `deepfake-mern/client/src/App.jsx:88` [high] No client-side file validation before upload (FR-1, FR-9)
- `deepfake-mern/client/src/App.jsx:112` [high] Label mapping does not match required four categories (FR-4)
- `deepfake-mern/client/src/components/AnalysisReport.jsx:207` [high] Unused parameters and variables
- `deepfake-mern/client/src/components/AnalysisReport.jsx:211` [high] Missing automatic 'Result Unclear' for confidence < 60%
- `deepfake-mern/client/src/components/AnalysisReport.jsx:250` [high] Tooltip not keyboard accessible (WCAG 2.1 AA)
- `deepfake-mern/client/src/components/AnalysisReport.jsx:312` [high] Heatmap and explanations don't meet FR-6 requirements
- `deepfake-mern/client/src/components/AnalyzeSection.jsx:114` [high] Missing client-side file validation for size and format
- `deepfake-mern/server/model/predict.py:8` [high] Unable to import 'cv2'
- `deepfake-mern/server/model/predict.py:37` [high] Hardcoded repository path assumption breaks in containerized/production deployments
- `deepfake-mern/server/model/predict.py:48` [high] No error handling around predictor calls; crashes produce invalid JSON for Express
- `scripts/app.py:25` [high] Unable to import 'gradio'
- `scripts/app.py:34` [high] Hardcoded absolute Windows model path prevents portability and leaks local filesystem info
- `scripts/app.py:56` [high] FR-4 violated: Only binary classification instead of required four categories
- `scripts/app.py:118` [high] FR-1 and FR-9 violated: No file type/size validation on upload
- `scripts/app.py:190` [high] Binding to all interfaces (0.0.0.0) without authentication exposes service publicly
- `scripts/run.py:54` [high] Hardcoded Windows-specific default paths break cross-platform support
- `scripts/run.py:78` [high] Unable to import 'torch'
- `scripts/run.py:118` [high] Unable to import 'torch'
- `scripts/run.py:143` [high] Predict mode validates argument presence but not file existence or format
- `scripts/run.py:174` [high] Subprocess launch of Gradio app ignores failures (check=False)
- `src/dataset.py:24` [high] Unable to import 'cv2'
- `src/dataset.py:25` [high] Unable to import 'torch'
- `src/dataset.py:26` [high] Unable to import 'torch.utils.data'
- `src/dataset.py:36` [high] ALLOWED_EXTENSIONS missing WebP support required by FR-1 and FR-9
- `src/dataset.py:163` [high] Fallback returns zeros tensor with label 0 (Real), poisoning training data
- `src/evaluate.py:22` [high] Unable to import 'torch'
- `src/evaluate.py:24` [high] Unable to import 'cv2'
- `src/evaluate.py:25` [high] Unable to import 'matplotlib'
- `src/evaluate.py:27` [high] Unable to import 'matplotlib.pyplot'
- `src/evaluate.py:28` [high] Unable to import 'seaborn'
- `src/evaluate.py:100` [high] Hardcoded absolute Windows paths in save_path defaults
- `src/evaluate.py:404` [high] Unsafe torch.load() without weights_only=True allows arbitrary code execution
- `src/features.py:18` [high] WebP support not guaranteed with cv2.imread
- `src/features.py:33` [high] No validation of file format, size, or corruption in _load_image
- `src/features.py:265` [high] Manual LBP fallback implementation uses triple-nested Python loops causing severe performance degradation
- `src/model.py:30` [high] Unable to import 'torch'
- …and 23 more in `findings.v1.json`

## Acceptance: the generated tests

Run locally from the repo root (no install needed beyond Node):

```bash
npx --yes jest@29.7.0 --config "{}" --rootDir . tests/smart-sdlc
```

The tests read source files and check for required behaviour (labels, messages, thresholds, no hardcoded paths, safe `torch.load`, etc.). Make them pass **by implementing the behaviour for real**: never add dead strings or comments just to satisfy a regex. Do not edit the tests; if one is wrong or conflicts with a decision below, stop and tell the user.

## Decisions to confirm with the user before coding

1. **4 categories (FR-4) with a binary dataset.** `Dataset/` only has `real/` and `fake/`, and the trained weights are 1-output. A true 4-class model (`num_classes=4`, which `model_requirements.test.js` expects) needs labelled *AI-generated* and *edited* images and retraining. Recommended: keep the trained binary network as the fake-probability signal and add a decision layer: confidence < 0.60 → *Result Unclear*; fake with manipulation concentrated in regions (ELA/heatmap) → *Likely Edited*; fake and global → *Likely AI-Generated*; otherwise *Likely Real*. Then `num_classes=4` in `model.py` is only correct if a 4-class head is actually trained, so ask the user which way to go.
2. **Which app is the product.** The design (React frontend + API + inference service) matches `deepfake-mern/`. The generated tests check the Python Gradio app. Recommended: implement the requirements in both, sharing the Python inference/decision code, with the MERN app as the main UI.
3. **Design scope that is heavy for a demo:** PostgreSQL audit log, TypeScript, user accounts/JWT (for NFR-7 consent), TLS 1.3. Recommended: implement them in a light form (e.g. audit log table + consent flag; TLS documented in deployment config), and confirm with the user.

## Rules

- Work on a feature branch (e.g. `feature/sdlc-v1-requirements`), commit in small steps, and only push when the user asks.
- Do not commit `.env` files or secrets. Two hardcoded secrets were found in `deepfake-mern/client`; move them to env variables.
- Keep `models/best_model.pth` loading working (use `torch.load(..., weights_only=True)`).
- Replace hardcoded `F:/Dataset` and `f:/CV_CP/...` paths with arguments, env vars or paths relative to the repo.
- When done, tell the user to open Smart SDLC → Development → *Re-analyse* on the new commit, then regenerate and run the tests.
