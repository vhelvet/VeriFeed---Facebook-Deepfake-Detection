# VeriFeed: Deepfake Detection for Facebook Videos

VeriFeed is a Chrome extension and Flask API that check videos in the Facebook feed for signs of face-swap deepfakes.
The extension captures frames from a video while you scroll, the API classifies them with a ResNeXt-50 + bidirectional
LSTM model, and the result appears on the post with a plain-language explanation.

Everything for VeriFeed lives in this repository: `frontend/` (website), `backend/` (detection API and website API),
`extension/` (Chrome extension) and `ml/` (model training).

Capstone project by Angel Melindo ([@vhelvet](https://github.com/vhelvet)), Princess Gwenn Destura and Christina Esico, built on the
open-source [Deepfake Detection using Deep Learning](https://github.com/abhijitjadhav1998/Deepfake_detection_using_deep_learning)
project by Abhijit Jadhav et al. (GPL-3.0). See [Acknowledgments](#acknowledgments) for what came from that project.

## Demo

Screen recordings of the extension and website are in the repo:
[VeriFeed Demo.mp4](frontend/public/VeriFeed%20Demo.mp4) ·
[verifeed screen record.mp4](frontend/public/verifeed%20screen%20record.mp4)

## Problem

Deepfake videos spread on social feeds faster than they can be fact-checked, and most viewers have no way to check a video
where they actually see it. VeriFeed puts a detector inside the feed.

## How it works

```
Facebook page                       Chrome extension (MV3)                      Flask API (src/app.py)
─────────────                       ──────────────────────                      ──────────────────────
<video> appears in feed  ──►  MutationObserver finds the video
                              captures frames to <canvas> (JPEG, base64)
                              gets a JWT with its API key            ──►  POST /auth/token
                              sends frames                           ──►  POST /predict
                                                                           validate input (size, count, base64)
                                                                           sample frames → detect & crop faces
                                                                           resize 112×112, normalize
                                                                           ResNeXt-50 features → BiLSTM → softmax
                              shows a REAL / FAKE badge, confidence  ◄──  { prediction, confidence, … }
                              and a template-generated explanation
```

## Features

**Extension (`extension/`)**
- Content script detects videos in the Facebook feed (including ones loaded while scrolling) and samples frames
  from them with a canvas.
- Overlay on each analyzed video shows the verdict and confidence. A template-based natural-language generator turns the
  numbers into a short explanation.
- Popup with an on/off switch, server status and settings. JWT tokens are cached and refreshed
  automatically.

**Detection API (`backend/detection-api/src/app.py`, deployed on Railway)**
- `POST /predict` and `POST /frame_analyze`: frame-sequence classification
- API-key → JWT authentication, admin-only model endpoints, configurable CORS origins
- Rate limiting (Flask-Limiter), request size limits, frame-count limits and base64 validation against abuse
- Face detection and cropping with `face_recognition` before inference, with smart frame sampling for long clips
- All configuration via environment variables (`.env.example`)

**Website (`frontend/`)**
- Vue 3 + Vite + Tailwind landing site: how it works, install guide, demo video, FAQ, and an account area with
  sign-up/login (e-mailed one-time codes), profile pictures and feedback. See [frontend/README.md](frontend/README.md)

**Website API (`backend/web-api/`)**
- Django REST Framework service for the website: JWT accounts, e-mailed one-time codes and optional two-step
  verification (SendGrid), profile pictures, reviews with “helpful” votes, and feedback. Deployed on Railway
- 7 API tests, run by GitHub Actions on every change to `backend/web-api/`. See [backend/web-api/README.md](backend/web-api/README.md)

**Model**
- ResNeXt-50 (ImageNet weights) frame encoder → 2-layer bidirectional LSTM → classifier, 20-frame sequences at 112×112
- Training scripts in `ml/training/` (`train_model7.py`: ResNeXt-50 + 2-layer BiLSTM, 20-frame sequences,
  stratified 70/30 split, up to 40 epochs), with a confusion matrix for every saved checkpoint in
  `ml/training/models4/`, `ml/training/models7-1/` and `ml/training/logs/`
- Training code in `ml/deepfake_detection/` (PyTorch) and notebooks in `ml/notebooks/`, using FaceForensics++,
  Celeb-DF and DFDC data

## Tech stack

Python · PyTorch · torchvision · face_recognition (dlib) · OpenCV · Flask · Flask-Limiter · PyJWT ·
JavaScript (Chrome Extension Manifest V3) · Vue 3 · Vite · Tailwind CSS · HTML/CSS · Django REST Framework · SimpleJWT · MySQL/SQLite · GitHub Actions

## Getting started

### 1. Backend

Requires Python 3.10+ and a C++ build toolchain for `dlib` (CMake + compiler).

```bash
git clone https://github.com/vhelvet/verifeed.git
cd verifeed/backend/detection-api
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/keys.py                                   # prints fresh keys
cp .env.example .env                                 # paste the keys into .env
python src/app.py                                    # http://localhost:5000
```

The API loads `model_acc_91.43_epoch12_20251110_204221.pt`, downloaded from `MODEL_URL` at startup or read from
`models/`. See [backend/detection-api/README.md](backend/detection-api/README.md).

### 2. Extension

1. Put the backend's `API_KEY` in `extension/scripts/auth.js` (`PASTE_YOUR_API_KEY_HERE`). See [extension/README.md](extension/README.md).
2. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and pick the `extension/` folder.
3. Add the extension's ID to `ALLOWED_ORIGINS` in `.env` (`chrome-extension://<id>`) and restart the backend.
4. Open Facebook and play a video.

### 3. Website API

See [backend/web-api/README.md](backend/web-api/README.md): `cd backend/web-api`, `pip install -r requirements.txt`, `python manage.py migrate`, `python manage.py runserver`.

### 4. Website

`cd frontend && cp .env.example .env && npm install && npm run dev`, then open `http://localhost:5173`
(with the website API running). See [frontend/README.md](frontend/README.md).

### 5. API checks

With the server running: `python scripts/test_api.py`, `scripts/test_auth.py`, `scripts/test_security.py` (in `backend/detection-api/`) (set `API_KEY` at the
top of the scripts first). `ml/deepfake_detection/test_basic.py` checks the model package without a server.

## Repository layout

```
frontend/                   VeriFeed website (Vue 3 + Vite): landing page, sign-up/login, feedback
backend/
  detection-api/            Flask detection API (deployed): src/app.py, Dockerfile, Procfile, scripts/, legacy/
  web-api/                  Django REST API for the website (accounts, reviews, feedback) + tests
extension/                  Chrome extension (content script, popup, auth, NLG)
ml/
  deepfake_detection/       PyTorch model, dataset loader, training and prediction code
  training/                 VeriFeed's training scripts (train_model*.py), data collection, confusion matrices
  notebooks/                preprocessing / training / prediction notebooks (from the original project)
  experiments/              Xception backbone experiment checkpoint
docs/
  original-project/         original project's paper, report and poster
archive/
  2025-11-release/          packaged November 2025 build (refactored extension + API)
  original-django-demo/     original project's Django web demo
```

## Limitations

- An API key shipped inside a browser extension can be extracted by anyone who installs it. The key and rate limits
  stop casual misuse; per-user sign-in would be needed for a public release.
- Facebook's page structure changes often, so the video detection in the content script may need updating.
- The model was trained on public research datasets (mostly frontal face-swaps). Accuracy on compressed, cropped or
  non-face-swap social media content will be lower than on held-out test data.

## Acknowledgments

The model architecture, the preprocessing and training notebooks (`ml/notebooks/`), the Django demo app
(`archive/original-django-demo/`) and `docs/original-project/` come from
[abhijitjadhav1998/Deepfake_detection_using_deep_learning](https://github.com/abhijitjadhav1998/Deepfake_detection_using_deep_learning)
by Abhijit Jadhav, Abhishek Patange, Hitendra Patil and Jay Patel. The browser extension, the secured Flask API,
the bidirectional-LSTM variant and the retrained checkpoints were built for VeriFeed.

Licensed under GPL-3.0, the same license as the original project (see [LICENSE](LICENSE)).
