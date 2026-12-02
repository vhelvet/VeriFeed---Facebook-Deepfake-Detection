# VeriFeed detection API (`backend/detection-api/`)

Flask service that classifies frames sent by the [extension](../../extension) as REAL or FAKE with a ResNeXt-50 +
bidirectional LSTM model. This is the version deployed on Railway (`Procfile` runs it with Waitress; `Dockerfile` also provided).

## Endpoints

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| GET | `/health` | — | Server and model status |
| POST | `/auth/token` | API key | Exchange the API key for a JWT |
| POST | `/predict` | JWT | Classify a sequence of base64 frames |
| POST | `/frame_analyze` | JWT | Analyze individual frames |
| GET | `/model/info` | JWT | Model details |
| POST | `/model/reload` | Admin key | Reload the model (disabled unless `ALLOW_MODEL_RELOAD=true`) |

Security: API-key → JWT authentication, rate limiting (Flask-Limiter), request-size and frame-count limits, base64
validation, configurable CORS origins. In production the keys must come from the environment.

## Run locally

```bash
cd backend/detection-api
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # includes PyTorch CPU and face_recognition (needs CMake + a C++ compiler)
python src/keys.py                       # generate keys, then fill in .env (see .env.example)
python src/app.py                        # http://localhost:5000
```

The model checkpoint is downloaded from `MODEL_URL` at startup, or loaded from `models/`.

## Folders

```
src/        app.py (the API), keys.py (key generator)
models/     checkpoint location and its confusion matrix
scripts/    manual checks against a running server: test_api.py, test_auth.py, test_security.py
legacy/     earlier versions of the API (app*.py, secured.py) and their deployment files
```
