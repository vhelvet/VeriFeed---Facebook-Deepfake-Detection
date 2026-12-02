# VeriFeed: packaged release (`archive/2025-11-release/`)

Packaged release (November 2025) of the VeriFeed Chrome extension (Manifest V3) and its Flask detection API, with the extension and
the backend split into separate folders. See the [main README](../../README.md) for the architecture, model and documentation.

```
extension/        Chrome extension: scripts/ (content, popup, auth, background, nlg), styles/, assets/
backend/src/      Flask API (app.py) and key generator (keys.py)
```

## Run locally

```bash
cd archive/2025-11-release/backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/keys.py            # generate keys, then put them in backend/.env (see .env.example)
python src/app.py             # http://localhost:5000
```

Put the same `API_KEY` in `extension/scripts/auth.js`, then load `archive/2025-11-release/extension/` from `chrome://extensions`
(Developer mode → Load unpacked).

> **Not included:** `extension/manifest.json` and this build's model checkpoint (`backend/src/app.py` expects
> `backend/models/model_acc_89.05_epoch21_20251110_213016.pt`). Both were stored with Git LFS and their contents are no longer available on GitHub. Restore them from
> a local copy, or use the working extension in [`extension/`](../../extension) and the API in
> [`backend/detection-api/`](../../backend/detection-api).
