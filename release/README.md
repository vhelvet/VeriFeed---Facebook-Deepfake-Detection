# VeriFeed Browser Extension

Packaged release of the VeriFeed Chrome extension (Manifest V3) and its Flask detection API, with the extension and
the backend split into separate folders. Development history, the model code and full documentation are in the main
repository: **[VeriFeed: Deepfake Detection for Facebook Videos](https://github.com/vhelvet/VeriFeed---Facebook-Deepfake-Detection)**.

```
extension/        Chrome extension: scripts/ (content, popup, auth, background, nlg), styles/, assets/
backend/src/      Flask API (app.py) and key generator (keys.py)
backend/models/   ResNeXt-50 + BiLSTM checkpoint (Git LFS)
```

## Run locally

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/keys.py            # generate keys, then put them in backend/.env (see .env.example)
python src/app.py             # http://localhost:5000
```

Put the same `API_KEY` in `extension/scripts/auth.js`, then load `extension/` from `chrome://extensions`
(Developer mode → Load unpacked).

> **Known issue:** `extension/manifest.json` was committed as a Git LFS pointer, so a fresh clone does not contain the
> real manifest. Re-commit it as a regular file (it is not listed in `.gitattributes`) before loading the extension.
