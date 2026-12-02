# VeriFeed Chrome extension (`extension/`)

Manifest V3 extension that finds videos in the Facebook feed, captures frames, sends them to the
[detection API](../backend/detection-api) and shows the verdict with a plain-language explanation.

```
manifest.json      permissions, content script for facebook.com, API host
popup.html         popup: on/off switch, server status, settings
scripts/content.js finds feed videos (MutationObserver), captures frames on a canvas, shows results
scripts/nlg.js     template-based natural-language explanation of each result
scripts/auth.js    API key → JWT, token caching and refresh
scripts/background.js  settings, server health checks
scripts/popup.js   popup logic
styles/, assets/   styles and logo
```

## Load it

1. Put the backend's `API_KEY` in `scripts/auth.js` (`PASTE_YOUR_API_KEY_HERE`).
2. To use a local backend instead of the deployed one, change the server URL in `scripts/auth.js`,
   `scripts/background.js` and `scripts/popup.js`, and add it to `host_permissions` in `manifest.json`.
3. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and select this folder.
