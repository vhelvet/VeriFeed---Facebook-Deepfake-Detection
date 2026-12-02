# VeriFeed website (`frontend/`)

Vue 3 landing site and account portal for VeriFeed: what the extension does and how it works, install steps, a demo
video, FAQ and contact, plus sign-up / login (with OTP e-mail verification), profile pictures and user feedback. It talks to the
Django API in [`../backend/web-api`](../backend/web-api).

**Stack:** Vue 3 · Vite · Pinia · Axios · Tailwind CSS · Builder.io

## Run locally

```bash
cd frontend
cp .env.example .env      # points the site at the local web API (http://127.0.0.1:8000)
npm install
npm run dev               # http://localhost:5173
```

Without `.env`, the site falls back to the team's hosted API URL in `src/services/api.js`.

## Structure

```
src/components/   Hero, Features, HowItWorks, Video, Install, FAQ, About, Contacts, Footer,
                  LoginModal, SignUpModal, OTPInput, FeedbackModal, FeedbackList, Layout
src/services/     API client (api.js)
src/stores/       Pinia stores
public/           images and demo videos
```
