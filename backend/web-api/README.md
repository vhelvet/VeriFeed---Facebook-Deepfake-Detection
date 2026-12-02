# VeriFeed Web API (`backend/web-api/`)

Django REST API behind the VeriFeed website in [`frontend/`](../../frontend): user accounts with e-mailed one-time
codes, optional two-step verification, profiles, and the review/feedback system for the extension. Deployed on Railway
(`Procfile`, `railway.json`). Part of [VeriFeed](../../README.md).

## Features

- **Accounts:** registration, JWT access/refresh tokens (SimpleJWT), profile view/update, profile-picture upload and
  removal, logout.
- **Verification codes:** request, verify and resend 6-digit codes by e-mail (SendGrid). Users can turn two-step
  verification on or off.
- **Reviews:** 1–5 star reviews per service, one per user per service. Only the author can edit or delete a review.
  Also “helpful” votes, quick reviews, per-service rating summaries and per-user statistics.
- **Feedback:** signed-in users can send free-text feedback to the team.

## Tech stack

Python · Django 5.2 · Django REST Framework · SimpleJWT · django-cors-headers · SendGrid · Pillow · WhiteNoise ·
Gunicorn · MySQL (Railway) / SQLite (local)

## API overview

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| POST | `/api/accounts/register/` | — | Create an account |
| POST | `/api/token/` · `/api/token/refresh/` | — | Obtain / refresh a JWT |
| POST | `/api/accounts/request-otp/` · `verify-otp/` · `resend-otp/` | — | E-mailed one-time codes |
| POST | `/api/accounts/toggle-2fa/` | JWT | Turn two-step verification on or off |
| GET, PUT, PATCH | `/api/accounts/profile/` | JWT | View or update your profile |
| POST · DELETE | `/api/accounts/upload-profile-picture/` · `remove-profile-picture/` | JWT | Profile picture |
| GET, POST | `/api/reviews/` | JWT to post | List or create reviews |
| PATCH, DELETE | `/api/reviews/<id>/` | Author | Edit or delete your review |
| POST | `/api/reviews/<id>/helpful/` | JWT | Toggle a “helpful” vote |
| GET | `/api/services/<name>/summary/` | — | Rating summary for a service |
| POST | `/api/feedback/` | JWT | Send feedback |

## Run locally

```bash
cd backend/web-api
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver                           # http://127.0.0.1:8000
```

With no environment variables set, the API uses a local SQLite database. See `.env.example` for MySQL, SendGrid
and production settings.

## Tests

```bash
python manage.py test
```

7 API tests cover registration, JWT login, review permissions and validation, and feedback. CI runs them from
`.github/workflows/web-api.yml`.

## Contributors

Christina Esico ([@christinaesico456](https://github.com/christinaesico456)) built most of this API. Angel Melindo
([@vhelvet](https://github.com/vhelvet)) contributed. History imported from `christinaesico456/VeriFeed-Backend`,
with secrets, database files and uploaded photos removed.
