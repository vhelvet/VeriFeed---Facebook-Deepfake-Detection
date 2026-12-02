# VeriFeed Web API

Django REST API behind the **VeriFeed** website: user accounts, profiles and the review/feedback system for the VeriFeed
deepfake-detection browser extension.

Part of the VeriFeed project:
[deepfake detection model + extension](https://github.com/vhelvet/VeriFeed---Facebook-Deepfake-Detection) ·
**web API (this repo)**. The website's Vue.js frontend is in a separate repository.

![CI](https://github.com/vhelvet/officialVeriFeedBackend/actions/workflows/ci.yml/badge.svg)

## Features

- **Accounts:** registration (multipart, with optional profile picture and birthday), JWT access/refresh tokens
  (SimpleJWT), profile view/update, profile-picture upload and removal (5 MB limit, image types only), logout.
- **Reviews:** 1–5 star reviews per service, one review per user per service, edit/delete restricted to the author,
  “helpful” votes, per-service rating summaries and per-user statistics.
- **Feedback:** authenticated users can send free-text feedback to the team.
- **Configuration:** settings come from the environment, so the API runs on SQLite with no setup and on MySQL in deployment.

## Tech stack

Python · Django 5.2 · Django REST Framework · SimpleJWT · django-cors-headers · Pillow · MySQL / SQLite · GitHub Actions

## API overview

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| POST | `/api/accounts/register/` | — | Create an account; returns a JWT pair |
| POST | `/api/token/` · `/api/token/refresh/` | — | Obtain / refresh a JWT |
| GET, PUT, PATCH | `/api/accounts/profile/` | JWT | View or update your profile |
| POST | `/api/accounts/upload-profile-picture/` | JWT | Upload a profile picture |
| DELETE | `/api/accounts/remove-profile-picture/` | JWT | Remove it |
| GET, POST | `/api/reviews/` | JWT to post | List or create reviews |
| PATCH, DELETE | `/api/reviews/<id>/` | Author | Edit or delete your review |
| GET | `/api/reviews/my_reviews/` | JWT | Your reviews |
| POST | `/api/reviews/<id>/helpful/` | JWT | Toggle a “helpful” vote |
| GET | `/api/services/<name>/reviews/` · `/api/services/<name>/summary/` | — | Reviews and rating summary for a service |
| POST | `/api/feedback/` | JWT | Send feedback |

Authenticated requests send `Authorization: Bearer <access token>`.

## Getting started

Requires Python 3.11+.

```bash
git clone https://github.com/vhelvet/officialVeriFeedBackend.git
cd officialVeriFeedBackend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py createsuperuser  # optional, for /admin
python manage.py runserver
```

### Configuration

Copy `.env.example` and export the values. If `DB_NAME` is unset, the API uses a local SQLite file.

| Variable | Purpose |
| --- | --- |
| `DJANGO_SECRET_KEY` | Required outside local development |
| `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS` | Production hardening |
| `CORS_ALLOWED_ORIGINS` | Allowed frontend origins when `DJANGO_DEBUG=False` |
| `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT` | MySQL connection |

## Tests

```bash
python manage.py test
```

7 API tests cover registration, JWT login, review permissions and validation, and feedback. CI runs them on every
push and pull request, together with `manage.py check` and a missing-migrations check.

## Project structure

```
LandingPage/   project settings and URL routing
accounts/      custom user model, registration, JWT login, profile pictures
reviews/       reviews, helpful votes, summaries, feedback
tests/         API tests
```

## Contributors

Built as a team project by Angel Melindo ([@vhelvet](https://github.com/vhelvet)) and Christina Esico
([@christinaesico456](https://github.com/christinaesico456)).

## Possible improvements

- Merge the duplicate quick-review and summary endpoints (`views.py` and `api_views.py`) into one implementation.
- Remove the debugging `test-endpoint/` route.
