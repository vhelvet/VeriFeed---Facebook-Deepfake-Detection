"""API tests for the VeriFeed web API.

Run with:  python manage.py test
"""
from django.contrib.auth import get_user_model
from rest_framework.test import APITestCase

from reviews.models import Review

User = get_user_model()
PASSWORD = "Verify!Feed2025"


class AuthTests(APITestCase):
    def test_register_returns_jwt_pair(self):
        res = self.client.post("/api/accounts/register/", {
            "username": "gwenn", "email": "gwenn@example.com", "full_name": "Gwenn D",
            "password": PASSWORD, "confirm_password": PASSWORD,
        }, format="multipart")
        self.assertEqual(res.status_code, 201, res.data)
        self.assertIn("access", res.data)
        self.assertIn("refresh", res.data)

    def test_register_rejects_duplicate_username(self):
        User.objects.create_user(username="gwenn", email="g@example.com", password=PASSWORD)
        res = self.client.post("/api/accounts/register/", {
            "username": "gwenn", "email": "other@example.com", "full_name": "G",
            "password": PASSWORD, "confirm_password": PASSWORD,
        }, format="multipart")
        self.assertEqual(res.status_code, 400)

    def test_profile_requires_token(self):
        self.assertEqual(self.client.get("/api/accounts/profile/").status_code, 401)


class ReviewTests(APITestCase):
    def setUp(self):
        self.ana = User.objects.create_user(username="ana", email="ana@example.com", password=PASSWORD)
        self.ben = User.objects.create_user(username="ben", email="ben@example.com", password=PASSWORD)

    def login(self, username):
        res = self.client.post("/api/token/", {"username": username, "password": PASSWORD})
        self.assertEqual(res.status_code, 200, res.data)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {res.data['access']}")

    def test_reviews_are_public_to_read_but_need_login_to_post(self):
        self.assertEqual(self.client.get("/api/reviews/").status_code, 200)
        res = self.client.post("/api/reviews/", {"service_name": "extension", "rating": 5, "comment": "Great"})
        self.assertEqual(res.status_code, 401)

    def test_create_review_and_rating_bounds(self):
        self.login("ana")
        ok = self.client.post("/api/reviews/", {"service_name": "extension", "rating": 5, "comment": "Great"})
        self.assertEqual(ok.status_code, 201, ok.data)
        listing = self.client.get("/api/reviews/")
        self.assertEqual(listing.status_code, 200)
        rows = listing.data["results"] if isinstance(listing.data, dict) else listing.data
        self.assertEqual(rows[0]["stars_display"], "★★★★★")
        bad = self.client.post("/api/reviews/", {"service_name": "web", "rating": 9, "comment": "?"})
        self.assertEqual(bad.status_code, 400)

    def test_only_author_can_edit_or_delete(self):
        review = Review.objects.create(service_name="extension", user=self.ana, rating=4, comment="Nice")
        self.login("ben")
        self.assertEqual(self.client.patch(f"/api/reviews/{review.id}/", {"rating": 1}).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/reviews/{review.id}/").status_code, 403)
        self.login("ana")
        self.assertEqual(self.client.delete(f"/api/reviews/{review.id}/").status_code, 204)

    def test_feedback_requires_login(self):
        self.assertEqual(self.client.post("/api/feedback/", {"message": "hi"}).status_code, 401)
        self.login("ana")
        self.assertEqual(self.client.post("/api/feedback/", {"message": "Works well"}).status_code, 201)
