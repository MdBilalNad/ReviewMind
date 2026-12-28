from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_positive_review():
    response = client.post(
        "/predict",
        json={"review": "This movie was amazing and fantastic!"}
    )
    assert response.status_code == 200
    assert response.json()["sentiment"] == "Positive"


def test_negative_review():
    response = client.post(
        "/predict",
        json={"review": "This movie was terrible and boring!"}
    )
    assert response.status_code == 200
    assert response.json()["sentiment"] == "Negative"


def test_empty_review():
    response = client.post(
        "/predict",
        json={"review": "   "}
    )
    assert response.status_code == 400