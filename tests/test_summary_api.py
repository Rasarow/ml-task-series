import pytest
from fastapi.testclient import TestClient

from ml_tasks.api import app
from ml_tasks.config import SUMMARY_MODEL, SUMMARY_REVISION


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_summarize_uses_the_task_one_model(client):
    text = (
        "The city opened a public library on Monday. It will host free reading "
        "classes for children and lend laptops to residents. The library will "
        "stay open until eight each evening."
    )
    response = client.post("/summarize", json={"text": text})

    assert response.status_code == 200
    result = response.json()
    assert result["summary"].strip()
    assert result["model"] == SUMMARY_MODEL
    assert result["revision"] == SUMMARY_REVISION
    assert 0 < result["input_tokens"] <= 512
    assert 0 < result["generated_tokens"] <= 64


def test_rejects_blank_text(client):
    response = client.post("/summarize", json={"text": " \t\n"})

    assert response.status_code == 422
    assert "must contain text" in response.json()["detail"]


def test_rejects_input_over_the_model_token_limit(client):
    response = client.post("/summarize", json={"text": "library " * 600})

    assert response.status_code == 422
    assert "maximum is 512" in response.json()["detail"]


@pytest.mark.parametrize("max_new_tokens", [15, 257])
def test_rejects_output_length_outside_the_supported_range(client, max_new_tokens):
    response = client.post(
        "/summarize",
        json={"text": "The library opens on Monday.", "max_new_tokens": max_new_tokens},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "max_new_tokens"]
