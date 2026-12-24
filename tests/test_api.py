import logging

import pytest
from fastapi.testclient import TestClient

from medcite.api import create_app


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline)) as client:
        yield client


def test_ask_numbers_passages_to_match_citations(client, llm):
    llm.reply = "Gout is caused by uric acid crystals in the joints [1]."
    body = client.post("/api/ask", json={"question": "What causes gout?"}).json()
    assert body["status"] == "answered"
    cited = body["passages"][body["sentences"][0]["citations"][0] - 1]
    assert cited["number"] == 1 and "uric acid" in cited["text"]
    assert cited["source"].startswith("National Institute of Diabetes")


@pytest.mark.parametrize("question", ["", "  a  ", "x" * 3001])
def test_bad_questions_are_rejected(client, question):
    assert client.post("/api/ask", json={"question": question}).status_code == 422


def test_search_and_health(client):
    found = client.get("/api/search", params={"q": "animal bite rabies", "limit": 1}).json()
    assert [p["title"] for p in found] == ["Rabies"]
    assert client.get("/api/health").json() == {"status": "ok", "sections": 4, "chunks": 4}


def test_question_text_is_never_logged(client, caplog):
    with caplog.at_level(logging.DEBUG, logger="uvicorn.error"):
        client.get("/api/search", params={"q": "secretcondition"})
    assert "/api/search" in caplog.text and "secretcondition" not in caplog.text
    # Uvicorn's own access log would print the full URL, question included.
    assert logging.getLogger("uvicorn.access").disabled
