"""FastAPI service tests. Uses the module-level app instance (default
TfidfEmbedder + FakeAnswerSynthesizer, no OPENAI_API_KEY in CI/test
environments) so these run offline like the rest of the suite."""

from fastapi.testclient import TestClient

from docrag.api.main import app

client = TestClient(app)


class TestHealthz:
    def test_reports_ok_with_index_stats(self):
        response = client.get("/healthz")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["documents_indexed"] > 0
        assert body["chunks_indexed"] > 0


class TestDocumentsEndpoint:
    def test_lists_all_documents(self):
        response = client.get("/documents")
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == len(body["documents"])
        assert body["count"] > 0
        assert all("document_id" in d and "title" in d for d in body["documents"])


class TestAskEndpoint:
    def test_on_topic_question_returns_grounded_answer_with_citations(self):
        response = client.post(
            "/ask", json={"query": "Quanto costa il canone annuo del conto corrente base?"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["grounded"] is True
        assert body["citations"]

    def test_off_topic_question_is_refused_with_no_citations(self):
        response = client.post("/ask", json={"query": "Come si cucina la carbonara?"})
        body = response.json()
        assert body["grounded"] is False
        assert body["citations"] == []

    def test_missing_query_field_is_a_validation_error_not_a_crash(self):
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_citation_has_document_title_and_snippet(self):
        response = client.post(
            "/ask", json={"query": "Come faccio a presentare un reclamo?"}
        )
        [citation, *_] = response.json()["citations"]
        assert citation["document_title"]
        assert citation["snippet"]
        assert citation["chunk_id"]


class TestConsole:
    def test_serves_the_chat_console_html(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Document Intelligence RAG" in response.text

    def test_serves_static_assets(self):
        response = client.get("/static/app.js")
        assert response.status_code == 200
