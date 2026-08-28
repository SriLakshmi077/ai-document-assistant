import pytest
import io
from fastapi.testclient import TestClient
from rag_backend.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "docs_url" in data


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "total_documents_indexed" in data
    assert "embedding_provider" in data


def test_upload_text_and_query_flow():
    # 1. Reset first
    client.post("/api/reset")

    # 2. Upload file
    file_content = b"Artificial Intelligence and RAG systems help retrieve relevant knowledge accurately."
    files = {"files": ("test_doc.txt", file_content, "text/plain")}
    upload_res = client.post("/api/upload", files=files)
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    assert upload_data["total_chunks_created"] > 0
    assert "test_doc.txt" in upload_data["uploaded_files"]

    # 3. List documents
    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    docs_data = docs_res.json()
    assert len(docs_data) == 1
    assert docs_data[0]["filename"] == "test_doc.txt"

    # 4. Query supported question
    query_payload = {"query": "What do RAG systems help retrieve?", "top_k": 2}
    query_res = client.post("/api/query", json=query_payload)
    assert query_res.status_code == 200
    query_data = query_res.json()
    assert query_data["is_supported"] is True
    assert len(query_data["citations"]) > 0

    # 5. Clean up delete
    del_res = client.delete("/api/documents/test_doc.txt")
    assert del_res.status_code == 200


def test_empty_query_bad_request():
    response = client.post("/api/query", json={"query": "   "})
    assert response.status_code == 422 or response.status_code == 400
