import io
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

os.environ["SECRET_KEY"] = "test-secret-citerag"
os.environ["EMBEDDING_BACKEND"] = "tfidf"  # fast offline CI tests without model download
os.environ["AI_PROVIDER"] = "local"
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_db.name}"

from app.main import app  # noqa: E402


class CiteRAGAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = TestClient(app)
        cls.client = cls.ctx.__enter__()
        login = cls.client.post(
            "/api/auth/login",
            json={"email": "demo@citerag.ai", "password": "CiteRAG123!"},
        )
        assert login.status_code == 200, login.text
        cls.headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    @classmethod
    def tearDownClass(cls):
        cls.ctx.__exit__(None, None, None)
        if os.path.exists(_tmp_db.name):
            os.remove(_tmp_db.name)

    def test_health_and_overview(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        ov = self.client.get("/api/overview", headers=self.headers)
        self.assertEqual(ov.status_code, 200)
        self.assertGreaterEqual(ov.json()["documents_count"], 4)
        self.assertGreaterEqual(ov.json()["eval_cases_count"], 8)

    def test_upload_document_and_chunk_inspector(self):
        md_content = (
            "# Vector Indexing Notes\n\n"
            "HNSW builds a multi-layer navigable small world graph for approximate nearest neighbor search.\n\n"
            "Product Quantization compresses float32 vectors into compact byte codes to reduce memory usage."
        ).encode("utf-8")
        res = self.client.post(
            "/api/documents/upload",
            headers=self.headers,
            data={"title": "HNSW Deep Dive", "strategy": "recursive", "chunk_size": "240", "chunk_overlap": "40"},
            files={"file": ("hnsw.md", io.BytesIO(md_content), "text/markdown")},
        )
        self.assertEqual(res.status_code, 201, res.text)
        doc_id = res.json()["id"]

        chunks = self.client.get(f"/api/documents/{doc_id}/chunks", headers=self.headers)
        self.assertEqual(chunks.status_code, 200)
        self.assertGreaterEqual(len(chunks.json()), 1)

        q = self.client.post(
            "/api/query",
            headers=self.headers,
            json={"question": "How does HNSW perform approximate nearest neighbor search?", "mode": "hybrid_rerank", "top_k": 3},
        )
        self.assertEqual(q.status_code, 200, q.text)
        self.assertIn("HNSW Deep Dive", [c["doc_title"] for c in q.json()["citations"]])
        self.assertGreater(q.json()["faithfulness_score"], 0.0)

        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}", headers=self.headers).status_code, 204)

    def test_four_mode_eval_benchmark(self):
        ev = self.client.post("/api/eval/run", headers=self.headers, json={"top_k": 3, "rrf_alpha": 0.5})
        self.assertEqual(ev.status_code, 200, ev.text)
        modes = [m["mode"] for m in ev.json()["results"]]
        self.assertEqual(modes, ["bm25", "dense", "hybrid", "hybrid_rerank"])
        for m in ev.json()["results"]:
            self.assertGreaterEqual(m["hit_rate_at_k"], 0.7)
            self.assertGreater(m["mrr"], 0.0)

    def test_auth_required(self):
        self.assertEqual(self.client.get("/api/overview").status_code, 401)
        self.assertEqual(self.client.post("/api/query", json={"question": "test"}).status_code, 401)


if __name__ == "__main__":
    unittest.main()
