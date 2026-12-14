"""Tests for hybrid retrieval (Qdrant + FTS5 + RRF), filtering, and multimodal RAG streaming."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.models.schemas import RetrievedChunk
from backend.retrieval.hybrid import reciprocal_rank_fusion
from backend.tests.test_ingestion import MockProvider, _create_sample_image


def test_rrf_merges_dense_and_bm25_ranks() -> None:
    dense = [
        RetrievedChunk(
            chunk_id="c1",
            file_path="/a.md",
            rel_path="a.md",
            filename="a.md",
            file_type=".md",
            file_category="text",
            location="Section 1",
            breadcrumb="[File: a.md | Location: Section 1]",
            content="alpha",
            snippet="alpha",
            score=0.9,
        ),
        RetrievedChunk(
            chunk_id="c2",
            file_path="/b.md",
            rel_path="b.md",
            filename="b.md",
            file_type=".md",
            file_category="text",
            location="Section 1",
            breadcrumb="[File: b.md | Location: Section 1]",
            content="beta",
            snippet="beta",
            score=0.8,
        ),
    ]
    bm25 = [
        RetrievedChunk(
            chunk_id="c2",
            file_path="/b.md",
            rel_path="b.md",
            filename="b.md",
            file_type=".md",
            file_category="text",
            location="Section 1",
            breadcrumb="[File: b.md | Location: Section 1]",
            content="beta",
            snippet="beta",
            score=4.5,
        ),
    ]
    fused = reciprocal_rank_fusion(dense, bm25, k=60)
    assert fused[0].chunk_id == "c2"
    assert fused[0].dense_rank == 2
    assert fused[0].bm25_rank == 1


def test_hybrid_retrieval_with_filters_and_multimodal_rag(tmp_path: Path) -> None:
    target_dir = tmp_path / "workspace"
    sub_fin = target_dir / "finance"
    sub_eng = target_dir / "engineering"
    sub_fin.mkdir(parents=True)
    sub_eng.mkdir(parents=True)

    img_path = sub_eng / "gateway.png"
    _create_sample_image(img_path)
    (sub_fin / "q4.csv").write_text(
        "metric,value\nQ4 Revenue,4200000\n", encoding="utf-8"
    )
    (sub_eng / "design.md").write_text(
        "# Gateway Architecture\n\nAPI Gateway connects directly to local Qdrant.\n",
        encoding="utf-8",
    )

    settings = Settings(data_dir=tmp_path / "data", enable_reranker=False)
    app = create_app(base_settings=settings)
    mock_provider = MockProvider()
    app.state.container._provider_override = mock_provider

    with TestClient(app) as client:
        resp = client.post(
            "/api/sync/scan",
            json={"folder_path": str(target_dir)},
        )
        assert resp.status_code == 200

        # Poll status inside the TestClient's own portal loop
        deadline = time.time() + 15.0
        while time.time() < deadline:
            st = client.get("/api/sync/status").json()
            if not st["is_syncing"] and st["indexed_files"] == 3:
                break
            time.sleep(0.1)
        assert st["indexed_files"] == 3

        # Filter by subfolder = engineering
        search_resp = client.post(
            "/api/search",
            json={
                "query": "API Gateway Qdrant architecture",
                "filters": {"subfolder": "engineering"},
            },
        )
        assert search_resp.status_code == 200
        hits = search_resp.json()
        assert len(hits) >= 1
        assert all(h["rel_path"].startswith("engineering/") for h in hits)
        assert any(h["filename"] == "gateway.png" and h["image_url"] for h in hits)

        # Streaming RAG chat attaches the retrieved image and streams tokens + sources + done
        with client.stream(
            "POST",
            "/api/chat",
            json={"query": "Describe the API Gateway architecture diagram."},
        ) as chat_resp:
            assert chat_resp.status_code == 200
            raw = chat_resp.read().decode("utf-8")
            assert "event: token" in raw
            assert "event: sources" in raw
            assert "gateway.png" in raw
            assert "event: done" in raw

        # Media endpoint serves the indexed image safely and blocks traversal
        media_ok = client.get("/api/media", params={"path": str(img_path)})
        assert media_ok.status_code == 200
        media_blocked = client.get("/api/media", params={"path": str(tmp_path / "outside.png")})
        assert media_blocked.status_code == 403

        # Stopword-heavy BM25 query prioritizes content keywords ("API" + "Gateway")
        bm25_hits = app.state.container.sqlite.search_bm25("WHAT IS API Gateway", top_k=5)
        assert len(bm25_hits) >= 1
        assert "gateway" in bm25_hits[0].content.lower()

        # Switching to a new folder completely isolates results from the previous folder
        folder_b = tmp_path / "folder_b"
        folder_b.mkdir()
        (folder_b / "bayes.md").write_text(
            "# Bayes Theorem\n\nPrior probability represents initial belief before observing evidence.\n",
            encoding="utf-8",
        )
        resp_b = client.post("/api/sync/scan", json={"folder_path": str(folder_b)})
        assert resp_b.status_code == 200
        deadline = time.time() + 15.0
        while time.time() < deadline:
            st_b = client.get("/api/sync/status").json()
            if not st_b["is_syncing"] and st_b["indexed_files"] == 1 and st_b["total_files"] == 1:
                break
            time.sleep(0.1)

        hits_b = client.post("/api/search", json={"query": "WHAT IS Prior probability"}).json()
        assert len(hits_b) == 1
        assert hits_b[0]["filename"] == "bayes.md"
        assert hits_b[0]["score"] > 0.1

        # Delete specific file from index via API (keeps file on disk, purges from index)
        bayes_path = str((folder_b / "bayes.md").resolve())
        del_resp = client.post("/api/files/delete", json={"file_paths": [bayes_path]})
        assert del_resp.status_code == 200
        assert client.get("/api/files").json() == []
        assert (folder_b / "bayes.md").exists()
