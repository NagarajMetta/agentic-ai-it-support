from unittest.mock import Mock, patch

import pytest

from app.ingestion.chroma_store import ChromaStore
from app.ingestion.document_loader import DocumentLoader, LoadedDocument
from app.ingestion.ingest_knowledge_base import KnowledgeBaseIngestion
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.text_chunker import TextChunker


def test_document_loader_discovers_supported_markdown_files(tmp_path):
    (tmp_path / "it").mkdir()
    (tmp_path / "hr").mkdir()
    (tmp_path / "it" / "password_reset.md").write_text(
        "Reset your password.",
        encoding="utf-8",
    )
    (tmp_path / "hr" / "leave_policy.md").write_text(
        "Record leave in the HR portal.",
        encoding="utf-8",
    )
    (tmp_path / "it" / "ignored.txt").write_text(
        "Not Markdown.",
        encoding="utf-8",
    )

    documents = DocumentLoader(tmp_path).load_documents()

    assert [document.source for document in documents] == [
        "hr/leave_policy.md",
        "it/password_reset.md",
    ]
    assert all(isinstance(document, LoadedDocument) for document in documents)
    assert documents[0].category == "hr"
    assert documents[0].filename == "leave_policy.md"


def test_document_loader_missing_directory_raises(tmp_path):
    loader = DocumentLoader(tmp_path / "missing")

    with pytest.raises(FileNotFoundError, match="Knowledge base not found"):
        loader.load_documents()


def test_document_loader_skips_empty_markdown(tmp_path):
    (tmp_path / "it").mkdir()
    (tmp_path / "it" / "empty.md").write_text("   ", encoding="utf-8")
    (tmp_path / "it" / "password_reset.md").write_text(
        "Reset your password.",
        encoding="utf-8",
    )

    documents = DocumentLoader(tmp_path).load_documents()

    assert [document.source for document in documents] == [
        "it/password_reset.md"
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "  First line  \r\n\r\n\r\n\tSecond line\t  ",
            "First line\n\n    Second line",
        ),
        ("", ""),
        (None, ""),
    ],
)
def test_text_cleaner_normalizes_supported_content(text, expected):
    assert TextCleaner.clean(text) == expected


def test_chunker_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="chunk_size"):
        TextChunker(chunk_size=0)
    with pytest.raises(ValueError, match="cannot be negative"):
        TextChunker(chunk_overlap=-1)
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        TextChunker(chunk_size=100, chunk_overlap=100)


def test_chunker_returns_empty_for_empty_text():
    assert TextChunker(chunk_size=100, chunk_overlap=10).chunk_text("") == []
    assert TextChunker(chunk_size=100, chunk_overlap=10).chunk_text("   ") == []


def test_chunker_preserves_paragraph_and_overlap_behavior():
    chunker = TextChunker(chunk_size=18, chunk_overlap=5)

    chunks = chunker.chunk_text("alpha beta gamma\n\ndelta epsilon")

    assert chunks
    assert all(chunk.strip() for chunk in chunks)
    assert any("alpha" in chunk for chunk in chunks)
    assert any("epsilon" in chunk for chunk in chunks)


def test_large_paragraph_is_split_within_chunk_size():
    chunker = TextChunker(chunk_size=12, chunk_overlap=3)

    chunks = chunker.chunk_text(
        "one two three four five six"
    )

    assert chunks
    assert all(len(chunk) <= 12 for chunk in chunks)


def test_deterministic_chunk_id_is_repeatable():
    source = "it/password_reset.md"

    first = KnowledgeBaseIngestion.generate_chunk_id(source, 3)
    second = KnowledgeBaseIngestion.generate_chunk_id(source, 3)

    assert first == second
    assert first.endswith("-chunk-00003")
    assert len(first.split("-chunk-", 1)[0]) == 16


def test_chroma_store_upsert_uses_collection():
    collection = Mock()
    with patch("app.ingestion.chroma_store.chromadb.PersistentClient") as client:
        client.return_value.get_or_create_collection.return_value = collection
        store = ChromaStore(persist_directory="/tmp/test-vector-store")

        store.upsert_documents(
            ids=["chunk-1"],
            texts=["Password reset guidance."],
            embeddings=[[0.1, 0.2]],
            metadatas=[{"category": "it", "source": "it/password_reset.md"}],
        )

    collection.upsert.assert_called_once_with(
        ids=["chunk-1"],
        documents=["Password reset guidance."],
        embeddings=[[0.1, 0.2]],
        metadatas=[{"category": "it", "source": "it/password_reset.md"}],
    )


def test_chroma_store_rejects_mismatched_upsert_arrays():
    collection = Mock()
    with patch("app.ingestion.chroma_store.chromadb.PersistentClient") as client:
        client.return_value.get_or_create_collection.return_value = collection
        store = ChromaStore(persist_directory="/tmp/test-vector-store")

        with pytest.raises(ValueError, match="same length"):
            store.upsert_documents(
                ids=["chunk-1"],
                texts=["text", "extra text"],
                embeddings=[[0.1]],
                metadatas=[{"category": "it"}],
            )

    collection.upsert.assert_not_called()


def test_chroma_store_source_lookup_and_deleted_source_cleanup():
    collection = Mock()
    collection.get.return_value = {
        "ids": ["chunk-1", "chunk-2"],
    }
    with patch("app.ingestion.chroma_store.chromadb.PersistentClient") as client:
        client.return_value.get_or_create_collection.return_value = collection
        store = ChromaStore(persist_directory="/tmp/test-vector-store")

        ids = store.get_ids_by_source("it/password_reset.md")

    assert ids == ["chunk-1", "chunk-2"]
    collection.get.assert_called_once_with(
        where={"source": "it/password_reset.md"},
        include=["metadatas"],
    )

    collection.reset_mock()
    store.delete_by_source("it/deleted.md")
    collection.delete.assert_called_once_with(where={"source": "it/deleted.md"})


def test_ingestion_pipeline_upserts_metadata_and_removes_stale_data():
    document = LoadedDocument(
        content="First paragraph.\r\n\r\nSecond paragraph.",
        source="it/password_reset.md",
        category="it",
        filename="password_reset.md",
    )

    with (
        patch(
            "app.ingestion.ingest_knowledge_base.DocumentLoader"
        ) as loader_class,
        patch(
            "app.ingestion.ingest_knowledge_base.EmbeddingService"
        ) as embedding_class,
        patch(
            "app.ingestion.ingest_knowledge_base.ChromaStore"
        ) as store_class,
    ):
        loader_class.return_value.load_documents.return_value = [document]
        embedding_service = Mock()
        embedding_service.generate_embeddings.return_value = [
            [0.1, 0.2],
            [0.3, 0.4],
        ]
        embedding_class.return_value = embedding_service
        store = Mock()
        store.get_ids_by_source.return_value = [
            "stale-chunk",
            KnowledgeBaseIngestion.generate_chunk_id(
                "it/password_reset.md",
                0,
            ),
        ]
        store.get_all_sources.return_value = {
            "it/password_reset.md",
            "hr/deleted.md",
        }
        store.get_count.return_value = 2
        store_class.return_value = store

        ingestion = KnowledgeBaseIngestion(
            chunk_size=30,
            chunk_overlap=10,
        )
        ingestion.ingest()

    texts = [
        "First paragraph.",
        "paragraph.\n\nSecond paragraph.",
    ]
    ids = [
        KnowledgeBaseIngestion.generate_chunk_id(
            "it/password_reset.md",
            index,
        )
        for index in range(2)
    ]
    metadatas = [
        {
            "category": "it",
            "source": "it/password_reset.md",
            "filename": "password_reset.md",
            "chunk_index": 0,
        },
        {
            "category": "it",
            "source": "it/password_reset.md",
            "filename": "password_reset.md",
            "chunk_index": 1,
        },
    ]

    embedding_service.generate_embeddings.assert_called_once()
    embedded_chunks = embedding_service.generate_embeddings.call_args.args[0]
    assert embedded_chunks == texts
    store.upsert_documents.assert_called_once_with(
        ids=ids,
        texts=texts,
        embeddings=[[0.1, 0.2], [0.3, 0.4]],
        metadatas=metadatas,
    )
    store.delete_by_ids.assert_called_once_with(["stale-chunk"])
    store.delete_by_source.assert_called_once_with("hr/deleted.md")


def test_ingestion_with_no_documents_is_a_safe_noop():
    with (
        patch(
            "app.ingestion.ingest_knowledge_base.DocumentLoader"
        ) as loader_class,
        patch(
            "app.ingestion.ingest_knowledge_base.EmbeddingService"
        ),
        patch(
            "app.ingestion.ingest_knowledge_base.ChromaStore"
        ) as store_class,
    ):
        loader_class.return_value.load_documents.return_value = []
        store = Mock()
        store_class.return_value = store

        KnowledgeBaseIngestion().ingest()

    store.upsert_documents.assert_not_called()
    store.delete_by_ids.assert_not_called()
    store.delete_by_source.assert_not_called()
