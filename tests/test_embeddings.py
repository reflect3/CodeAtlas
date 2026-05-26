import unittest
from unittest.mock import patch

from agents.embeddings import (
    GEMINI_EMBEDDING_2_MODEL,
    GeminiEmbedding2Embeddings,
    create_embeddings,
)


class FakePart:
    @classmethod
    def from_text(cls, text: str):
        return {"text": text}


class FakeContent:
    def __init__(self, parts):
        self.parts = parts


class FakeTypes:
    Part = FakePart
    Content = FakeContent


class FakeEmbedding:
    def __init__(self, values):
        self.values = values


class FakeResult:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        embeddings = [
            FakeEmbedding([float(index), float(index + 1)])
            for index, _ in enumerate(kwargs["contents"])
        ]
        return FakeResult(embeddings)


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


class GeminiEmbedding2EmbeddingsTest(unittest.TestCase):
    def test_embeds_each_document_as_separate_content(self):
        client = FakeClient()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
        )

        vectors = embeddings.embed_documents(["first doc", "second doc"])

        self.assertEqual(vectors, [[0.0, 1.0], [1.0, 2.0]])
        call = client.models.calls[0]
        self.assertEqual(call["model"], GEMINI_EMBEDDING_2_MODEL)
        self.assertNotIn("config", call)
        self.assertEqual(
            [content.parts[0]["text"] for content in call["contents"]],
            ["first doc", "second doc"],
        )

    def test_embed_query_uses_single_document_embedding(self):
        client = FakeClient()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
        )

        vector = embeddings.embed_query("how does retrieval work?")

        self.assertEqual(vector, [0.0, 1.0])
        call = client.models.calls[0]
        self.assertEqual(
            [content.parts[0]["text"] for content in call["contents"]],
            ["how does retrieval work?"],
        )

    def test_rejects_missing_google_api_key(self):
        with self.assertRaisesRegex(ValueError, "GOOGLE_API_KEY"):
            GeminiEmbedding2Embeddings(api_key="")

        with self.assertRaisesRegex(ValueError, "GOOGLE_API_KEY"):
            GeminiEmbedding2Embeddings(api_key="your_google_api_key_here")

    def test_rejects_mismatched_response_count(self):
        class MismatchedModels(FakeModels):
            def embed_content(self, **kwargs):
                self.calls.append(kwargs)
                return FakeResult([FakeEmbedding([1.0, 2.0])])

        client = FakeClient()
        client.models = MismatchedModels()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
        )

        with self.assertRaisesRegex(RuntimeError, "response count"):
            embeddings.embed_documents(["first doc", "second doc"])

    def test_create_embeddings_routes_to_gemini_embedding_2(self):
        created = {}

        class FakeGeminiEmbeddings:
            def __init__(self, model, api_key):
                created["model"] = model
                created["api_key"] = api_key

        with (
            patch(
                "agents.embeddings.GeminiEmbedding2Embeddings",
                FakeGeminiEmbeddings,
            ),
            patch("agents.embeddings.CONFIG.GOOGLE_API_KEY", "test-google-key"),
        ):
            result = create_embeddings("gemini-embedding-2")

        self.assertIsInstance(result, FakeGeminiEmbeddings)
        self.assertEqual(
            created,
            {
                "model": "gemini-embedding-2",
                "api_key": "test-google-key",
            },
        )

    def test_create_embeddings_routes_other_models_to_huggingface(self):
        created = {}

        class FakeHuggingFaceEmbeddings:
            def __init__(self, model_name):
                created["model_name"] = model_name

        with patch(
            "agents.embeddings.HuggingFaceEmbeddings",
            FakeHuggingFaceEmbeddings,
        ):
            result = create_embeddings("sentence-transformers/all-MiniLM-L6-v2")

        self.assertIsInstance(result, FakeHuggingFaceEmbeddings)
        self.assertEqual(
            created,
            {
                "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            },
        )


if __name__ == "__main__":
    unittest.main()
