import unittest
from unittest.mock import patch

from agents.embeddings import (
    GEMINI_EMBEDDING_2_DEFAULT_BATCH_SIZE,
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


class FakeResponse:
    def __init__(self, status_code=None, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class FakeProviderError(Exception):
    def __init__(self, message, code=None, response=None):
        super().__init__(message)
        self.code = code
        self.response = response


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

    def test_batches_large_document_lists_and_preserves_order(self):
        client = FakeClient()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_size=2,
            batch_delay_seconds=0,
        )

        vectors = embeddings.embed_documents(["first", "second", "third"])

        self.assertEqual(vectors, [[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]])
        calls = client.models.calls
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [content.parts[0]["text"] for content in calls[0]["contents"]],
            ["first", "second"],
        )
        self.assertEqual(
            [content.parts[0]["text"] for content in calls[1]["contents"]],
            ["third"],
        )

    def test_default_batch_size_splits_nav_item_scale_inputs(self):
        client = FakeClient()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_delay_seconds=0,
        )

        vectors = embeddings.embed_documents([f"doc {index}" for index in range(210)])

        self.assertEqual(len(vectors), 210)
        self.assertEqual(embeddings.batch_size, GEMINI_EMBEDDING_2_DEFAULT_BATCH_SIZE)
        self.assertEqual(len(client.models.calls), 14)
        self.assertEqual(len(client.models.calls[0]["contents"]), 16)
        self.assertEqual(len(client.models.calls[-1]["contents"]), 2)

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

    def test_rejects_mismatched_response_count_with_batch_context(self):
        class MismatchedSecondBatchModels(FakeModels):
            def __init__(self):
                super().__init__()
                self.call_count = 0

            def embed_content(self, **kwargs):
                self.call_count += 1
                self.calls.append(kwargs)
                if self.call_count == 2:
                    return FakeResult([])
                embeddings = [
                    FakeEmbedding([float(index), float(index + 1)])
                    for index, _ in enumerate(kwargs["contents"])
                ]
                return FakeResult(embeddings)

        client = FakeClient()
        client.models = MismatchedSecondBatchModels()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_size=2,
            batch_delay_seconds=0,
        )

        with self.assertRaisesRegex(RuntimeError, "batch 2:3 of 3"):
            embeddings.embed_documents(["first doc", "second doc", "third doc"])

    def test_wraps_provider_error_with_batch_context(self):
        class FailingModels(FakeModels):
            def __init__(self):
                super().__init__()
                self.call_count = 0

            def embed_content(self, **kwargs):
                self.call_count += 1
                self.calls.append(kwargs)
                if self.call_count == 2:
                    raise ValueError("provider rejected request")
                embeddings = [
                    FakeEmbedding([float(index), float(index + 1)])
                    for index, _ in enumerate(kwargs["contents"])
                ]
                return FakeResult(embeddings)

        client = FakeClient()
        client.models = FailingModels()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_size=2,
            batch_delay_seconds=0,
        )

        with self.assertRaisesRegex(RuntimeError, "batch 2:3 of 3"):
            embeddings.embed_documents(["first doc", "second doc", "third doc"])

    def test_retries_retryable_provider_error_with_backoff(self):
        class RetryThenSuccessModels(FakeModels):
            def __init__(self):
                super().__init__()
                self.call_count = 0

            def embed_content(self, **kwargs):
                self.call_count += 1
                self.calls.append(kwargs)
                if self.call_count == 1:
                    raise FakeProviderError("Too Many Requests", code=429)
                embeddings = [
                    FakeEmbedding([float(index), float(index + 1)])
                    for index, _ in enumerate(kwargs["contents"])
                ]
                return FakeResult(embeddings)

        sleep_calls = []
        client = FakeClient()
        client.models = RetryThenSuccessModels()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_delay_seconds=0,
            max_retries=2,
            retry_initial_delay_seconds=1,
            retry_max_delay_seconds=10,
            sleep_func=sleep_calls.append,
        )

        vectors = embeddings.embed_documents(["first doc"])

        self.assertEqual(vectors, [[0.0, 1.0]])
        self.assertEqual(len(client.models.calls), 2)
        self.assertEqual(sleep_calls, [1.0])

    def test_uses_retry_after_header_for_retry_delay(self):
        class RetryAfterModels(FakeModels):
            def __init__(self):
                super().__init__()
                self.call_count = 0

            def embed_content(self, **kwargs):
                self.call_count += 1
                self.calls.append(kwargs)
                if self.call_count == 1:
                    raise FakeProviderError(
                        "Too Many Requests",
                        response=FakeResponse(
                            status_code=429,
                            headers={"Retry-After": "3.5"},
                        ),
                    )
                embeddings = [
                    FakeEmbedding([float(index), float(index + 1)])
                    for index, _ in enumerate(kwargs["contents"])
                ]
                return FakeResult(embeddings)

        sleep_calls = []
        client = FakeClient()
        client.models = RetryAfterModels()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_delay_seconds=0,
            max_retries=2,
            retry_initial_delay_seconds=1,
            retry_max_delay_seconds=10,
            sleep_func=sleep_calls.append,
        )

        embeddings.embed_documents(["first doc"])

        self.assertEqual(sleep_calls, [3.5])

    def test_sleeps_between_successful_batches(self):
        sleep_calls = []
        client = FakeClient()
        embeddings = GeminiEmbedding2Embeddings(
            client=client,
            types_module=FakeTypes,
            batch_size=2,
            batch_delay_seconds=0.25,
            sleep_func=sleep_calls.append,
        )

        embeddings.embed_documents(["first doc", "second doc", "third doc"])

        self.assertEqual(len(client.models.calls), 2)
        self.assertEqual(sleep_calls, [0.25])

    def test_create_embeddings_routes_to_gemini_embedding_2(self):
        created = {}

        class FakeGeminiEmbeddings:
            def __init__(
                self,
                model,
                api_key,
                batch_size,
                batch_delay_seconds,
                max_retries,
                retry_initial_delay_seconds,
                retry_max_delay_seconds,
            ):
                created["model"] = model
                created["api_key"] = api_key
                created["batch_size"] = batch_size
                created["batch_delay_seconds"] = batch_delay_seconds
                created["max_retries"] = max_retries
                created["retry_initial_delay_seconds"] = retry_initial_delay_seconds
                created["retry_max_delay_seconds"] = retry_max_delay_seconds

        with (
            patch(
                "agents.embeddings.GeminiEmbedding2Embeddings",
                FakeGeminiEmbeddings,
            ),
            patch("agents.embeddings.CONFIG.GOOGLE_API_KEY", "test-google-key"),
            patch("agents.embeddings.CONFIG.GEMINI_EMBEDDING_2_BATCH_SIZE", 7),
            patch(
                "agents.embeddings.CONFIG.GEMINI_EMBEDDING_2_BATCH_DELAY_SECONDS",
                0.25,
            ),
            patch("agents.embeddings.CONFIG.GEMINI_EMBEDDING_2_MAX_RETRIES", 4),
            patch(
                "agents.embeddings.CONFIG.GEMINI_EMBEDDING_2_RETRY_INITIAL_DELAY_SECONDS",
                1.5,
            ),
            patch(
                "agents.embeddings.CONFIG.GEMINI_EMBEDDING_2_RETRY_MAX_DELAY_SECONDS",
                9.0,
            ),
        ):
            result = create_embeddings("gemini-embedding-2")

        self.assertIsInstance(result, FakeGeminiEmbeddings)
        self.assertEqual(
            created,
            {
                "model": "gemini-embedding-2",
                "api_key": "test-google-key",
                "batch_size": 7,
                "batch_delay_seconds": 0.25,
                "max_retries": 4,
                "retry_initial_delay_seconds": 1.5,
                "retry_max_delay_seconds": 9.0,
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
