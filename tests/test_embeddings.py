import unittest
from unittest.mock import patch

from agents.embeddings import (
    GEMINI_EMBEDDING_2_DEFAULT_BATCH_SIZE,
    GEMINI_EMBEDDING_2_MODEL,
    GeminiEmbedding2Embeddings,
    create_embeddings,
)
from config import GlobalConfig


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
    def __init__(self, message, code=None, response=None, status=None):
        super().__init__(message)
        self.code = code
        self.response = response
        self.status = status


class FakeModels:
    def __init__(self, label=None, call_log=None):
        self.calls = []
        self.label = label
        self.call_log = call_log

    def _record_call(self, kwargs):
        self.calls.append(kwargs)
        if self.call_log is not None:
            self.call_log.append(self.label)

    def _build_result(self, kwargs):
        embeddings = [
            FakeEmbedding([float(index), float(index + 1)])
            for index, _ in enumerate(kwargs["contents"])
        ]
        return FakeResult(embeddings)

    def embed_content(self, **kwargs):
        self._record_call(kwargs)
        return self._build_result(kwargs)


class FakeClient:
    def __init__(self, label=None, call_log=None):
        self.models = FakeModels(label=label, call_log=call_log)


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

    def test_config_parses_google_api_keys_csv(self):
        with patch.dict(
            "os.environ",
            {
                "LLM_PLATFORM": "ollama",
                "GOOGLE_API_KEY": "single-key-fallback",
                "GOOGLE_API_KEYS": " project-a, project-b ,, project-c ",
            },
            clear=True,
        ):
            config = GlobalConfig()

        self.assertEqual(config.GOOGLE_API_KEY, "single-key-fallback")
        self.assertEqual(
            config.GOOGLE_API_KEYS,
            ["project-a", "project-b", "project-c"],
        )

    def test_project_quota_pool_keys_take_precedence_over_single_fallback(self):
        created_keys = []

        def create_client(key):
            created_keys.append(key)
            return FakeClient()

        GeminiEmbedding2Embeddings(
            api_key="single-key-fallback",
            api_keys=[" project-a ", "", "your_google_api_key_here", "project-b"],
            client_factory=create_client,
            types_module=FakeTypes,
        )

        self.assertEqual(created_keys, ["project-a", "project-b"])

    def test_single_google_api_key_is_fallback_when_project_pool_empty(self):
        created_keys = []

        def create_client(key):
            created_keys.append(key)
            return FakeClient()

        GeminiEmbedding2Embeddings(
            api_key="single-key-fallback",
            api_keys=[],
            client_factory=create_client,
            types_module=FakeTypes,
        )

        self.assertEqual(created_keys, ["single-key-fallback"])

    def test_round_robins_batches_across_project_quota_pool(self):
        call_log = []
        clients = {
            "project-a": FakeClient(label="project-a", call_log=call_log),
            "project-b": FakeClient(label="project-b", call_log=call_log),
        }

        embeddings = GeminiEmbedding2Embeddings(
            api_key="single-key-fallback",
            api_keys=["project-a", "project-b"],
            client_factory=clients.__getitem__,
            types_module=FakeTypes,
            batch_size=1,
            batch_delay_seconds=0,
        )

        vectors = embeddings.embed_documents(["first", "second", "third"])

        self.assertEqual(vectors, [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        self.assertEqual(call_log, ["project-a", "project-b", "project-a"])

    def test_quota_error_cools_project_and_tries_next_available_project(self):
        class ResourceExhaustedModels(FakeModels):
            def embed_content(self, **kwargs):
                self._record_call(kwargs)
                raise FakeProviderError(
                    "quota exhausted",
                    status="RESOURCE_EXHAUSTED",
                )

        call_log = []
        sleep_calls = []
        project_a = FakeClient(label="project-a", call_log=call_log)
        project_a.models = ResourceExhaustedModels(
            label="project-a",
            call_log=call_log,
        )
        project_b = FakeClient(label="project-b", call_log=call_log)
        clients = {"project-a": project_a, "project-b": project_b}
        embeddings = GeminiEmbedding2Embeddings(
            api_keys=["project-a", "project-b"],
            client_factory=clients.__getitem__,
            types_module=FakeTypes,
            batch_delay_seconds=0,
            retry_initial_delay_seconds=10,
            sleep_func=sleep_calls.append,
            time_func=lambda: 0.0,
        )

        vectors = embeddings.embed_documents(["first doc"])

        self.assertEqual(vectors, [[0.0, 1.0]])
        self.assertEqual(call_log, ["project-a", "project-b"])
        self.assertEqual(sleep_calls, [])

    def test_all_projects_limited_uses_backoff_before_retry(self):
        class QuotaOnceModels(FakeModels):
            def __init__(self, label=None, call_log=None):
                super().__init__(label=label, call_log=call_log)
                self.failures_remaining = 1

            def embed_content(self, **kwargs):
                self._record_call(kwargs)
                if self.failures_remaining:
                    self.failures_remaining -= 1
                    raise FakeProviderError("Too Many Requests", code=429)
                return self._build_result(kwargs)

        current_time = 0.0
        sleep_calls = []

        def sleep(seconds):
            nonlocal current_time
            sleep_calls.append(seconds)
            current_time += seconds

        call_log = []
        project_a = FakeClient(label="project-a", call_log=call_log)
        project_a.models = QuotaOnceModels(label="project-a", call_log=call_log)
        project_b = FakeClient(label="project-b", call_log=call_log)
        project_b.models = QuotaOnceModels(label="project-b", call_log=call_log)
        clients = {"project-a": project_a, "project-b": project_b}
        embeddings = GeminiEmbedding2Embeddings(
            api_keys=["project-a", "project-b"],
            client_factory=clients.__getitem__,
            types_module=FakeTypes,
            batch_delay_seconds=0,
            max_retries=2,
            retry_initial_delay_seconds=1,
            retry_max_delay_seconds=10,
            sleep_func=sleep,
            time_func=lambda: current_time,
        )

        vectors = embeddings.embed_documents(["first doc"])

        self.assertEqual(vectors, [[0.0, 1.0]])
        self.assertEqual(sleep_calls, [1.0])
        self.assertEqual(call_log, ["project-a", "project-b", "project-a"])

    def test_persistent_zero_delay_quota_errors_are_bounded_by_retry_budget(self):
        class AlwaysQuotaModels(FakeModels):
            def embed_content(self, **kwargs):
                self._record_call(kwargs)
                raise FakeProviderError(
                    "Too Many Requests",
                    response=FakeResponse(
                        status_code=429,
                        headers={"Retry-After": "0"},
                    ),
                )

        call_log = []
        sleep_calls = []
        project_a = FakeClient(label="project-a", call_log=call_log)
        project_a.models = AlwaysQuotaModels(label="project-a", call_log=call_log)
        project_b = FakeClient(label="project-b", call_log=call_log)
        project_b.models = AlwaysQuotaModels(label="project-b", call_log=call_log)
        clients = {"project-a": project_a, "project-b": project_b}
        embeddings = GeminiEmbedding2Embeddings(
            api_keys=["project-a", "project-b"],
            client_factory=clients.__getitem__,
            types_module=FakeTypes,
            batch_delay_seconds=0,
            max_retries=2,
            retry_initial_delay_seconds=0,
            retry_max_delay_seconds=0,
            sleep_func=sleep_calls.append,
            time_func=lambda: 0.0,
        )

        with self.assertRaisesRegex(RuntimeError, "after 3 attempt"):
            embeddings.embed_documents(["first doc"])

        self.assertEqual(
            call_log,
            [
                "project-a",
                "project-b",
                "project-a",
                "project-b",
                "project-a",
                "project-b",
            ],
        )
        self.assertEqual(sleep_calls, [])

    def test_bad_request_does_not_rotate_project_quota_pool(self):
        class BadRequestModels(FakeModels):
            def embed_content(self, **kwargs):
                self._record_call(kwargs)
                raise FakeProviderError("Bad Request", code=400)

        sleep_calls = []
        call_log = []
        project_a = FakeClient(label="project-a", call_log=call_log)
        project_a.models = BadRequestModels(label="project-a", call_log=call_log)
        project_b = FakeClient(label="project-b", call_log=call_log)
        clients = {"project-a": project_a, "project-b": project_b}
        embeddings = GeminiEmbedding2Embeddings(
            api_keys=["project-a", "project-b"],
            client_factory=clients.__getitem__,
            types_module=FakeTypes,
            batch_delay_seconds=0,
            max_retries=2,
            sleep_func=sleep_calls.append,
        )

        with self.assertRaisesRegex(RuntimeError, "batch 0:1 of 1"):
            embeddings.embed_documents(["first doc"])

        self.assertEqual(call_log, ["project-a"])
        self.assertEqual(project_b.models.calls, [])
        self.assertEqual(sleep_calls, [])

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
                api_keys,
                batch_size,
                batch_delay_seconds,
                max_retries,
                retry_initial_delay_seconds,
                retry_max_delay_seconds,
            ):
                created["model"] = model
                created["api_key"] = api_key
                created["api_keys"] = api_keys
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
            patch(
                "agents.embeddings.CONFIG.GOOGLE_API_KEYS",
                ["project-a", "project-b"],
            ),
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
                "api_keys": ["project-a", "project-b"],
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
