# Gemini Embedding 2 Migration Plan

> Status: implementation applied. `uv.lock` still needs to be refreshed once package index access is available.
> Reconfirmed on 2026-05-25 against local code, `Embeddings.ipynb`, and Google Gemini API docs.

## Goal

Switch the repository RAG embedding model from the current local HuggingFace default to Gemini API `gemini-embedding-2`, following the usage pattern in `Embeddings.ipynb`.

## Current Findings

- [ ] `config.py` currently reads `EMBEDDING_MODEL`, defaulting to `sentence-transformers/all-MiniLM-L6-v2`.
- [ ] `agents/rag_agent.py` currently creates Chroma with `HuggingFaceEmbeddings(model_name=self.embeddings_model_name)`.
- [ ] `.env` and `.env.example` currently set `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`.
- [ ] `Embeddings.ipynb` uses `gemini-embedding-2` through the Gemini API `embed_content` flow.
- [ ] Existing Chroma indexes built with MiniLM are not dimension-compatible with Gemini Embedding 2, so they must use a separate persist directory or be rebuilt.

## Reconfirmation Notes

- [ ] Official Gemini docs list `gemini-embedding-2` as the current multimodal embedding model for text, images, video, audio, and documents.
- [ ] Official Gemini docs show `client.models.embed_content(model="gemini-embedding-2", contents=...)` as the Python SDK usage pattern.
- [ ] Official Gemini docs confirm the default output size is 3072 dimensions, while the current MiniLM model uses a different vector size, so old vectors must not be mixed with Gemini vectors.
- [ ] Official Gemini docs confirm `task_type` is not supported by `gemini-embedding-2`; task intent should be encoded in the text prompt/prefix instead.
- [ ] The locally installed `langchain-google-genai` `GoogleGenerativeAIEmbeddings` wrapper currently prepares requests with a default `task_type`, so it should not be assumed compatible with `gemini-embedding-2` without an explicit test or adapter.
- [ ] For multiple documents, do not pass a plain list of strings to `gemini-embedding-2` if separate vectors are expected. Use separate `Content` objects or individual calls; otherwise multiple inputs can be aggregated into one embedding.

## Proposed Implementation

- [ ] Keep RAG behavior unchanged from the caller perspective.
- [ ] Add a small embedding factory/helper so `RAGAgent` no longer directly hardcodes `HuggingFaceEmbeddings`.
- [ ] Route `gemini-embedding-2` to a Gemini embedding implementation.
- [ ] Continue routing non-Gemini model names to `HuggingFaceEmbeddings`.
- [ ] Use `GOOGLE_API_KEY` for Gemini embeddings even when `LLM_PLATFORM` is not `google`.
- [ ] Avoid passing `task_type` to `gemini-embedding-2`, because the notebook notes that Embedding 2 does not support that parameter.
- [ ] Preserve model-specific Chroma storage so old MiniLM indexes are not mixed with Gemini vectors.
- [ ] Update `.env.example` to show `EMBEDDING_MODEL=gemini-embedding-2`.
- [ ] Update `.env` only after approval, because it may contain local user settings.

## Dependency Check

- [ ] Check whether the installed `langchain-google-genai` embedding wrapper can call `gemini-embedding-2` without unsupported `task_type`.
- [ ] If it cannot, add `google-genai>=1.73.0` as shown in `Embeddings.ipynb`.
- [ ] If `google-genai` is added, implement a minimal LangChain-compatible `Embeddings` adapter with:
  - [ ] `embed_documents(texts: list[str]) -> list[list[float]]`
  - [ ] `embed_query(text: str) -> list[float]`
  - [ ] separate embeddings for each text, using `Content` objects or one request per text
  - [ ] optional task-prefix formatting for retrieval, such as `task: code retrieval | query: ...` for queries and `title: none | text: ...` for documents

## References

- [Gemini API embeddings docs](https://ai.google.dev/gemini-api/docs/embeddings)
- [Gemini API models docs](https://ai.google.dev/gemini-api/docs/models/gemini)
- Local reference: `Embeddings.ipynb`

## Files Expected To Change After Approval

- [ ] `agents/rag_agent.py`
- [ ] `config.py` if extra embedding config is needed
- [ ] `.env.example`
- [ ] `.env` only if approved
- [ ] `pyproject.toml` and `uv.lock` only if a new dependency is required
- [ ] Optional: a new helper module such as `agents/embeddings.py`

## Verification Plan

- [ ] Run a focused import check for the embedding factory/helper.
- [ ] Run a small unit-style smoke test with a fake or mocked Gemini client if possible.
- [ ] Run existing RAG tests that do not require live Gemini network access.
- [ ] If live API verification is approved and `GOOGLE_API_KEY` is valid, test one real embedding call.
- [ ] Confirm Chroma uses a Gemini-specific persist directory and does not reuse old MiniLM vectors.

## Approval Gate

- [ ] Wait for explicit user approval before editing implementation files.
- [ ] Do not install dependencies, rewrite `.env`, rebuild Chroma, or call Gemini API before approval.
