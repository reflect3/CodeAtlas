from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi import HTTPException
from fastapi.staticfiles import StaticFiles
from app.api.router import api_router
from app.models.common import BaseResponse
from app.config import settings
from app.services.generation_task_service import generation_task_service
import logging
import os


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(name)s:%(message)s",
)


class PublishedWikiStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        parts = [part for part in path.replace("\\", "/").split("/") if part]
        if any(part.startswith(".") for part in parts):
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="Repository documentation generation API",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for generated wikis
# Create separate directories for sub and moe modes
wikis_path = os.path.join(os.path.dirname(__file__), ".wikis")
os.makedirs(wikis_path, exist_ok=True)
os.makedirs(os.path.join(wikis_path, "sub"), exist_ok=True)
os.makedirs(os.path.join(wikis_path, "moe"), exist_ok=True)

# Mount sub and moe wiki directories separately
app.mount(
    "/wikis/sub",
    PublishedWikiStaticFiles(directory=os.path.join(wikis_path, "sub")),
    name="wikis-sub",
)
app.mount(
    "/wikis/moe",
    PublishedWikiStaticFiles(directory=os.path.join(wikis_path, "moe")),
    name="wikis-moe",
)

# Include API routes
app.include_router(api_router, prefix=settings.API_PREFIX)


@app.get("/")
async def root() -> BaseResponse:
    return BaseResponse(
        code=200,
        message="Welcome to the CodeAtlas API!",
    )


@app.get("/health")
async def health_check() -> BaseResponse:
    return BaseResponse(
        code=200,
        message="CodeAtlas API is healthy.",
    )


@app.on_event("shutdown")
async def shutdown_generation_tasks() -> None:
    generation_task_service.shutdown()
