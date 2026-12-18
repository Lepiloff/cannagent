import asyncio
import os
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.db.database import SessionLocal
from app.api import chat, health, strains
from app.core.logging import setup_logging
from app.core.metrics import MetricsMiddleware, get_metrics
from app.core.rate_limiter import rate_limit_handler
from app.core.cache import get_redis
from app.core.llm_registry import get_llm_registry
from app.core.taxonomy_init import initialize_taxonomy_system

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)
APP_VERSION = "1.0.1"


def _warm_taxonomy():
    # Requests create their own DB-bound cache and matcher on the chat DB thread.
    # Release the startup connection even if warming one of the languages fails.
    with SessionLocal() as db_session:
        initialize_taxonomy_system(db_session, get_redis(), warm_cache=True)


def _warm_llm():
    # Construct the process-local clients only. Do not send a prompt or fetch
    # tokenizer data over the network during readiness.
    get_llm_registry().get_default_llm()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan event handler"""
    # Startup
    logger.info("🚀 Starting AI Budtender application...")

    try:
        await asyncio.to_thread(_warm_taxonomy)
    except Exception as e:
        logger.warning("Taxonomy startup failed (%s)", type(e).__name__)

    if os.getenv("WARM_LLM_CLIENTS", "true").lower() in {"true", "1", "yes", "on"}:
        try:
            await asyncio.to_thread(_warm_llm)
        except Exception as e:
            logger.warning("LLM startup failed (%s), will retry on demand", type(e).__name__)

    logger.info("✅ Application startup complete")

    yield

    # Shutdown (if needed)
    logger.info("👋 Shutting down application...")

# Create FastAPI application
app = FastAPI(
    lifespan=lifespan,
    title=os.getenv('PROJECT_NAME', 'AI Budtender'),
    version=APP_VERSION,
    description="AI Budtender - Smart assistant for cannabis product selection",
    openapi_url=f"{os.getenv('API_V1_STR', '/api/v1')}/openapi.json",
    docs_url=f"{os.getenv('API_V1_STR', '/api/v1')}/docs",
    redoc_url=f"{os.getenv('API_V1_STR', '/api/v1')}/redoc"
)

# Add middlewares
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add metrics middleware
enable_metrics = os.getenv('ENABLE_METRICS', 'true').lower() == 'true'
if enable_metrics:
    app.add_middleware(MetricsMiddleware)

# Add rate limiting
rate_limit_requests = int(os.getenv('RATE_LIMIT_REQUESTS', '100'))
rate_limit_period = int(os.getenv('RATE_LIMIT_PERIOD', '60'))
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[f"{rate_limit_requests}/{rate_limit_period}minute"]
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_handler)

# Include routers
api_v1_str = os.getenv('API_V1_STR', '/api/v1')
app.include_router(
    chat.router,
    prefix=f"{api_v1_str}/chat",
    tags=["chat"]
)

app.include_router(
    health.router,
    prefix=f"{api_v1_str}",
    tags=["health"]
)

app.include_router(
    strains.router,
    prefix=f"{api_v1_str}/strains", 
    tags=["strains"]
)

# Add metrics endpoint
if enable_metrics:
    app.add_api_route("/metrics", get_metrics, methods=["GET"], tags=["monitoring"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Budtender API", 
        "version": APP_VERSION,
        "docs": f"{api_v1_str}/docs",
        "metrics": "/metrics" if enable_metrics else None
    }


if __name__ == "__main__":
    import uvicorn
    debug = os.getenv('DEBUG', 'false').lower() == 'true'
    uvicorn.run(app, host="0.0.0.0", port=8000, debug=debug) 
