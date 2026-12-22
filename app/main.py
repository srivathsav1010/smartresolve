from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.database import init_db
from app.routers import collaboration, admin, analytics, auth, drafts, engage, gate, kb, tickets, triage, workflow


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # Load the AI engines once at start-up so the first ticket is not slow.
    # A problem here never stops the server: ticket creation falls back safely.
    try:
        from app.ai.embeddings import get_embedder
        from app.ai.priority import get_priority_service
        from app.ai.sentiment import get_sentiment_service

        get_priority_service()
        get_sentiment_service()
        get_embedder()
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: AI engines not loaded at start-up: {exc}")
    try:
        from app.database import SessionLocal
        from app.services.canned import ensure_defaults

        with SessionLocal() as db:
            ensure_defaults(db)  # demo reply templates, only the first time
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not add the demo reply templates: {exc}")
    import asyncio

    from app.routers.engage import SHUTDOWN, install_shutdown_hook

    SHUTDOWN.clear()
    install_shutdown_hook()  # so open live-notification streams do not block Ctrl+C

    from app.services.sla import sla_loop

    task = asyncio.create_task(sla_loop())  # SLA warnings/breach alerts, assignment of waiting tickets
    yield
    task.cancel()


app = FastAPI(title="SmartResolve", version=__version__, lifespan=lifespan)

# Private API responses must not survive a change of account on a shared laptop.
@app.middleware("http")
async def private_responses(request, call_next):
    response = await call_next(request)
    if "authorization" in request.headers or request.url.path.startswith("/auth/"):
        response.headers["Cache-Control"] = "private, no-store"
    return response


app.include_router(auth.router)
app.include_router(tickets.router)
app.include_router(collaboration.router)
app.include_router(drafts.router)
app.include_router(kb.router)
app.include_router(gate.router)
app.include_router(workflow.router)
app.include_router(engage.router)
app.include_router(analytics.router)
app.include_router(triage.router)
app.include_router(admin.router)


STATIC_DIR = Path(__file__).parent / "static"


class RevalidatedStatic(StaticFiles):
    """Static files that the browser re-checks on every load (cheap 304 answers), so a new release shows up at once."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/assets", RevalidatedStatic(directory=STATIC_DIR / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health", tags=["system"])
def health():
    from app.ai.embeddings import get_embedder
    from app.ai.priority import get_priority_service
    from app.ai.sentiment import get_sentiment_service

    return {
        "status": "ok",
        "module": 9,
        "version": __version__,
        "priority_engine": get_priority_service().name,
        "sentiment_engine": get_sentiment_service().name,
        "embedding_engine": get_embedder().name,
    }


@app.get("/health/llm", tags=["system"])
def health_llm():
    """Is Ollama running and is the model installed? (Does not generate anything.)"""
    from app.ai.llm import get_llm

    info = get_llm().status()
    return {key: info[key] for key in ("reachable", "installed", "model") if key in info}
