"""Local-only media analysis service."""

from functools import lru_cache
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from assets import ASSETS, ROOT, SAMPLE, valid
from media import MAX_BYTES, inspect_media

app = FastAPI(title="DeepFake Sentinel", version="1.0.0")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)
slot = BoundedSemaphore(1)


@app.middleware("http")
async def local(request: Request, call_next):
    if request.method == "POST":
        if request.headers.get("origin") not in (
            None,
            str(request.base_url).rstrip("/"),
        ):
            return JSONResponse({"detail": "Use the local dashboard."}, 403)
        if int(request.headers.get("content-length", "0")) > MAX_BYTES + 1048576:
            return JSONResponse({"detail": "File exceeds 80 MiB."}, 413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@lru_cache(maxsize=1)
def demo():
    if not valid(SAMPLE, ASSETS[SAMPLE][1]):
        raise HTTPException(
            404, "Sample missing. Run python assets.py or upload a file."
        )
    return inspect_media("NASA sample · astronaut.png", SAMPLE.read_bytes())


def guarded(fn):
    if not slot.acquire(blocking=False):
        raise HTTPException(429, "An analysis is in progress. Retry shortly.")
    try:
        return fn()
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(
            400, "Could not process this file. Check the format and try again."
        ) from e
    finally:
        slot.release()


@app.get("/api/demo")
def example():
    return guarded(demo)


@app.post("/api/analyze")
def analyze(
    file: UploadFile, samples: int = Query(12, ge=2, le=32), explain: bool = True
):
    return guarded(
        lambda: inspect_media(
            file.filename or "upload", file.file.read(MAX_BYTES + 1), samples, explain
        )
    )


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8003)
