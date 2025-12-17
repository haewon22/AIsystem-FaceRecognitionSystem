import logging
import os
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4
from datetime import datetime

from fastapi import FastAPI, File, HTTPException, UploadFile

from pipeline import (
    calculate_face_similarity_with_debug,
    calculate_face_similarity,
    get_embedding_from_image,
)
from triton_service import (
    TRITON_HTTP_PORT,
    create_triton_client,
    prepare_fr_repository,
    prepare_detector_repository,
    start_triton_server,
    stop_triton_server,
)

MODEL_REPO = Path(__file__).parent / "model_repository"
DEBUG_DIR = Path(os.getenv("DEBUG_DIR", "/app/debug_outputs"))
DEBUG_SAVE = os.getenv("DEBUG_SAVE", "0") == "1"

app = FastAPI(
    title="FR Triton API",
    description="Minimal FastAPI wrapper around Triton Inference Server for FR embeddings.",
    version="0.1.0",
)

_server_handle: Optional[Any] = None
_triton_client: Optional[Any] = None
logger = logging.getLogger("fr_triton_app")


def _save_debug_images(prefix: str, debug: dict):
    from io import BytesIO
    from PIL import Image

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid4().hex[:8]
    base = f"{ts}_{prefix}_{uid}"

    det_overlay = debug.get("det_input_overlay_bytes")
    if det_overlay:
        Image.open(BytesIO(det_overlay)).convert("RGB").save(
            DEBUG_DIR / f"{base}_det_overlay.png"
        )

    orig_overlay = debug.get("orig_overlay_bytes")
    if orig_overlay:
        Image.open(BytesIO(orig_overlay)).convert("RGB").save(
            DEBUG_DIR / f"{base}_orig_overlay.png"
        )

    aligned_bytes = debug.get("aligned_bytes")
    if aligned_bytes:
        Image.open(BytesIO(aligned_bytes)).convert("RGB").save(
            DEBUG_DIR / f"{base}_aligned.png"
        )

    used_alignment = debug.get("used_alignment", None)
    if used_alignment is not None:
        (DEBUG_DIR / f"{base}_used_alignment.txt").write_text(str(bool(used_alignment)))


@app.on_event("startup")
def startup_event() -> None:
    """
    Prepare the Triton model repo, launch the server, and create an HTTP client.
    """
    global _server_handle, _triton_client
    if os.getenv("SKIP_TRITON"):
        logger.warning("SKIP_TRITON is set; FastAPI will run without Triton. Endpoints will return 503.")
        return

    try:
        prepare_fr_repository(MODEL_REPO)
        prepare_detector_repository(MODEL_REPO)
        _server_handle = start_triton_server(MODEL_REPO)
        _triton_client = create_triton_client(f"localhost:{TRITON_HTTP_PORT}")
    except FileNotFoundError as exc:
        logger.error("Model repository missing required ONNX/model files: %s", exc)
    except Exception as exc:
        logger.exception("Failed to start Triton: %s", exc)


@app.on_event("shutdown")
def shutdown_event() -> None:
    """Stop the Triton server when the FastAPI app shuts down."""
    global _server_handle
    stop_triton_server(_server_handle)
    _server_handle = None


@app.get("/health", tags=["Health"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/embedding", tags=["Face Recognition"])
async def embedding(
    image: UploadFile = File(..., description="Face image to embed")
) -> dict[str, Any]:
    """
    Extract face embedding from a single image.
    Performs face detection, alignment, and returns a 512-dimensional embedding vector.
    """
    if _triton_client is None:
        raise HTTPException(status_code=503, detail="Triton client is not initialized.")

    content = await image.read()

    try:
        emb = get_embedding_from_image(_triton_client, content, conf_thresh=0.5)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return {"embedding": emb.tolist()}


@app.post("/face-similarity", tags=["Face Recognition"])
async def face_similarity(
    image_a: UploadFile = File(..., description="First face image"),
    image_b: UploadFile = File(..., description="Second face image"),
) -> dict[str, Any]:
    """
    Compare two face images and return cosine similarity score.
    Performs face detection and alignment on both images before comparison.
    """
    if _triton_client is None:
        raise HTTPException(status_code=503, detail="Triton client is not initialized.")

    content_a, content_b = await image_a.read(), await image_b.read()

    try:
        if DEBUG_SAVE:
            score, dbg_a, dbg_b = calculate_face_similarity_with_debug(
                _triton_client, content_a, content_b, conf_thresh=0.5
            )
            _save_debug_images("A", dbg_a)
            _save_debug_images("B", dbg_b)
        else:
            score = calculate_face_similarity(_triton_client, content_a, content_b)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Similarity failed: {exc}") from exc

    return {"similarity": score}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=3000, reload=False)