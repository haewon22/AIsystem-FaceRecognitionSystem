from __future__ import annotations

import subprocess
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np

TRITON_HTTP_PORT = 8000
TRITON_GRPC_PORT = 8001
TRITON_METRICS_PORT = 8002

FR_MODEL_NAME = "fr_model"
FR_VERSION = "1"
FR_INPUT_NAME = "input.1"
FR_OUTPUT_NAME = "683"
FR_IMAGE_SIZE = (112, 112)

DET_MODEL_NAME = "face_detector"
DET_VERSION = "1"
DET_INPUT_NAME = "input.1"
DET_IMAGE_SIZE = (640, 640)

DET_SCORE_NAMES = ["448", "471", "494"]
DET_BBOX_NAMES = ["451", "474", "497"]
DET_LANDM_NAMES = ["454", "477", "500"]


def prepare_fr_repository(model_repo: Path) -> None:
    model_dir = model_repo / FR_MODEL_NAME / FR_VERSION
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "model.onnx"
    config_path = model_dir.parent / "config.pbtxt"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing ONNX model at {model_path}")

    config_text = textwrap.dedent(
        f"""
        name: "{FR_MODEL_NAME}"
        platform: "onnxruntime_onnx"
        max_batch_size: 0
        default_model_filename: "model.onnx"
        input [
          {{
            name: "{FR_INPUT_NAME}"
            data_type: TYPE_FP32
            dims: [1, 3, {FR_IMAGE_SIZE[1]}, {FR_IMAGE_SIZE[0]}]
          }}
        ]
        output [
          {{
            name: "{FR_OUTPUT_NAME}"
            data_type: TYPE_FP32
            dims: [1, 512]
          }}
        ]
        instance_group [
          {{ kind: KIND_CPU }}
        ]
        """
    ).strip() + "\n"

    config_path.write_text(config_text)
    print(f"[triton] Prepared FR config at {config_path}")


def prepare_detector_repository(model_repo: Path) -> None:
    model_dir = model_repo / DET_MODEL_NAME / DET_VERSION
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "model.onnx"
    config_path = model_dir.parent / "config.pbtxt"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing ONNX model at {model_path}")

    config_text = textwrap.dedent(
        f"""
        name: "{DET_MODEL_NAME}"
        platform: "onnxruntime_onnx"
        max_batch_size: 0
        default_model_filename: "model.onnx"
        input [
          {{
            name: "{DET_INPUT_NAME}"
            data_type: TYPE_FP32
            dims: [1, 3, {DET_IMAGE_SIZE[0]}, {DET_IMAGE_SIZE[1]}]
          }}
        ]
        output [
          {{ name: "448", data_type: TYPE_FP32, dims: [12800, 1] }},
          {{ name: "471", data_type: TYPE_FP32, dims: [3200, 1] }},
          {{ name: "494", data_type: TYPE_FP32, dims: [800, 1] }},
          {{ name: "451", data_type: TYPE_FP32, dims: [12800, 4] }},
          {{ name: "474", data_type: TYPE_FP32, dims: [3200, 4] }},
          {{ name: "497", data_type: TYPE_FP32, dims: [800, 4] }},
          {{ name: "454", data_type: TYPE_FP32, dims: [12800, 10] }},
          {{ name: "477", data_type: TYPE_FP32, dims: [3200, 10] }},
          {{ name: "500", data_type: TYPE_FP32, dims: [800, 10] }}
        ]
        instance_group [
          {{ kind: KIND_CPU }}
        ]
        """
    ).strip() + "\n"

    config_path.write_text(config_text)
    print(f"[triton] Prepared Detector config at {config_path}")


def start_triton_server(model_repo: Path) -> Any:
    triton_bin = subprocess.run(
        ["which", "tritonserver"], capture_output=True, text=True
    ).stdout.strip()
    if not triton_bin:
        raise RuntimeError("Could not find `tritonserver` binary in PATH.")

    cmd = [
        triton_bin,
        f"--model-repository={model_repo}",
        f"--http-port={TRITON_HTTP_PORT}",
        f"--grpc-port={TRITON_GRPC_PORT}",
        f"--metrics-port={TRITON_METRICS_PORT}",
        "--allow-http=true",
        "--allow-grpc=true",
        "--allow-metrics=true",
        "--log-verbose=1",
    ]

    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    print(f"[triton] Starting Triton server with command: {' '.join(cmd)}")
    time.sleep(3)
    return process


def stop_triton_server(server_handle: Any) -> None:
    if server_handle is None:
        return

    server_handle.terminate()
    try:
        server_handle.wait(timeout=10)
        print("[triton] Triton server stopped.")
    except subprocess.TimeoutExpired:
        server_handle.kill()
        print("[triton] Triton server killed after timeout.")


def create_triton_client(url: str) -> Any:
    try:
        from tritonclient import http as httpclient
    except ImportError as exc:
        raise RuntimeError(
            "tritonclient[http] is required; install from requirements.txt"
        ) from exc

    client = httpclient.InferenceServerClient(url=url, verbose=False)
    if not client.is_server_live():
        raise RuntimeError(f"Triton server at {url} is not live.")
    return client


def run_fr_inference(client: Any, image_bytes: bytes) -> np.ndarray:
    try:
        from PIL import Image
        from tritonclient import http as httpclient
        from io import BytesIO
    except ImportError as exc:
        raise RuntimeError("Pillow, numpy, and tritonclient[http] are required.") from exc

    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB").resize(FR_IMAGE_SIZE)
        np_img = np.asarray(img, dtype=np.float32) / 255.0

    np_img = np.transpose(np_img, (2, 0, 1))
    batch = np.expand_dims(np_img, axis=0)

    infer_input = httpclient.InferInput(FR_INPUT_NAME, batch.shape, "FP32")
    infer_input.set_data_from_numpy(batch)

    infer_output = httpclient.InferRequestedOutput(FR_OUTPUT_NAME)
    resp = client.infer(
        model_name=FR_MODEL_NAME,
        inputs=[infer_input],
        outputs=[infer_output],
    )
    return resp.as_numpy(FR_OUTPUT_NAME)


def run_det_inference(
    client: Any,
    image_bytes: bytes,
    return_meta: bool = False,
):
    try:
        from PIL import Image
        from tritonclient import http as httpclient
        from io import BytesIO
    except ImportError as exc:
        raise RuntimeError("Pillow, numpy, and tritonclient[http] are required.") from exc

    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        padded, r, (pad_x, pad_y), (w0, h0) = _letterbox_pil(
            img, (DET_IMAGE_SIZE[1], DET_IMAGE_SIZE[0])
        )
        np_img = np.asarray(padded, dtype=np.float32)

    np_img = (np_img - 127.5) / 128.0

    np_img = np.transpose(np_img, (2, 0, 1))
    batch = np.expand_dims(np_img, axis=0).astype(np.float32)

    infer_input = httpclient.InferInput(DET_INPUT_NAME, batch.shape, "FP32")
    infer_input.set_data_from_numpy(batch)

    outputs = []
    for name in DET_SCORE_NAMES + DET_BBOX_NAMES + DET_LANDM_NAMES:
        outputs.append(httpclient.InferRequestedOutput(name))

    resp = client.infer(
        model_name=DET_MODEL_NAME,
        inputs=[infer_input],
        outputs=outputs,
    )

    scores_list = [resp.as_numpy(name) for name in DET_SCORE_NAMES]
    bboxes_list = [resp.as_numpy(name) for name in DET_BBOX_NAMES]
    landms_list = [resp.as_numpy(name) for name in DET_LANDM_NAMES]

    if return_meta:
        meta = {
            "scale": r,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "orig_w": w0,
            "orig_h": h0,
        }
        return scores_list, bboxes_list, landms_list, meta

    return scores_list, bboxes_list, landms_list


def _letterbox_pil(
    img: "Image.Image",
    new_size=(640, 640),
) -> Tuple["Image.Image", float, Tuple[int, int], Tuple[int, int]]:
    from PIL import Image

    w0, h0 = img.size
    new_w, new_h = new_size

    r = min(new_w / w0, new_h / h0)
    rw, rh = int(round(w0 * r)), int(round(h0 * r))

    img_resized = img.resize((rw, rh))

    dw = new_w - rw
    dh = new_h - rh
    left = dw // 2
    top = dh // 2

    padded = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    padded.paste(img_resized, (left, top))

    return padded, r, (left, top), (w0, h0)