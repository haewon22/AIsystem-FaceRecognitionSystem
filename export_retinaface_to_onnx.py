import argparse
from pathlib import Path

import onnx
import torch

from nms import nms  # noqa: F401  # placeholder; intentionally left empty
from retinaface_model import RetinaFace


WEIGHT_URL = "https://github.com/biubug6/Pytorch_Retinaface/releases/download/0.0.1/mobilenet0.25_Final.pth"


def download_weights(dest: Path) -> Path:
    """Download the pretrained MobileNet0.25 RetinaFace weights if missing."""
    if dest.exists():
        print(f"Using existing weights: {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading RetinaFace MobileNet0.25 weights to {dest} ...")
    torch.hub.download_url_to_file(WEIGHT_URL, dest)
    print("Download complete.")
    return dest


def load_weights(model: torch.nn.Module, weights_path: Path) -> None:
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    if isinstance(state, dict):
        state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}

    # ✅ 가능하면 strict=True로 진짜 호환 여부 확인
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys:
        print(f"Missing keys when loading weights: {len(incompatible.missing_keys)}")
    if incompatible.unexpected_keys:
        print(f"Unexpected keys when loading weights: {len(incompatible.unexpected_keys)}")


def export_to_onnx(model: torch.nn.Module, onnx_path: Path, image_size: int, opset: int) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, image_size, image_size)
    dynamic_axes = {
        "input": {0: "batch"},
        "loc": {0: "batch"},
        "conf": {0: "batch"},
        "landms": {0: "batch"},
    }

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["loc", "conf", "landms"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo = False
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    print(f"ONNX export completed: {onnx_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RetinaFace MobileNet0.25 to ONNX.")
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=Path("weights/mobilenet0.25_Final.pth"),
        help="Path to the RetinaFace MobileNet0.25 checkpoint.",
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=Path("artifacts/retinaface_mnet025.onnx"),
        help="Destination path for the exported ONNX file.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
        help="Export resolution (square). Adjust to match your inference input size.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=18,
        help="ONNX opset version.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = download_weights(args.weights_path)

    model = RetinaFace(phase="test", width_mult=0.25)
    load_weights(model, weights_path)
    model.eval()

    export_to_onnx(model, args.onnx_path, args.image_size, args.opset)


if __name__ == "__main__":
    main()
