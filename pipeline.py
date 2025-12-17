from __future__ import annotations
from typing import Any, Optional, Dict, Union, Tuple, List
from io import BytesIO
import numpy as np
from PIL import Image

from triton_service import (
    run_fr_inference,
    run_det_inference,
    DET_IMAGE_SIZE,
    FR_IMAGE_SIZE,
    _letterbox_pil,
)

_FEAT_STRIDE_FPN = [8, 16, 32]
_NUM_ANCHORS = 2

_ARCFACE_REF = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = vec_a.astype(np.float32)
    b = vec_b.astype(np.float32)
    a /= (np.linalg.norm(a) + 1e-9)
    b /= (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))


def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.4) -> np.ndarray:
    if boxes.size == 0:
        return np.array([], dtype=np.int64)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        inds = np.where(iou <= thresh)[0]
        order = order[inds + 1]

    return np.array(keep, dtype=np.int64)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    num_points = distance.shape[1] // 2
    kps = np.zeros((distance.shape[0], num_points, 2), dtype=np.float32)
    for i in range(num_points):
        kps[:, i, 0] = points[:, 0] + distance[:, 2 * i]
        kps[:, i, 1] = points[:, 1] + distance[:, 2 * i + 1]
    return kps


def _generate_anchor_centers(height: int, width: int, stride: int, num_anchors: int) -> np.ndarray:
    anchor_centers = np.zeros((height, width, num_anchors, 2), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            for k in range(num_anchors):
                anchor_centers[i, j, k, 0] = (j + 0.5) * stride
                anchor_centers[i, j, k, 1] = (i + 0.5) * stride
    return anchor_centers.reshape(-1, 2)


def _decode_scrfd_outputs(
    scores_list: List[np.ndarray],
    bboxes_list: List[np.ndarray],
    landms_list: List[np.ndarray],
    input_height: int,
    input_width: int,
    conf_thresh: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_boxes = []
    all_scores = []
    all_landmarks = []

    for idx, stride in enumerate(_FEAT_STRIDE_FPN):
        scores = scores_list[idx]
        bbox_preds = bboxes_list[idx]
        kps_preds = landms_list[idx]

        scores = scores.reshape(-1)

        fmc_height = input_height // stride
        fmc_width = input_width // stride

        anchor_centers = _generate_anchor_centers(fmc_height, fmc_width, stride, _NUM_ANCHORS)

        mask = scores > conf_thresh
        if not np.any(mask):
            continue

        scores_filtered = scores[mask]
        anchor_centers_filtered = anchor_centers[mask]
        bbox_preds_filtered = bbox_preds.reshape(-1, 4)[mask] * stride
        kps_preds_filtered = kps_preds.reshape(-1, 10)[mask] * stride

        boxes = _distance2bbox(anchor_centers_filtered, bbox_preds_filtered)
        landmarks = _distance2kps(anchor_centers_filtered, kps_preds_filtered)

        all_boxes.append(boxes)
        all_scores.append(scores_filtered)
        all_landmarks.append(landmarks)

    if len(all_boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    landmarks = np.concatenate(all_landmarks, axis=0)

    return boxes, landmarks, scores


def _unletterbox_boxes_landms(
    boxes: np.ndarray, landms: np.ndarray, meta: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    r = meta["scale"]
    pad_x = meta["pad_x"]
    pad_y = meta["pad_y"]

    boxes = boxes.copy()
    boxes[:, 0::2] = (boxes[:, 0::2] - pad_x) / r
    boxes[:, 1::2] = (boxes[:, 1::2] - pad_y) / r

    landms = landms.copy()
    landms[..., 0] = (landms[..., 0] - pad_x) / r
    landms[..., 1] = (landms[..., 1] - pad_y) / r

    return boxes, landms


def detect_faces(
    client: Any,
    image_bytes: bytes,
    conf_thresh: float = 0.5,
    return_meta: bool = False,
):
    scores_list, bboxes_list, landms_list, meta = run_det_inference(
        client, image_bytes, return_meta=True
    )

    boxes, landms, scores = _decode_scrfd_outputs(
        scores_list,
        bboxes_list,
        landms_list,
        input_height=DET_IMAGE_SIZE[0],
        input_width=DET_IMAGE_SIZE[1],
        conf_thresh=conf_thresh,
    )

    if boxes.shape[0] == 0:
        if return_meta:
            meta_out = dict(meta)
            meta_out.update(
                {
                    "boxes_det": np.empty((0, 4), np.float32),
                    "landms_det": np.empty((0, 5, 2), np.float32),
                }
            )
            return [], [], [], meta_out
        return [], [], []

    keep = _nms(boxes, scores, thresh=0.4)
    boxes, landms, scores = boxes[keep], landms[keep], scores[keep]

    order = scores.argsort()[::-1]
    boxes, landms, scores = boxes[order], landms[order], scores[order]

    boxes_det = boxes.copy()
    landms_det = landms.copy()

    boxes, landms = _unletterbox_boxes_landms(boxes, landms, meta)

    if return_meta:
        meta_out = dict(meta)
        meta_out.update({"boxes_det": boxes_det, "landms_det": landms_det})
        return boxes, landms, scores, meta_out

    return boxes, landms, scores


def _normalize_5pt_order(lm: np.ndarray) -> np.ndarray:
    lm = lm.copy()

    if lm[0, 0] > lm[1, 0]:
        lm[[0, 1]] = lm[[1, 0]]

    if lm[3, 0] > lm[4, 0]:
        lm[[3, 4]] = lm[[4, 3]]

    return lm


def _align_face(image_bytes: bytes, landmarks_5: np.ndarray) -> bytes:
    try:
        import cv2
    except Exception:
        return b""

    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        img_np = np.array(img)

    lm = _normalize_5pt_order(landmarks_5).astype(np.float32)
    dst = _ARCFACE_REF

    M, _ = cv2.estimateAffinePartial2D(
        lm, dst, method=cv2.RANSAC, ransacReprojThreshold=8.0
    )
    if M is None:
        return b""

    aligned = cv2.warpAffine(img_np, M, FR_IMAGE_SIZE, borderValue=0)

    buf = BytesIO()
    Image.fromarray(aligned).save(buf, format="PNG")
    return buf.getvalue()


def _crop_resize_fallback(image_bytes: bytes, box: np.ndarray) -> bytes:
    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        w, h = img.size

        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))

        face = img.crop((x1, y1, x2, y2)).resize(FR_IMAGE_SIZE)
        buf = BytesIO()
        face.save(buf, format="PNG")
        return buf.getvalue()


def _get_det_input_rgb_bytes(image_bytes: bytes) -> bytes:
    with Image.open(BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        padded, _, _, _ = _letterbox_pil(img, (DET_IMAGE_SIZE[1], DET_IMAGE_SIZE[0]))
        buf = BytesIO()
        padded.save(buf, format="PNG")
        return buf.getvalue()


def get_embedding_from_image(
    client: Any,
    image_bytes: bytes,
    conf_thresh: float = 0.5,
    return_debug: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    if return_debug:
        boxes, landms, scores, meta = detect_faces(
            client, image_bytes, conf_thresh=conf_thresh, return_meta=True
        )
    else:
        boxes, landms, scores = detect_faces(
            client, image_bytes, conf_thresh=conf_thresh, return_meta=False
        )
        meta = None

    if len(boxes) == 0:
        raise ValueError("No face detected")

    box = boxes[0]
    lm = landms[0]

    aligned_bytes = _align_face(image_bytes, lm)
    used_alignment = True
    if not aligned_bytes:
        used_alignment = False
        aligned_bytes = _crop_resize_fallback(image_bytes, box)

    emb = run_fr_inference(client, aligned_bytes)
    emb = emb.reshape(emb.shape[0], -1)[0].astype(np.float32)
    emb /= (np.linalg.norm(emb) + 1e-9)

    if not return_debug:
        return emb

    det_input_bytes = _get_det_input_rgb_bytes(image_bytes)
    boxes_det = meta.get("boxes_det", np.empty((0, 4), np.float32))
    landms_det = meta.get("landms_det", np.empty((0, 5, 2), np.float32))

    debug = {
        "boxes": boxes,
        "landms": landms,
        "scores": scores,
        "aligned_bytes": aligned_bytes,
        "used_alignment": used_alignment,
        "det_input_overlay_bytes": _render_overlay_png(
            det_input_bytes, boxes_det, landms_det, scores
        ),
        "orig_overlay_bytes": _render_overlay_png(
            image_bytes, np.array(boxes), np.array(landms), scores
        ),
    }
    return emb, debug


def _render_overlay_png(
    base_image_bytes: bytes,
    boxes: np.ndarray,
    landms: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> bytes:
    from PIL import ImageDraw

    img = Image.open(BytesIO(base_image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)

    if isinstance(boxes, list):
        boxes = np.array(boxes)
    if isinstance(landms, list):
        landms = np.array(landms)

    for i in range(len(boxes)):
        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

        if scores is not None and i < len(scores):
            draw.text((x1, y1), f"{float(scores[i]):.2f}", fill="red")

        if landms is not None and len(landms) > i:
            for (x, y) in landms[i]:
                r = 2
                draw.ellipse([x - r, y - r, x + r, y + r], fill="lime")

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def calculate_face_similarity(
    client: Any,
    image_a: bytes,
    image_b: bytes,
) -> float:
    emb_a = get_embedding_from_image(client, image_a)
    emb_b = get_embedding_from_image(client, image_b)
    return _cosine_similarity(emb_a, emb_b)


def calculate_face_similarity_with_debug(
    client: Any,
    image_a: bytes,
    image_b: bytes,
    conf_thresh: float = 0.5,
):
    emb_a, dbg_a = get_embedding_from_image(
        client, image_a, conf_thresh=conf_thresh, return_debug=True
    )
    emb_b, dbg_b = get_embedding_from_image(
        client, image_b, conf_thresh=conf_thresh, return_debug=True
    )
    score = _cosine_similarity(emb_a, emb_b)
    return score, dbg_a, dbg_b