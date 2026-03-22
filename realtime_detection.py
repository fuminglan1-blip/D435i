# -*- coding: utf-8 -*-
"""
使用 Intel RealSense + YOLO 进行门与门把手实时检测。

运行方式:
    python realtime_detection.py

按 `q` 退出。
"""

import os
from typing import Dict, List

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


# 1) 运行参数
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "best.onnx")

IMG_WIDTH = 640
IMG_HEIGHT = 480
FPS = 30
CONFIDENCE_THRESHOLD = 0.25

# 设为 True 后，会在终端打印每一帧的检测结果。
DEBUG_PRINT = False

# 用于筛选“门/门把手”类别的关键词。
TARGET_KEYWORDS = [
    "door",
    "handle",
    "door_handle",
    "doorknob",
    "knob",
    "men",      # 中文标签的拼音兜底
    "bashou",   # 中文标签的拼音兜底
    "门",
    "把手",
]


def pick_model_path() -> str:
    """选择可用模型路径，优先使用 best.pt，其次 best.onnx。"""
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    if os.path.exists(FALLBACK_MODEL_PATH):
        return FALLBACK_MODEL_PATH

    raise FileNotFoundError(
        "No model file found. Expected one of:\n"
        f"- {MODEL_PATH}\n"
        f"- {FALLBACK_MODEL_PATH}"
    )

def load_model_with_fallback(primary_path: str, fallback_path: str) -> tuple[YOLO, str]:
    """先尝试主模型，失败后自动切换到备用模型。"""
    try:
        print(f"[INFO] 加载模型: {primary_path}")
        return YOLO(primary_path), primary_path
    except Exception as err:  # noqa: BLE001
        print(f"[WARN] 主模型加载失败: {err}")
        if fallback_path == primary_path or not os.path.exists(fallback_path):
            raise

    print(f"[INFO] 尝试备用模型: {fallback_path}")
    return YOLO(fallback_path), fallback_path


def normalize_label(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def get_target_class_ids(model_names: Dict[int, str]) -> List[int]:
    """
    找到与门/门把手关键词匹配的类别 ID。
    如果没有匹配项，则返回全部类别，避免因为筛选导致漏检。
    """
    matched_ids: List[int] = []

    for cls_id, cls_name in model_names.items():
        label = normalize_label(cls_name)
        if any(keyword in label for keyword in TARGET_KEYWORDS):
            matched_ids.append(int(cls_id))

    if matched_ids:
        return matched_ids

    # 兜底：若类别名不规范或未知，则保留全部类别。
    return sorted(int(k) for k in model_names.keys())


def draw_runtime_info(frame: np.ndarray, fps_val: float, target_names: List[str]) -> np.ndarray:
    """在渲染结果上叠加 FPS 和当前生效类别。"""
    out = frame.copy()
    cv2.putText(
        out,
        f"FPS: {fps_val:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    label = "Classes: " + ", ".join(target_names)
    cv2.putText(
        out,
        label,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def main() -> None:
    try:
        model_path = pick_model_path()
    except FileNotFoundError as err:
        print(f"[ERROR] {err}")
        return

    active_fallback_path = FALLBACK_MODEL_PATH if model_path == MODEL_PATH else MODEL_PATH
    try:
        model, used_model_path = load_model_with_fallback(model_path, active_fallback_path)
    except Exception as err:  # noqa: BLE001
        print(f"[ERROR] 模型加载失败: {err}")
        return

    model_names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    target_ids = get_target_class_ids(model_names)
    target_names = [str(model_names[i]) for i in target_ids if i in model_names]

    print(f"[INFO] 当前使用模型: {used_model_path}")
    print(f"[INFO] 模型类别: {model_names}")
    print(f"[INFO] 生效检测类别: {target_names}")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, IMG_WIDTH, IMG_HEIGHT, rs.format.bgr8, FPS)

    print("[INFO] Starting RealSense stream...")
    try:
        pipeline.start(config)
    except Exception as err:  # noqa: BLE001
        print(f"[ERROR] Failed to start RealSense: {err}")
        return

    prev_tick = cv2.getTickCount()

    print("[INFO] Real-time detection started. Press 'q' to quit.")
    try:
        while True:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=5000)
            except RuntimeError as err:
                print(f"[WARN] Waiting for frame timed out: {err}")
                continue

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())

            results = model(
                frame,
                conf=CONFIDENCE_THRESHOLD,
                classes=target_ids,
                verbose=False,
            )

            result = results[0]
            annotated = result.plot()

            current_tick = cv2.getTickCount()
            elapsed = (current_tick - prev_tick) / cv2.getTickFrequency()
            fps_val = 1.0 / elapsed if elapsed > 0 else 0.0
            prev_tick = current_tick

            annotated = draw_runtime_info(annotated, fps_val, target_names)

            if DEBUG_PRINT:
                boxes = result.boxes
                print(f"[DEBUG] detections: {len(boxes)}")
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    cls_name = model_names.get(cls_id, str(cls_id))
                    print(f"    - {cls_name}: {conf:.2f}")

            cv2.imshow("Door & Handle Real-Time Detection", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        print("[INFO] Stopping RealSense and closing windows...")
        pipeline.stop()
        cv2.destroyAllWindows()
        print("[INFO] Done.")


if __name__ == "__main__":
    main()

