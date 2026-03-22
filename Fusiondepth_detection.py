# -*- coding: utf-8 -*-
"""
门与门把手实时深度检测（Intel RealSense D435i + YOLO）。

功能：
1. 实时读取对齐后的彩色帧和深度帧。
2. 仅检测 door 和 handle 两类目标。
3. 在每个检测框附近显示类别、置信度和距离（米）。
4. 按 s 保存截图，按 q 退出。
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


# -------------------- 基础配置 --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRIMARY_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "best.onnx")
SNAPSHOT_PATH = os.path.join(BASE_DIR, "snapshots")

IMG_WIDTH = 640
IMG_HEIGHT = 480
FPS = 30
CONFIDENCE_THRESHOLD = 0.25
MAX_VALID_DISTANCE_M = 10.0

# 仅保留 door 和 handle（含中英文同义写法）。
TARGET_CLASS_NAMES = {
    "door",
    "handle",
    "门",
    "把手",
}


class RealsenseCamera:
    """封装 RealSense 启动、取帧与关闭逻辑。"""

    def __init__(self, width: int = IMG_WIDTH, height: int = IMG_HEIGHT, fps: int = FPS) -> None:
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        # 将深度帧对齐到彩色帧坐标系，保证检测框和深度像素对应。
        self.align = rs.align(rs.stream.color)

    def start(self) -> bool:
        """启动相机并预热。"""
        print("[信息] 正在启动 RealSense 相机...")
        try:
            self.pipeline.start(self.config)
            for _ in range(30):
                self.pipeline.wait_for_frames()
            print("[信息] 相机启动成功。")
            return True
        except Exception as err:  # noqa: BLE001
            print(f"[错误] 相机启动失败: {err}")
            return False

    def get_aligned_frames(self) -> Tuple[Optional[np.ndarray], Optional[rs.depth_frame]]:
        """读取对齐后的彩色图和深度帧。"""
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            aligned = self.align.process(frames)
            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()
            if not depth_frame or not color_frame:
                return None, None
            color_image = np.asanyarray(color_frame.get_data())
            return color_image, depth_frame
        except Exception as err:  # noqa: BLE001
            print(f"[警告] 取帧失败: {err}")
            return None, None

    def stop(self) -> None:
        """关闭相机。"""
        print("[信息] 正在关闭相机...")
        self.pipeline.stop()


def pick_model_path() -> str:
    """选择可用模型路径，优先 best.pt，其次 best.onnx。"""
    if os.path.exists(PRIMARY_MODEL_PATH):
        return PRIMARY_MODEL_PATH
    if os.path.exists(FALLBACK_MODEL_PATH):
        return FALLBACK_MODEL_PATH
    raise FileNotFoundError(
        "未找到模型文件，请检查以下路径：\n"
        f"- {PRIMARY_MODEL_PATH}\n"
        f"- {FALLBACK_MODEL_PATH}"
    )


def load_model_with_fallback(primary_path: str, fallback_path: str) -> Tuple[YOLO, str]:
    """先加载主模型，失败后自动切换到备用模型。"""
    try:
        print(f"[信息] 正在加载模型: {primary_path}")
        return YOLO(primary_path), primary_path
    except Exception as err:  # noqa: BLE001
        print(f"[警告] 主模型加载失败: {err}")
        if fallback_path == primary_path or not os.path.exists(fallback_path):
            raise

    print(f"[信息] 尝试备用模型: {fallback_path}")
    return YOLO(fallback_path), fallback_path


def normalize_label(name: str) -> str:
    """统一类别名格式（小写+下划线）。"""
    return str(name).strip().lower().replace(" ", "_")


def get_target_class_ids(model_names: Dict[int, str]) -> List[int]:
    """仅筛选 door 和 handle 对应的类别 ID。"""
    alias_set = {normalize_label(n) for n in TARGET_CLASS_NAMES}
    selected: List[int] = []

    for cls_id, cls_name in model_names.items():
        label = normalize_label(cls_name)
        if label in alias_set:
            selected.append(int(cls_id))

    return sorted(selected)


def robust_depth_at(depth_frame: rs.depth_frame, cx: int, cy: int, radius: int = 2) -> float:
    """在中心点邻域取深度中值，提升距离稳定性。"""
    w = depth_frame.get_width()
    h = depth_frame.get_height()

    vals: List[float] = []
    for y in range(max(0, cy - radius), min(h, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(w, cx + radius + 1)):
            d = depth_frame.get_distance(x, y)
            if 0.0 < d <= MAX_VALID_DISTANCE_M:
                vals.append(d)

    if not vals:
        return 0.0
    return float(np.median(np.array(vals, dtype=np.float32)))


def draw_label_with_bg(
    image: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    y2: int,
    text_color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (0, 120, 0),
) -> None:
    """
    在检测框附近绘制单行标签。
    优先放在框上方；上方空间不足时放在框下方，减少遮挡目标本体。
    """
    img_h, img_w = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    tx = max(0, min(img_w - tw - 8, x1))
    ty = y1 - 8

    # 上方空间不足时，移到框下方。
    if ty - th - baseline < 0:
        ty = min(img_h - 8, y2 + th + baseline + 6)

    x_left = tx - 4
    y_top = ty - th - baseline - 2
    x_right = tx + tw + 4
    y_bottom = ty + baseline + 2

    cv2.rectangle(image, (x_left, y_top), (x_right, y_bottom), bg_color, -1)
    cv2.putText(image, text, (tx, ty), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_overlay(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    class_name: str,
    confidence: float,
    distance_m: float,
    center: Tuple[int, int],
) -> np.ndarray:
    """绘制检测框、中心点和合并标签（类别+置信度+距离）。"""
    x1, y1, x2, y2 = bbox
    cx, cy = center

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 2)
    cv2.circle(image, (cx, cy), 4, (0, 0, 255), -1)

    if distance_m > 0:
        text = f"{class_name} {confidence:.2f} | {distance_m:.2f}m"
    else:
        text = f"{class_name} {confidence:.2f} | N/A"

    draw_label_with_bg(image, text, x1, y1, y2)
    return image


def main() -> None:
    try:
        model_path = pick_model_path()
    except FileNotFoundError as err:
        print(f"[错误] {err}")
        return

    fallback = FALLBACK_MODEL_PATH if model_path == PRIMARY_MODEL_PATH else PRIMARY_MODEL_PATH
    try:
        model, used_model_path = load_model_with_fallback(model_path, fallback)
    except Exception as err:  # noqa: BLE001
        print(f"[错误] 模型加载失败: {err}")
        return

    model_names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    target_ids = get_target_class_ids(model_names)

    if not target_ids:
        print(f"[错误] 模型类别中未找到 door/handle。当前类别: {model_names}")
        return

    target_names = [str(model_names[i]) for i in target_ids if i in model_names]

    print(f"[信息] 当前使用模型: {used_model_path}")
    print(f"[信息] 模型类别: {model_names}")
    print(f"[信息] 生效检测类别: {target_names}")

    os.makedirs(SNAPSHOT_PATH, exist_ok=True)

    cam = RealsenseCamera()
    if not cam.start():
        return

    prev_tick = cv2.getTickCount()

    print("[信息] 实时深度检测已启动。按 's' 保存截图，按 'q' 退出。")
    try:
        while True:
            color_image, depth_frame = cam.get_aligned_frames()
            if color_image is None or depth_frame is None:
                continue

            results = model(
                color_image,
                conf=CONFIDENCE_THRESHOLD,
                classes=target_ids,
                verbose=False,
            )

            canvas = color_image.copy()
            boxes = results[0].boxes
            img_h, img_w = canvas.shape[:2]

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1 = max(0, min(img_w - 1, x1))
                y1 = max(0, min(img_h - 1, y1))
                x2 = max(0, min(img_w - 1, x2))
                y2 = max(0, min(img_h - 1, y2))
                if x2 <= x1 or y2 <= y1:
                    continue

                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = str(model_names.get(cls_id, cls_id))

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                distance = robust_depth_at(depth_frame, cx, cy, radius=2)

                canvas = draw_overlay(
                    canvas,
                    bbox=(x1, y1, x2, y2),
                    class_name=class_name,
                    confidence=conf,
                    distance_m=distance,
                    center=(cx, cy),
                )

            current_tick = cv2.getTickCount()
            elapsed = (current_tick - prev_tick) / cv2.getTickFrequency()
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            prev_tick = current_tick

            cv2.putText(canvas, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
            cv2.putText(canvas, f"Classes: {', '.join(target_names)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

            cv2.imshow("Door & Handle Depth Detection", canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("s"):
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                snapshot_file = os.path.join(SNAPSHOT_PATH, f"depth_snapshot_{timestamp}.jpg")
                cv2.imwrite(snapshot_file, canvas)
                print(f"[信息] 截图已保存: {snapshot_file}")

    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print("[信息] 程序已退出。")


if __name__ == "__main__":
    main()
