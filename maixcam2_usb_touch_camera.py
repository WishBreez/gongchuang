"""MaixCAM2 USB 摄像头触摸拍照示例。

功能：
1. 使用外接 UVC USB 摄像头显示实时预览；
2. 点击屏幕右下角 TAKE PHOTO 按钮保存一张 JPG；
3. 点击屏幕左上角 EXIT 按钮退出程序。

使用前：
- 在 MaixCAM2 的设置中把 USB 模式改为 HOST；
- 接入支持 UVC 的 USB 摄像头；
- 如果摄像头不是设备 0，修改 USB_CAMERA_INDEX。
"""

import os
import time as py_time

import cv2

from maix import app, display, image, time, touchscreen


# --------------------------- 可修改配置 ---------------------------
USB_CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# 照片保存到 MaixCAM2 的共享目录，可从设备文件管理器或 MaixVision 中查看。
PHOTO_DIR = "/maixapp/share/usb_photos"
JPEG_QUALITY = 95


def open_usb_camera():
    """打开外接 UVC 摄像头并返回 OpenCV VideoCapture 对象。"""
    cap = cv2.VideoCapture(USB_CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "无法打开 USB 摄像头。请确认 USB 模式为 HOST，摄像头支持 UVC，"
            "并检查 USB_CAMERA_INDEX 是否正确。"
        )

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(
        "USB camera %d: %dx%d, %.1f FPS"
        % (USB_CAMERA_INDEX, actual_width, actual_height, actual_fps)
    )
    return cap


def is_inside(x, y, rect):
    """判断屏幕触摸点是否位于 (left, top, width, height) 矩形内。"""
    left, top, width, height = rect
    return left <= x <= left + width and top <= y <= top + height


def map_button_to_display(frame_width, frame_height, display_width, display_height, rect):
    """把预览图上的按钮坐标映射到屏幕坐标。"""
    return image.resize_map_pos(
        frame_width,
        frame_height,
        display_width,
        display_height,
        image.Fit.FIT_CONTAIN,
        rect[0],
        rect[1],
        rect[2],
        rect[3],
    )


def save_photo(frame_bgr, photo_number):
    """把当前 USB 摄像头帧保存为 JPG，并返回文件路径。"""
    os.makedirs(PHOTO_DIR, exist_ok=True)
    timestamp = py_time.strftime("%Y%m%d_%H%M%S", py_time.localtime())
    file_name = "photo_%s_%03d.jpg" % (timestamp, photo_number)
    file_path = os.path.join(PHOTO_DIR, file_name)

    ok = cv2.imwrite(
        file_path,
        frame_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )
    if not ok:
        raise RuntimeError("照片保存失败: %s" % file_path)
    return file_path


def main():
    cap = open_usb_camera()
    disp = display.Display()
    ts = touchscreen.TouchScreen()
    os.makedirs(PHOTO_DIR, exist_ok=True)

    display_width = disp.width()
    display_height = disp.height()
    was_pressed = False
    photo_number = 0
    status_text = "Touch TAKE PHOTO"

    try:
        while not app.need_exit():
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                print("无法读取 USB 摄像头画面")
                time.sleep_ms(20)
                continue

            frame_height, frame_width = frame_bgr.shape[:2]

            # 按钮先定义在摄像头画面的坐标系中，然后映射到实际屏幕坐标。
            exit_button = (12, 12, 110, 52)
            photo_button = (
                max(0, frame_width - 220),
                max(0, frame_height - 82),
                208,
                70,
            )
            exit_button_screen = map_button_to_display(
                frame_width,
                frame_height,
                display_width,
                display_height,
                exit_button,
            )
            photo_button_screen = map_button_to_display(
                frame_width,
                frame_height,
                display_width,
                display_height,
                photo_button,
            )

            touch_x, touch_y, pressed = ts.read()
            released = was_pressed and not pressed
            if released:
                if is_inside(touch_x, touch_y, photo_button_screen):
                    photo_number += 1
                    # 保存未叠加按钮文字的原始摄像头画面。
                    file_path = save_photo(frame_bgr, photo_number)
                    status_text = "SAVED #%03d" % photo_number
                    print("照片已保存: %s" % file_path)
                elif is_inside(touch_x, touch_y, exit_button_screen):
                    app.set_exit_flag(True)
            was_pressed = pressed

            # 只对用于预览的副本绘制按钮，避免把按钮保存到照片中。
            preview = frame_bgr.copy()
            cv2.rectangle(
                preview,
                (photo_button[0], photo_button[1]),
                (
                    photo_button[0] + photo_button[2],
                    photo_button[1] + photo_button[3],
                ),
                (30, 150, 30),
                -1,
            )
            cv2.putText(
                preview,
                "TAKE PHOTO",
                (photo_button[0] + 16, photo_button[1] + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.rectangle(
                preview,
                (exit_button[0], exit_button[1]),
                (
                    exit_button[0] + exit_button[2],
                    exit_button[1] + exit_button[3],
                ),
                (40, 40, 180),
                -1,
            )
            cv2.putText(
                preview,
                "EXIT",
                (exit_button[0] + 24, exit_button[1] + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                preview,
                status_text,
                (16, min(frame_height - 18, 42)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # OpenCV 的 BGR 帧转成 MaixPy 图像后显示到触摸屏。
            preview_img = image.cv2image(preview, bgr=True, copy=False)
            disp.show(preview_img, fit=image.Fit.FIT_CONTAIN)
            time.sleep_ms(5)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
