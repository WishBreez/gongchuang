"""Run a YOLOv8 model on an external UVC camera connected to MaixCAM2.

Set the device's USB mode to HOST before connecting the camera. Change
USB_CAMERA_INDEX if the external camera is not video device 0.
"""

import os

import cv2

from maix import app, display, image, nn


USB_CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_FOURCC = "MJPG"

YOLO_MODEL = "/root/models/model_9238.mud"
YOLO_MODEL_FILES = (
    YOLO_MODEL,
    "/root/models/model_9238_npu.axmodel",
    "/root/models/model_9238_vnpu.axmodel",
)
YOLO_CONF_THRESHOLD = 0.35
YOLO_IOU_THRESHOLD = 0.45


def open_usb_camera():
    cap = cv2.VideoCapture(USB_CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            "Cannot open USB camera %d; check USB HOST mode and UVC support"
            % USB_CAMERA_INDEX
        )

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAMERA_FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main():
    missing = [path for path in YOLO_MODEL_FILES if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("Missing YOLO model files: %s" % ", ".join(missing))

    detector = nn.YOLOv8(model=YOLO_MODEL, dual_buff=False)
    cap = open_usb_camera()
    try:
        disp = display.Display()
        while not app.need_exit():
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError("Cannot read a frame from USB camera %d" % USB_CAMERA_INDEX)

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            input_img = image.cv2image(frame_rgb, bgr=False, copy=False)
            objects = detector.detect(
                input_img,
                conf_th=YOLO_CONF_THRESHOLD,
                iou_th=YOLO_IOU_THRESHOLD,
            )

            for obj in objects:
                if obj.score <= YOLO_CONF_THRESHOLD:
                    continue
                x1, y1 = int(obj.x), int(obj.y)
                x2, y2 = x1 + int(obj.w), y1 + int(obj.h)
                if 0 <= obj.class_id < len(detector.labels):
                    label = str(detector.labels[obj.class_id])
                else:
                    label = str(obj.class_id)
                caption = "%s %.2f" % (label, obj.score)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame_bgr,
                    caption,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            disp.show(image.cv2image(frame_bgr, bgr=True, copy=False), fit=image.Fit.FIT_CONTAIN)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
