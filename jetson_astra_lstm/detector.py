"""Lightweight person detector backed by OpenCV DNN MobileNet-SSD."""

from __future__ import print_function


PERSON_CLASS_ID = 15  # MobileNet-SSD VOC label.


class Detection(object):
    def __init__(self, bbox, score, class_id=PERSON_CLASS_ID):
        self.bbox = tuple(float(value) for value in bbox)
        self.score = float(score)
        self.class_id = int(class_id)


class MobileNetSSDDetector(object):
    """Detect VOC ``person`` objects without a Python inference framework.

    OpenCV DNN is available in the Jetson system packages and avoids pulling a
    large Ultralytics runtime onto the Nano.  When OpenCV was built with CUDA,
    ``backend='cuda'`` enables FP16 inference; otherwise the class falls back
    to CPU and keeps the application usable.
    """

    def __init__(self, prototxt, model, confidence=0.45, backend="auto"):
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is required. Install python3-opencv on Jetson Nano."
            ) from exc

        self.cv2 = cv2
        self.confidence = float(confidence)
        self.net = cv2.dnn.readNetFromCaffe(prototxt, model)
        self.backend = "cpu"

        requested = str(backend).lower()
        if requested in ("auto", "cuda", "cuda_fp16"):
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
                self.backend = "cuda_fp16"
            except Exception:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, image_bgr):
        height, width = image_bgr.shape[:2]
        blob = self.cv2.dnn.blobFromImage(
            self.cv2.resize(image_bgr, (300, 300)),
            0.007843,
            (300, 300),
            127.5,
        )
        self.net.setInput(blob)
        try:
            output = self.net.forward()
        except Exception:
            if self.backend == "cpu":
                raise
            # Some JetPack/OpenCV combinations expose the CUDA constants but
            # do not contain a usable DNN CUDA implementation.
            self.net.setPreferableBackend(self.cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(self.cv2.dnn.DNN_TARGET_CPU)
            self.backend = "cpu"
            output = self.net.forward()
        detections = []
        for index in range(output.shape[2]):
            score = float(output[0, 0, index, 2])
            class_id = int(output[0, 0, index, 1])
            if class_id != PERSON_CLASS_ID or score < self.confidence:
                continue
            box = output[0, 0, index, 3:7] * [width, height, width, height]
            x0, y0, x1, y1 = [int(round(value)) for value in box]
            x0 = max(0, min(width - 1, x0))
            y0 = max(0, min(height - 1, y0))
            x1 = max(x0 + 1, min(width, x1))
            y1 = max(y0 + 1, min(height, y1))
            detections.append(Detection((x0, y0, x1 - x0, y1 - y0), score))
        return detections
