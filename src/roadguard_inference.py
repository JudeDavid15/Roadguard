
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class RoadGuardDetector:

    CLASS_NAMES = {
        0: "pedestrian",
        1: "rider"
    }

    DEFAULT_CLASS_CONF = {
        0: 0.20,
        1: 0.30
    }

    def __init__(
        self,
        model_path,
        imgsz=640,
        conf=None,
        iou=0.40,
        class_conf=None
    ):
        self.imgsz = imgsz
        self.iou = iou

        # Use class-specific thresholds by default.
        # A supplied conf value remains supported for backward compatibility.
        if class_conf is not None:
            self.class_conf = class_conf
        elif conf is not None:
            self.class_conf = {
                0: conf,
                1: conf
            }
        else:
            self.class_conf = self.DEFAULT_CLASS_CONF.copy()

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name

        print("RoadGuard model loaded")
        print("Input size:", imgsz)
        print("Class thresholds:", self.class_conf)
        print("NMS IoU:", self.iou)
        print("Providers:", self.session.get_providers())

    def preprocess(self, image):

        h, w = image.shape[:2]

        scale = min(self.imgsz / h, self.imgsz / w)

        nw = int(round(w * scale))
        nh = int(round(h * scale))

        resized = cv2.resize(
            image,
            (nw, nh),
            interpolation=cv2.INTER_LINEAR
        )

        left = (self.imgsz - nw) // 2
        top = (self.imgsz - nh) // 2

        canvas = np.full(
            (self.imgsz, self.imgsz, 3),
            114,
            dtype=np.uint8
        )

        canvas[top:top+nh, left:left+nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

        tensor = rgb.transpose(2, 0, 1)[None]

        tensor = np.ascontiguousarray(
            tensor,
            dtype=np.float32
        ) / 255.0

        metadata = {
            "scale": scale,
            "left": left,
            "top": top,
            "original_width": w,
            "original_height": h
        }

        return tensor, metadata

    def postprocess(self, output, metadata):

        predictions = output[0].T

        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        class_ids = scores.argmax(axis=1)
        confidences = scores.max(axis=1)

        detections = []

        for class_id in np.unique(class_ids):

            class_threshold = self.class_conf[int(class_id)]

            mask = (
                (class_ids == class_id) &
                (confidences >= class_threshold)
            )

            class_boxes = boxes[mask]
            class_scores = confidences[mask]

            if len(class_boxes) == 0:
                continue

            xyxy = np.column_stack([
                class_boxes[:, 0] - class_boxes[:, 2] / 2,
                class_boxes[:, 1] - class_boxes[:, 3] / 2,
                class_boxes[:, 0] + class_boxes[:, 2] / 2,
                class_boxes[:, 1] + class_boxes[:, 3] / 2
            ])

            xywh = np.column_stack([
                xyxy[:, 0],
                xyxy[:, 1],
                xyxy[:, 2] - xyxy[:, 0],
                xyxy[:, 3] - xyxy[:, 1]
            ])

            indices = cv2.dnn.NMSBoxes(
                xywh.tolist(),
                class_scores.tolist(),
                class_threshold,
                self.iou
            )

            if len(indices) == 0:
                continue

            for idx in np.asarray(indices).reshape(-1):

                box = xyxy[idx].copy()

                box[[0, 2]] = (
                    box[[0, 2]] - metadata["left"]
                ) / metadata["scale"]

                box[[1, 3]] = (
                    box[[1, 3]] - metadata["top"]
                ) / metadata["scale"]

                box[[0, 2]] = np.clip(
                    box[[0, 2]],
                    0,
                    metadata["original_width"]
                )

                box[[1, 3]] = np.clip(
                    box[[1, 3]],
                    0,
                    metadata["original_height"]
                )

                detections.append({
                    "class_id": int(class_id),
                    "class_name": self.CLASS_NAMES[int(class_id)],
                    "confidence": float(class_scores[idx]),
                    "bbox": [float(v) for v in box]
                })

        return detections

    def predict(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        start = time.perf_counter()

        tensor, metadata = self.preprocess(image)

        preprocess_end = time.perf_counter()

        output = self.session.run(
            None,
            {self.input_name: tensor}
        )[0]

        inference_end = time.perf_counter()

        detections = self.postprocess(output, metadata)

        end = time.perf_counter()

        timing = {
            "preprocess_ms": (preprocess_end - start) * 1000,
            "inference_ms": (inference_end - preprocess_end) * 1000,
            "postprocess_ms": (end - inference_end) * 1000,
            "total_ms": (end - start) * 1000
        }

        return image, detections, timing


def draw_detections(image, detections):

    output = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = map(
            int,
            detection["bbox"]
        )

        label = (
            f'{detection["class_name"]} '
            f'{detection["confidence"]:.2f}'
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    return output


def main():

    parser = argparse.ArgumentParser(
        description="RoadGuard vulnerable road user detector"
    )

    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=0.40)

    args = parser.parse_args()

    detector = RoadGuardDetector(
        model_path=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou
    )

    source = Path(args.source)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        image_paths = sorted(
            p for p in source.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    else:
        image_paths = [source]

    for image_path in image_paths:

        image, detections, timing = detector.predict(image_path)

        annotated = draw_detections(image, detections)

        output_image = output_dir / f"{image_path.stem}_detected.jpg"

        cv2.imwrite(str(output_image), annotated)

        output_json = output_dir / f"{image_path.stem}_detections.json"

        with open(output_json, "w") as f:
            json.dump({
                "image": image_path.name,
                "detections": detections,
                "timing": timing
            }, f, indent=4)

        print(
            f"{image_path.name}: "
            f"{len(detections)} detections | "
            f"{timing['total_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
