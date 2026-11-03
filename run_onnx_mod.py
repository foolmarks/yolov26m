"""
ONNX Runtime inference of the post-surgery YOLO26m model over ./test_images.
The six raw heads are decoded in numpy the way Neat's BoxDecode (yolo26) does.
Annotated results are written as PNGs to ./build/onnx_mod_pred.
"""

import os

import numpy as np
import onnxruntime as ort

from utils import (
    COCO_CLASSES,
    INPUT_H,
    INPUT_W,
    draw_detections,
    get_image_paths,
    prepare_output_dir,
    preprocess,
    save_annotated,
    unletterbox_boxes,
)

MODEL_PATH = "./models/yolo26m_mod.onnx"
TEST_DIR = "./test_images"
RESULTS_DIR = "./build/onnx_mod_pred"
CONF = 0.25
MAX_DET = 300
OUTPUT_NAMES = ["bbox_0", "bbox_1", "bbox_2", "class_prob_0", "class_prob_1", "class_prob_2"]


def box_decode(bbox_heads, class_heads):
    """yolo26 BoxDecode: sigmoid on class logits, keep every (cell, class) above CONF,
    l/t/r/b distance decode around each cell centre, top-k by score, no NMS.
    Boxes are x1, y1, x2, y2 in model-input pixels."""
    boxes, scores, class_ids = [], [], []
    for ltrb, logits in zip(bbox_heads, class_heads):
        ltrb, logits = ltrb[0], logits[0]  # (4, H, W), (80, H, W)
        prob = 1.0 / (1.0 + np.exp(-logits))
        stride_x, stride_y = INPUT_W / ltrb.shape[2], INPUT_H / ltrb.shape[1]
        cls, ys, xs = np.nonzero(prob > CONF)
        cx, cy = xs + 0.5, ys + 0.5
        l, t, r, b = ltrb[:, ys, xs]
        boxes.append(np.stack([(cx - l) * stride_x, (cy - t) * stride_y,
                               (cx + r) * stride_x, (cy + b) * stride_y], axis=1))
        scores.append(prob[cls, ys, xs])
        class_ids.append(cls)
    boxes, scores, class_ids = map(np.concatenate, (boxes, scores, class_ids))
    order = np.argsort(-scores)[:MAX_DET]
    return boxes[order], scores[order], class_ids[order]


def main():
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    prepare_output_dir(RESULTS_DIR)

    for path in get_image_paths(TEST_DIR):
        img_rgb, x, r, pad_x, pad_y = preprocess(path, INPUT_H, INPUT_W)

        outputs = session.run(OUTPUT_NAMES, {input_name: x})

        boxes, scores, class_ids = box_decode(outputs[:3], outputs[3:])
        h, w = img_rgb.shape[:2]
        boxes = np.clip(unletterbox_boxes(boxes, r, pad_x, pad_y), 0, [w, h, w, h])

        annotated = draw_detections(img_rgb, boxes, scores, class_ids, COCO_CLASSES)
        out_path = save_annotated(annotated, path, RESULTS_DIR)
        print(f"{os.path.basename(path)}: {len(scores)} detections -> {out_path}")


if __name__ == "__main__":
    main()
