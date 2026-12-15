"""
**************************************************************************
||                        SiMa.ai CONFIDENTIAL                          ||
||   Unpublished Copyright (c) 2022-2023 SiMa.ai, All Rights Reserved.  ||
**************************************************************************
 NOTICE:  All information contained herein is, and remains the property of
 SiMa.ai. The intellectual and technical concepts contained herein are
 proprietary to SiMa and may be covered by U.S. and Foreign Patents,
 patents in process, and are protected by trade secret or copyright law.

 Dissemination of this information or reproduction of this material is
 strictly forbidden unless prior written permission is obtained from
 SiMa.ai.  Access to the source code contained herein is hereby forbidden
 to anyone except current SiMa.ai employees, managers or contractors who
 have executed Confidentiality and Non-disclosure agreements explicitly
 covering such access.

 The copyright notice above does not evidence any actual or intended
 publication or disclosure  of  this source code, which includes information
 that is confidential and/or proprietary, and is a trade secret, of SiMa.ai.

 ANY REPRODUCTION, MODIFICATION, DISTRIBUTION, PUBLIC PERFORMANCE, OR PUBLIC
 DISPLAY OF OR THROUGH USE OF THIS SOURCE CODE WITHOUT THE EXPRESS WRITTEN
 CONSENT OF SiMa.ai IS STRICTLY PROHIBITED, AND IN VIOLATION OF APPLICABLE
 LAWS AND INTERNATIONAL TREATIES. THE RECEIPT OR POSSESSION OF THIS SOURCE
 CODE AND/OR RELATED INFORMATION DOES NOT CONVEY OR IMPLY ANY RIGHTS TO
 REPRODUCE, DISCLOSE OR DISTRIBUTE ITS CONTENTS, OR TO MANUFACTURE, USE, OR
 SELL ANYTHING THAT IT  MAY DESCRIBE, IN WHOLE OR IN PART.

**************************************************************************
"""

"""
Quantize and compile model.
The quantization parameters can be adjusted via command line arguments
"""


"""
Author: Mark Harvey
Created: 2026-12-03
"""


import argparse
import logging
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import onnx


# Palette-specific imports
from afe.apis.defines import (
    CalibrationMethod,
    SkipCalibration,
    bfloat16_quantization,
    default_quantization,
    gen2_target,
)
from afe.apis.error_handling_variables import enable_verbose_error_messages
from afe.apis.loaded_net import load_model, ImporterParams, onnx_source
from afe.apis.release_v1 import get_model_sdk_version
from afe.core.utils import length_hinted
from afe.core.configs import QuantizationPrecision
from afe.ir.defines import RequantizationMode
from afe.ir.tensor_type import ScalarType

from utils import (
    COCO_CLASSES,
    draw_detections,
    prepare_output_dir,
    preprocess,
    save_annotated,
    unletterbox_boxes,
)


DIVIDER = "-" * 50
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}

CONF = 0.25
MAX_DET = 300
QUANT_PRED_DIR = "./build/quant_pred"


InputDim = Union[int, str, None]
InputShape = Optional[Tuple[InputDim, ...]]
InputShapesByName = Dict[str, InputShape]
InputDtypesByName = Dict[str, Optional[Union[ScalarType, str]]]




def _get_onnx_input_shapes_dtypes(
    model_path: Path,
) -> Tuple[InputShapesByName, InputDtypesByName]:
    """
    Load an ONNX model and return two dictionaries describing its *true* inputs,
    ignoring any graph initializers (weights/biases).

    Returns:
        shapes_by_input:
            { input_name: (d0, d1, ...) } where each dimension (dn) is:
              - int for fixed sizes,
              - str for symbolic dimensions (e.g., "batch", "N"),
              - None if the dimension is present but unknown,
              - or the entire value can be None if the tensor is rank-unknown.
        dtypes_by_input:
            { input_name: dtype } where:
              - if the ONNX dtype is float32 -> the value is the symbol ScalarType.float32
              - otherwise -> the original NumPy-style dtype string (e.g., 'float16', 'int64')
              - or None if it could not be determined.
    """
    # Parse and sanity-check the model graph structure.
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)

    # Filter out parameters that appear as graph inputs.
    initializer_names = {init.name for init in model.graph.initializer}

    # Plain dictionaries
    shapes_by_input = {}
    dtypes_by_input = {}

    # Iterate over declared graph inputs
    for vi in model.graph.input:
        if vi.name in initializer_names:
            continue  # not a real runtime input

        # Only handle tensor inputs
        if not vi.type.HasField("tensor_type"):
            continue

        ttype = vi.type.tensor_type

        # ----- dtype -----
        elem_type = ttype.elem_type
        np_dtype = onnx.mapping.TENSOR_TYPE_TO_NP_TYPE.get(elem_type, None)

        if np_dtype is None:
            dtypes_by_input[vi.name] = None
        else:
            dtype_name = np_dtype.name  # e.g., 'float32', 'int64'
            if dtype_name == "float32":
                dtypes_by_input[vi.name] = ScalarType.float32
            else:
                dtypes_by_input[vi.name] = dtype_name
                print(f"Warning - input {vi.name} is not float32")

        # ----- shape -----
        if not ttype.HasField("shape"):
            shapes_by_input[vi.name] = None  # rank-unknown
            continue

        dims_list = []
        for d in ttype.shape.dim:
            if d.HasField("dim_value"):
                dims_list.append(int(d.dim_value))  # fixed dimension
            elif d.HasField("dim_param"):
                dims_list.append(d.dim_param)  # symbolic dimension
            else:
                dims_list.append(None)  # unknown dimension

        # Store as immutable tuple
        shapes_by_input[vi.name] = tuple(dims_list)

    return shapes_by_input, dtypes_by_input


def _list_image_files(folder_path: Path) -> List[Path]:
    """
    Return a list of image file paths in the specified folder.
    """
    folder = folder_path
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {folder}")

    image_paths: List[Path] = []
    for entry in sorted(folder.iterdir()):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            image_paths.append(entry)

    return image_paths


def _prepare_results_dir(build_dir: Path, model_path: Path) -> Tuple[Path, str]:
    """
    Create a clean results directory under build_dir named after model_path stem.
    """
    output_model_name = model_path.stem
    build_dir_path = build_dir.resolve()
    results_dir = (build_dir_path / output_model_name).resolve()

    if results_dir.exists():
        if results_dir.is_dir():
            print(f"Removing existing directory: {results_dir}", flush=True)
            shutil.rmtree(results_dir)
        else:
            raise NotADirectoryError(
                f"Path exists but is not a directory: {results_dir}"
            )

    results_dir.mkdir(parents=True, exist_ok=False)
    print(f"Results will be written to {results_dir}", flush=True)
    return results_dir, output_model_name


def _preproc(image_path: Path, target_h: int, target_w: int) -> np.ndarray:
    """Image proprocessing."""
    # RGB, Ultralytics letterbox (pad 114) only if the size differs, /255 - utils.preprocess returns NCHW
    _, x, _, _, _ = preprocess(str(image_path), target_h, target_w)
    preprocessed_image = x.transpose(0, 2, 3, 1)  # NCHW -> NHWC
    return preprocessed_image


def _box_decode(bbox_heads: List[np.ndarray], class_heads: List[np.ndarray],
                in_h: int, in_w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    YOLO26 BoxDecode on NHWC head outputs: sigmoid on class logits, keep every
    (cell, class) above CONF, l/t/r/b distance decode around each cell centre,
    top-k of MAX_DET by score, no NMS.
    Returns x1, y1, x2, y2 boxes in model-input pixels, scores and class ids.
    """
    boxes, scores, class_ids = [], [], []
    for ltrb, logits in zip(bbox_heads, class_heads):
        ltrb, logits = ltrb[0], logits[0]  # (H, W, 4), (H, W, 80)
        prob = 1.0 / (1.0 + np.exp(-logits))
        stride_x, stride_y = in_w / ltrb.shape[1], in_h / ltrb.shape[0]
        ys, xs, cls = np.nonzero(prob > CONF)
        cx, cy = xs + 0.5, ys + 0.5
        l, t, r, b = ltrb[ys, xs].T
        boxes.append(np.stack([(cx - l) * stride_x, (cy - t) * stride_y,
                               (cx + r) * stride_x, (cy + b) * stride_y], axis=1))
        scores.append(prob[ys, xs, cls])
        class_ids.append(cls)
    boxes, scores, class_ids = map(np.concatenate, (boxes, scores, class_ids))
    order = np.argsort(-scores)[:MAX_DET]
    return boxes[order], scores[order], class_ids[order]


def implement(args):
    # enable verbose error messages.
    enable_verbose_error_messages()

    """
    Make results folder
    """
    results_dir, output_model_name = _prepare_results_dir(args.build_dir, args.model_path)



    """
    Load the floating-point ONNX model into Sima format
    input types & shapes are dictionaries
    input types dictionary: each key,value pair is an input name (string) and a type
    input shapes dictionary: each key,value pair is an input name (string) and a shape (tuple)
    """
    input_shapes_dict, input_types_dict = _get_onnx_input_shapes_dtypes(args.model_path)
    print(DIVIDER)
    print("Model Inputs:")
    for name, dims in input_shapes_dict.items():
        print(f"{name}: {dims}")
    print(DIVIDER)

    # importer parameters
    importer_params: ImporterParams = onnx_source(
        flexible_batch_size=False,
        model_path=str(args.model_path),
        shape_dict=input_shapes_dict,
        dtype_dict=input_types_dict,
    )


    # load ONNX floating-point model into SiMa's LoadedNet format
    loaded_net = load_model(importer_params, target=gen2_target, log_level=logging.INFO)
    print(f"Loaded model from {args.model_path}", flush=True)

    """
    For every input, set up the calibration data
    The calibration data must be in NHWC format even if the original model is NCHW
    Each calibration data sample is supplied as a dictionary, key is input name, value is preprocessed calibration data
    The dictionaries are appended to an iterable variable - a list is used in the example below
    """
    if args.precision == "bf16":
        # BF16 needs no calibration - one random sample fixes the input shape and dtype
        calib_data = [{n: np.random.rand(s[0], s[2], s[3], s[1]).astype(np.float32)
                       for n, s in input_shapes_dict.items()}]
    else:
        calib_images = _list_image_files(args.calib_dir)[:args.num_calib_samples]
        calib_data = [{n: _preproc(p, target_h=s[2], target_w=s[3]) for n, s in input_shapes_dict.items()}
                      for p in calib_images]
    num_calib_samples = min(args.num_calib_samples, len(calib_data))
    print(f"Calibration samples: {num_calib_samples}", flush=True)


    """
    Quantize
    """
    # set number of quantization precision bits and quantization scheme based on command line arguments
    override_nodes = []
    if args.precision == "bf16":
        print("Using BF16 quantization", flush=True)
        quant_config = bfloat16_quantization
        calib_method = SkipCalibration()
    else:
        print("Using INT8 quantization", flush=True)
        quant_config = default_quantization
        calib_method = CalibrationMethod.from_str(args.calib_method)

        # quantization precision override: use BF16 quantization regardless of the global quant config
        if args.override_nodes is not None:
            override_nodes.extend(
                node_name
                for line in args.override_nodes.read_text().splitlines()
                if (node_name := line.strip())
            )
            print(f"BF16 quantization override nodes: {override_nodes}", flush=True)


    if args.requant_mode == "tflite":
        # Use TFLite-style quantization
        requantization_mode = RequantizationMode.tflite
    else:
        requantization_mode = RequantizationMode.sima


    # set other quantization parameters
    quant_config = (
        quant_config \
        .with_bias_correction(args.bias_corr) \
        .with_calibration(calib_method) \
        .with_channel_equalization(args.chan_equal) \
        .with_smooth_quant(False) \
        .with_requantization_mode(requantization_mode) \
        .with_custom_quantization_configs(
            {node: {'quantization_precision': QuantizationPrecision.BFLOAT_16}
            for node in override_nodes}
        )
        )

    # quantize
    quant_model = loaded_net.quantize(
        calibration_data=length_hinted(num_calib_samples , calib_data),
        quantization_config=quant_config,
        model_name=output_model_name,
        automatic_layout_conversion = args.automatic_layout_conversion,
        any_shape_on_mla = args.any_shape_on_mla,
        log_level=logging.WARN,
    )

    # optional save of quantized model - saved model can be opened with Netron
    quant_model.save(model_name=output_model_name, output_directory=str(results_dir))
    print(
        f"Quantized model saved to {results_dir / f'{output_model_name}.sima.json'}",
        flush=True,
    )

    """
    Evaluate quantized model
    """
    if args.evaluate:
        print("Evaluating quantized model...", flush=True)
        use_jax = (args.executor == "jax")
        print(f"Executing quantized model (backend={'jax' if use_jax else 'normal'})...", flush=True)

        # prepare test data in the same way as calibration data
        test_data = _list_image_files(args.test_dir)
        prepare_output_dir(QUANT_PRED_DIR)

        num_test_samples = min(args.num_test_samples, len(test_data))

        # iterate over test data and execute the quantized model on each preprocessed sample
        # the output can be compared to expected results for evaluation
        for n, s in input_shapes_dict.items():
            for image_path in test_data[:num_test_samples]:
                data = {n: _preproc(image_path, target_h=s[2], target_w=s[3])}
                quantized_net_output = quant_model.execute(data, fast_mode=True)
                # outputs in model order: bbox_0..2 (1,H,W,4) then class_prob_0..2 (1,H,W,80), NHWC raw logits
                boxes, scores, class_ids = _box_decode(quantized_net_output[:3], quantized_net_output[3:], s[2], s[3])
                img_rgb, _, r, pad_x, pad_y = preprocess(str(image_path), s[2], s[3])
                h, w = img_rgb.shape[:2]
                boxes = np.clip(unletterbox_boxes(boxes, r, pad_x, pad_y), 0, [w, h, w, h])
                annotated = draw_detections(img_rgb, boxes, scores, class_ids, COCO_CLASSES)
                out_path = save_annotated(annotated, str(image_path), QUANT_PRED_DIR)
                print(f"{image_path.name}: {len(scores)} detections -> {out_path}", flush=True)



    """
    Compile
    """
    if args.no_compile:
        print("Skipping compile phase because --no_compile was specified.", flush=True)
        return

    print(f"Compiling with batch size set to {args.batch_size}", flush=True)
    quant_model.compile(
        output_path=str(results_dir),
        batch_size=args.batch_size,
        log_level=logging.INFO,
    )

    print(
        f"Wrote compiled model to {results_dir / f'{output_model_name}_mpk.tar.gz'}",
        flush=True,
    )

    # extract elf and mpk json for use in benchmarking
    archive_path = results_dir / f"{output_model_name}_mpk.tar.gz"
    benchmark_dir = results_dir / "benchmark"
    with tarfile.open(str(archive_path)) as tar:
        tar.extract(f"{output_model_name}_mpk.json", str(benchmark_dir))
        tar.extract(f"{output_model_name}_stage1_mla.elf", str(benchmark_dir))


    return


def run_main():

    # construct the argument parser and parse the arguments
    ap = argparse.ArgumentParser()
    # paths and model info
    ap.add_argument("-bd", "--build_dir",  type=Path, default="build", help="Path of build folder. Default is build")
    ap.add_argument("-m",  "--model_path", type=Path, default="./models/yolo26m_mod.onnx", help="path to ONNX model. Default is ./models/yolo26m_mod.onnx")
    ap.add_argument("-b",  "--batch_size", type=int,  default=1, help="requested batch size for compile. Default is 1")
    ap.add_argument("-cd", "--calib_dir",  type=Path, default="./calib_images", help="Path to folder containing calibration samples. Default is ./calib_images")
    ap.add_argument("-td", "--test_dir",   type=Path, default="./test_images", help="Path to folder containing test samples. Default is ./test_images")
    # quantization options
    ap.add_argument("-cm", "--calib_method", type=str, default="min_max", choices=["mse", "min_max", "moving_average", "entropy", "percentile"], help="Calibration method. Ignored when --precision is bf16. Default is min_max")
    ap.add_argument("-nc", "--num_calib_samples", type=int, default=100, help="Number of calibration samples to use. Default is 100")
    ap.add_argument("-nt", "--num_test_samples", type=int, default=100, help="Number of test samples to use. Default is 100")
    ap.add_argument("-bc", "--bias_corr",  action="store_true", help="Use bias correction. Default is no bias correction")
    ap.add_argument("-ce", "--chan_equal", action="store_true", help="Use channel equalization. Default is no channel equalization")
    ap.add_argument("-p",  "--precision", type=str, default="int8", choices=["int8", "bf16"], help="Precision for quantization. Default is int8")
    ap.add_argument("-r", "--requant_mode",type=str, default="sima", choices=["sima", "tflite"], help="Requant mode. Default is sima")
    ap.add_argument("-e", "--evaluate",    action="store_true", help="Run evaluation of quantized model. Default is no evaluation")
    # compile options
    ap.add_argument("-no", "--no_compile",       action="store_true", help="Disable compilation. Default is enabled")
    ap.add_argument("-a",  "--any_shape_on_mla", action="store_true", help="Allow any shape on MLA output tensor. Default is disabled")
    ap.add_argument("-au", "--automatic_layout_conversion", action="store_true", help="Enable automatic layout conversion. Default is disabled")
    # Engine for evaluation
    ap.add_argument("--executor", default="normal", choices=["jax", "normal"], help="Backend for verification")
    # Override nodes list for BF16 quantization
    ap.add_argument("-on", "--override_nodes", type=Path, default=None, help="Path of override nodes file")

    args = ap.parse_args()

    if args.override_nodes is not None and not args.override_nodes.is_file():
        ap.error(f"argument -on/--override_nodes: not a valid file: {args.override_nodes}")

    print("\n" + DIVIDER, flush=True)
    print("Model SDK version", get_model_sdk_version())
    print(sys.version, flush=True)
    print(DIVIDER, flush=True)

    implement(args)


if __name__ == "__main__":
    run_main()
