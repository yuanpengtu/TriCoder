# Portions adapted from HELM (crfm-helm 0.5.16, Copyright 2022 Stanford University),
# Apache License 2.0. See THIRD_PARTY_LICENSES.md.
"""Image2Struct-plot (HELM image2latex, plot validation-300): HELM's metrics.

VinciCoder App. A follows "the implementation in the GitHub repository" for
Image2Struct, i.e. HELM (crfm-helm 0.5.16 here, `get_image2latex_spec`):
the image2latex prompt, greedy decoding with max_tokens 2000, the
LatexCompilerAnnotator (worker mode `helm_latex`), compilation_success
(Ren.Succ.) and earth_mover_similarity (EMS). HELM does not clamp EMS; the
paper's max(0, .) (Eq. 8) is reported beside it. image2latex runs with
recompile_prompt=False, so the reference is the dataset image, and its metric
spec pads size differences with white (size_handling_method="padding").
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

NAME = "image2struct"
WORKER = Path(__file__).with_name("eval_worker.py")
PARQUET = "Image2Struct-latex/plot/validation-00000-of-00001.parquet"
SAMPLING = {"max_tokens": 2000, "temperature": 0.0}
SCORE_IN_PROCESSES = True  # EMS is 10-30 s of cv2.EMD per compiled case
# HELM vlm_run_specs.get_image2latex_spec instructions and LatexScenario.BASE_PROMPT.
INSTRUCTIONS = "Just give a short answer without answering in a complete sentence."
BASE_PROMPT = (
    "Please provide the LaTeX code used to generate this image. Only generate "
    "the code relevant to what you see. Your code will be surrounded by all the "
    "imports necessary as well as the begin and end document delimiters."
)
# LatexCompilerAnnotator.DELIMITERS
DELIMITERS = [("```latex", "```"), ("```", "```")]


def cases(root: Path) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(root / PARQUET, columns=["uuid", "category", "image"])
    return [
        {"id": row["uuid"].replace('"', ""), "image": row["image"]["bytes"]}
        for row in table.to_pylist()
        if row["category"][1:-1] == "plot"  # Image2StructureScenario.get_instances
    ]


def prompt(case: dict) -> dict:
    """HELM's request, one user turn in this order. The instance input is
    [text BASE_PROMPT, image] (Image2StructureScenario.get_instances, also in
    the published run's instances.json); MultimodalPrompt puts the instructions
    block first and add_textual_prefix merges instance_prefix "\\n" into the
    leading text; HELM's clients map each media object to one content part."""
    return {
        "parts": [
            ("text", INSTRUCTIONS),
            ("text", "\n" + BASE_PROMPT),
            ("image", case["image"]),
        ]
    }


def code_of(completion: str) -> str:
    """ImageCompilerAnnotator strips the completion; LatexCompilerAnnotator
    then keeps the first delimited block."""
    completion_text = completion.strip()
    for start, end in DELIMITERS:
        if (
            start in completion_text
            and end in completion_text[completion_text.index(start) + len(start) :]
        ):
            start_index = completion_text.index(start) + len(start)
            end_index = completion_text.index(end, start_index)
            completion_text = completion_text[start_index:end_index]
            break
    return completion_text


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    return [("latex", json.dumps({"mode": "helm_latex", "code": code_of(completion)}))]


# Vendored from crfm-helm 0.5.16 (Apache-2.0): metrics/vision_language/
# emd_utils.py and image_metrics.py (`pad`, `_prepare_inputs` size handling,
# `AnnotatedImageMetrics.ems` without its metric cache). Code lines verbatim
# except the tqdm progress loop; docstrings dropped.
def to_gray(img):
    import numpy as np

    return np.matmul(img, np.array([[0.299], [0.587], [0.114]]))


def get_most_frequent_color(img):
    import numpy as np

    # Assert to ensure input is a 3D numpy array
    assert len(img.shape) == 3, "Input image must be a 3D numpy array"

    # Reshape image array to 2D (pixel, RGB)
    pixels = img.reshape(-1, img.shape[2])

    # Find unique rows (colors) and their counts
    unique_colors, counts = np.unique(pixels, axis=0, return_counts=True)

    # Find the index of the most frequent color
    most_frequent_color_index = np.argmax(counts)

    # Most frequent color
    most_frequent_color = unique_colors[most_frequent_color_index]

    # Calculate frequency percentage
    frequency = counts[most_frequent_color_index] / pixels.shape[0]

    return most_frequent_color, frequency


def img_to_sig_patches(
    img, rgb_most_frequent_color, patch_size, weight_most_frequent_color=0.01
):
    import numpy as np

    assert len(img.shape) == 3, "Input image must be a 3D numpy array"

    # Ensure img is a numpy array of type float32
    img = np.array(img, dtype=np.float32)

    # Determine padding needs
    pad_height = (-img.shape[0]) % patch_size[0]
    pad_width = (-img.shape[1]) % patch_size[1]

    # Adjust padding for RGB channels
    padding = ((0, pad_height), (0, pad_width), (0, 0))
    pad_values = (
        (rgb_most_frequent_color[0], rgb_most_frequent_color[0]),
        (rgb_most_frequent_color[1], rgb_most_frequent_color[1]),
        (rgb_most_frequent_color[2], rgb_most_frequent_color[2]),
    )

    # Find the most frequent color for padding
    if pad_height > 0 or pad_width > 0:
        img = np.pad(img, padding, "constant", constant_values=pad_values)
    img /= 255.0  # Normalize colors to [0, 1]

    # Collapse color dimensions to grayscale
    img = to_gray(img)

    # Reshape image into patches and flatten the color dimensions within each patch
    patches = (
        img.reshape(
            (
                img.shape[0] // patch_size[0],
                patch_size[0],
                img.shape[1] // patch_size[1],
                patch_size[1],
                img.shape[2],
            )
        )
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, *patch_size, img.shape[2])
    )

    # Calculate patch positions
    patch_positions = (
        np.mgrid[0 : img.shape[0] // patch_size[0], 0 : img.shape[1] // patch_size[1]]
        .transpose(1, 2, 0)
        .reshape(-1, 2)
    )

    # Normalize positions
    patch_positions = patch_positions / np.array(
        [img.shape[0] // patch_size[0], img.shape[1] // patch_size[1]]
    )

    # Compute the weight of each patch
    # The weight of each point is 1 if the color is not the most frequent color, weight_most_frequent_color otherwise
    flattened_patches = patches.reshape(patches.shape[0], -1)
    gray_most_frequent_color = float(to_gray(rgb_most_frequent_color).squeeze() / 255.0)
    weight = weight_most_frequent_color + (1 - weight_most_frequent_color) * np.any(
        flattened_patches != gray_most_frequent_color, axis=1, keepdims=True
    ).astype(np.float32)
    weight /= np.sum(weight)

    # Flatten patches and concatenate with their normalized positions and weights
    sig = np.hstack((weight, flattened_patches, patch_positions))

    return sig.astype(np.float32)


def pad(small_image, large_image, axis):
    """Pad the axis of the small image to match the size of the large image."""
    from PIL import Image

    new_dim = list(small_image.size)
    new_dim[axis] = large_image.size[axis]
    new_dim_tupe = tuple(new_dim)  # type: ignore
    new_image = Image.new("RGB", new_dim_tupe, (255, 255, 255))
    new_image.paste(small_image, (0, 0))
    return new_image


def reshape_sub_sig_batch(
    sub_sigs, patch_size, gray_most_frequent_color, weight_most_frequent_color=0.01
):
    import numpy as np

    # Ensure sub_sigs has the correct shape
    num_patches = sub_sigs.shape[0]
    flat_patch_size = patch_size[0] * patch_size[1]
    assert sub_sigs.shape[1] == flat_patch_size + 1, (
        f"Expected {flat_patch_size + 1} columns, got {sub_sigs.shape[1]}."
    )

    # Ensure sub_sigs is reshaped to include an extra dimension for concatenation
    num_channels = int(
        round(sub_sigs.shape[0] * sub_sigs.shape[1] / (num_patches * flat_patch_size))
    )
    assert num_channels == 1, "Only grayscale images are supported for now."
    sub_sigs_reshaped = sub_sigs[:, 1:].reshape(
        num_patches, flat_patch_size, num_channels
    )

    # Generate spatial information
    x = np.arange(patch_size[0]) / patch_size[0]
    y = np.arange(patch_size[1]) / patch_size[1]
    x, y = np.meshgrid(x, y)
    spatial_info = np.stack(
        (x.ravel(), y.ravel()), axis=1
    )  # Shape: (flat_patch_size, 2)

    # Repeat spatial_info for each patch
    spatial_info_repeated = np.repeat(
        spatial_info[np.newaxis, :, :], num_patches, axis=0
    )  # Shape: (num_patches, flat_patch_size, 2)

    # The weight of each point is 1 if the color is not the most frequent color, weight_most_frequent_color otherwise
    # The weight of a pixel is the product of the weight of the patch and the weight of the pixel in the patch
    local_weights = weight_most_frequent_color + (1 - weight_most_frequent_color) * (
        sub_sigs_reshaped != gray_most_frequent_color
    ).astype(np.float32)
    global_weights = sub_sigs[:, 0:1]
    local_weights *= global_weights.reshape(-1, 1, 1)
    local_weights /= np.sum(local_weights, axis=1, keepdims=True)

    # Concatenate sub_sigs with weights and spatial information
    sub_sigs_with_spatial_info = np.concatenate(
        (local_weights, sub_sigs_reshaped, spatial_info_repeated), axis=2
    )  # Shape: (num_patches, flat_patch_size, 4)

    return sub_sigs_with_spatial_info


def compute_cost_matrix_on_sig(
    sig1,
    sig2,
    gray_most_frequent_color,
    patch_size,
    dim,
    weight_most_frequent_color=0.01,
    use_tqdm=True,
):
    import cv2
    import numpy as np

    assert sig1.shape == sig2.shape

    # Reshape the sub-signatures at the beginning
    sig1_reshaped = reshape_sub_sig_batch(
        sig1[:, :-2], patch_size, gray_most_frequent_color, weight_most_frequent_color
    ).astype(np.float32)
    sig2_reshaped = reshape_sub_sig_batch(
        sig2[:, :-2], patch_size, gray_most_frequent_color, weight_most_frequent_color
    ).astype(np.float32)

    cost_matrix = np.zeros((sig1.shape[0], sig2.shape[0]))
    multiplier = (patch_size[0] * patch_size[1]) ** 0.5 / (dim[0] + dim[1])
    for i in range(sig1.shape[0]):  # upstream: tqdm(..., disable=not use_tqdm)
        for j in range(sig2.shape[0]):
            pos_sig1 = sig1[i, -2:]
            pos_sig2 = sig2[j, -2:]
            sub_sig1 = sig1_reshaped[i]
            sub_sig2 = sig2_reshaped[j]
            emd_value, _, _ = cv2.EMD(sub_sig1, sub_sig2, cv2.DIST_L1)
            cost_matrix[i, j] = (
                emd_value + np.linalg.norm(pos_sig1 - pos_sig2, 1) * multiplier
            )  # Use L1
    return cost_matrix.astype(np.float32)


def compute_emd_recursive(
    img1_PIL,
    img2_PIL,
    threshold_most_frequent_color=0.5,
    patch_size=(8, 8),
    max_num_patches=100,
    weight_most_frequent_color=0.001,
    use_tqdm=False,
):
    import cv2
    import numpy as np

    assert img1_PIL.size == img2_PIL.size
    assert patch_size[0] > 0 and patch_size[1] > 0
    assert 0 < threshold_most_frequent_color <= 1
    assert max_num_patches > 0
    assert 0 < weight_most_frequent_color <= 1

    # Convert the images to RGB first. Some images have 4 channels (RGBA)
    img1_PIL = img1_PIL.convert("RGB")
    img2_PIL = img2_PIL.convert("RGB")

    # Resize the images so that there are not too many patches
    # Try to maintain the aspect ratio and resize to a multiple of the patch size
    num_patches = math.ceil(img1_PIL.size[0] / patch_size[0]) * math.ceil(
        img1_PIL.size[1] / patch_size[1]
    )
    if num_patches > max_num_patches:
        ideal_divider = (num_patches / max_num_patches) ** 0.5
        closest_round_width = (
            math.ceil((img1_PIL.size[0] / patch_size[1]) / ideal_divider)
            * patch_size[1]
        )
        num_patches_width = closest_round_width / patch_size[0]
        # Chooses a round height such that:
        # - (round_width / patch_size[1]) * (round_height / patch_size[0]) <= max_num_patches
        # - the ratio is as unchanged as possible:
        #   (original_width / round_width) / (original_height / round_height) is close to 1
        closest_round_height = (
            math.floor(max_num_patches / num_patches_width) * patch_size[0]
        )
        # Resize the images
        img1_PIL = img1_PIL.resize((closest_round_width, closest_round_height))
        img2_PIL = img2_PIL.resize((closest_round_width, closest_round_height))

    # Convert the images to numpy arrays
    img1_np = np.array(img1_PIL)
    img2_np = np.array(img2_PIL)

    # Get the patch-signature of the images.
    # This is of shape (num_patches, patch_size[0] * patch_size[1] + 3)
    # Each row is a patch, and the columns are:
    # - index 0: weight of the patch
    # - index 1 - 1 + patch_size[0] * patch_size[1]: color values of the patch
    # - index -2, -1: position of the patch
    (rgb_most_frequent_color, frequency) = get_most_frequent_color(img2_np)
    gray_most_frequent_color = float(to_gray(rgb_most_frequent_color).squeeze() / 255.0)
    sig1 = img_to_sig_patches(
        img1_np, rgb_most_frequent_color, patch_size, weight_most_frequent_color
    )
    sig2 = img_to_sig_patches(
        img2_np, rgb_most_frequent_color, patch_size, weight_most_frequent_color
    )

    if frequency > threshold_most_frequent_color:
        # Ignore patches that are constant equal to the most frequent color
        mask1 = np.any(sig1[:, 1:-2] != gray_most_frequent_color, axis=1)
        mask2 = np.any(sig2[:, 1:-2] != gray_most_frequent_color, axis=1)
        mask = np.logical_or(mask1, mask2)

        if np.any(mask):
            sig1 = sig1[mask]
            sig2 = sig2[mask]

    # Normalize the weights
    weight1 = sig1[:, 0]
    weight2 = sig2[:, 0]
    weights = np.maximum(weight1, weight2)
    weights /= np.sum(weights)
    sig1[:, 0] = weights
    sig2[:, 0] = weights

    # Compute EMD
    cost = compute_cost_matrix_on_sig(
        sig1=sig1,
        sig2=sig2,
        gray_most_frequent_color=gray_most_frequent_color,
        patch_size=patch_size,
        dim=img1_PIL.size,
        weight_most_frequent_color=weight_most_frequent_color,
        use_tqdm=use_tqdm,
    )
    emd_value, _, _ = cv2.EMD(sig1, sig2, cv2.DIST_USER, cost)
    return emd_value


def padded(image, ref_image):
    """AnnotatedImageMetrics._prepare_inputs, size_handling_method="padding"."""
    if image.size != ref_image.size:
        for axis in range(2):
            if image.size[axis] < ref_image.size[axis]:
                image = pad(image, ref_image, axis)
            elif image.size[axis] > ref_image.size[axis]:
                ref_image = pad(ref_image, image, axis)
    assert image.size == ref_image.size
    return image, ref_image


def ems(
    pred_image,
    ref_image,
    threshold_most_frequent_color=0.5,
    patch_size=(8, 8),
    max_num_patches=100,
    weight_most_frequent_color=0.001,
    use_tqdm=False,
):
    """AnnotatedImageMetrics.ems: 1 - EMD(pred, ref) / EMD(constant, ref), the
    constant image white or black opposite the reference's most frequent color."""
    import numpy as np
    from PIL import Image

    emd_raw = compute_emd_recursive(
        pred_image,
        ref_image,
        threshold_most_frequent_color,
        patch_size,
        max_num_patches,
        weight_most_frequent_color,
        use_tqdm,
    )
    ref_img_np = np.array(ref_image)
    (rgb_most_frequent_color, _) = get_most_frequent_color(ref_img_np)
    grayscale_most_frequent_color = to_gray(rgb_most_frequent_color)[0]

    # Most frequent color as base
    if grayscale_most_frequent_color < 127:
        constant_image = Image.new(
            "RGB", ref_image.size, (255, 255, 255)
        )  # Make it white
    else:
        constant_image = Image.new("RGB", ref_image.size, (0, 0, 0))  # Make it black
    emd_base = compute_emd_recursive(
        constant_image,
        ref_image,
        threshold_most_frequent_color,
        patch_size,
        max_num_patches,
        weight_most_frequent_color,
        use_tqdm,
    )
    return 1.0 - emd_raw / emd_base


def score(case: dict, completion: str, results: list) -> dict:
    """AnnotatedImageMetrics.evaluate_generation for compilation_success and EMS."""
    from PIL import Image

    image, report = results[0]
    report = report or {}
    if report.get("environment_error"):
        raise RuntimeError(
            "TeX runtime defect, not a model failure: " + report["environment_error"]
        )
    row = {
        "id": case["id"],
        "compiled": image is not None,
        "error": report.get("error"),
        "ems": 0.0,
    }
    if image is not None:
        import cv2  # noqa: F401 -- a missing scorer dependency stops the run

        reference = Image.open(io.BytesIO(case["image"])).convert("RGB")
        try:
            row["ems"] = float(ems(*padded(image.convert("RGB"), reference)))
        except Exception as caught:  # HELM scores a metric that raises as 0
            row["error"] = f"ems: {caught!r}"
    row["ems_clamped"] = max(0.0, row["ems"])
    return row


def aggregate(rows: list[dict]) -> dict:
    count = len(rows)

    def mean(values):
        return 100 * sum(values) / count if count else 0.0

    return {
        "rows": count,
        "compiled": sum(row["compiled"] for row in rows),
        "negative_ems": sum(row["ems"] < 0 for row in rows),
        "render_success_rate": mean(row["compiled"] for row in rows),
        # Primary: HELM's unclamped EMS, failures at 0 in the denominator.
        "ems": mean(row["ems"] for row in rows),
        "ems_clamped": mean(row["ems_clamped"] for row in rows),
    }
