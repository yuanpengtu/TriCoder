"""Bounded, hash-bound RGB/edge observations adapted from an earlier prototype.

Only original, permitted model input bytes and that candidate's render bytes
may be supplied. Inputs remain unregistered and unresized. A black difference
map is an observation, not a correctness or geometry reward. This utility
neither reads benchmark references nor modifies the model processor or history.
"""

import hashlib
import json
from io import BytesIO

from PIL import __version__ as pillow_version, Image, ImageChops, ImageFilter

VIEWS = ("Image_005", "Image_015", "Image_025", "Image_035")
MAX_IMAGE_PIXELS = 4194304
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MODEL_FAILURES = frozenset({"syntax_error", "model_error", "missing_render", "timeout"})


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _digest(record):
    return _hash(
        json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def _rgb(data):
    if not isinstance(data, bytes) or not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Feedback images must be bounded, immutable encoded bytes")
    with Image.open(BytesIO(data)) as image:
        if (
            image.width * image.height > MAX_IMAGE_PIXELS
            or getattr(image, "n_frames", 1) != 1
            or image.mode not in {"RGB", "RGBA", "L"}
        ):
            raise ValueError("Use bounded, single-frame RGB, RGBA or luminance images")
        image.load()
        if image.mode == "RGBA":
            return Image.alpha_composite(
                Image.new("RGBA", image.size, "white"), image
            ).convert("RGB")
        return image.convert("RGB")


def _edges(image):
    if min(image.size) < 3:
        raise ValueError("Edge maps require at least three pixels in each dimension")
    edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
    result = Image.new("L", image.size, 0)
    result.paste(edges.crop((1, 1, image.width - 1, image.height - 1)), (1, 1))
    return result


def difference_observations(
    inputs,
    renders,
    *,
    input_hashes,
    render_hashes,
    code_sha256,
    domain,
    status,
    include_edges=False,
):
    """Return a replayable manifest and PNG bytes, never silently fill missing views."""
    if domain not in {"svg", "blender"} or type(include_edges) is not bool:
        raise ValueError("Use the explicit SVG or four-view Blender feedback contract")
    permitted = ("image",) if domain == "svg" else VIEWS
    if (
        not all(
            isinstance(x, dict) for x in (inputs, renders, input_hashes, render_hashes)
        )
        or list(inputs) != list(permitted)
        or list(input_hashes) != list(permitted)
        or list(renders) != [v for v in permitted if v in renders]
        or list(render_hashes) != list(renders)
        or (status == "ok" and list(renders) != list(permitted))
        or status not in {"ok", *MODEL_FAILURES}
        or not isinstance(code_sha256, str)
        or len(code_sha256) != 64
        or any(c not in "0123456789abcdef" for c in code_sha256)
    ):
        raise ValueError(
            "Invalid permitted view order, candidate identity or model-failure status"
        )
    decoded_inputs = {}
    for view in permitted:
        if (
            not isinstance(inputs[view], bytes)
            or _hash(inputs[view]) != input_hashes[view]
        ):
            raise ValueError("Permitted input identity changed")
        decoded_inputs[view] = _rgb(inputs[view])
    for view, data in renders.items():
        if not isinstance(data, bytes) or _hash(data) != render_hashes[view]:
            raise ValueError("Candidate render identity changed")
    spec = {
        "schema_version": 1,
        "domain": domain,
        "alignment": "no_registration_no_resize",
        "alpha": "composite_over_white",
        "method": "absolute_rgb_and_edge_difference"
        if include_edges
        else "absolute_rgb_difference",
        "edge_operator": "pillow_find_edges_luma8_zero_border_1"
        if include_edges
        else None,
        "max_image_pixels": MAX_IMAGE_PIXELS,
        "max_image_bytes": MAX_IMAGE_BYTES,
        "pillow": pillow_version,
    }
    pairs, payloads = [], {}
    for view, data in renders.items():
        target, candidate = decoded_inputs[view], _rgb(data)
        if target.size != candidate.size:
            raise ValueError(
                "Corresponding inputs and renders must have identical sizes"
            )
        results = [("rgb", ImageChops.difference(target, candidate))]
        if include_edges:
            results.append(
                ("edge", ImageChops.difference(_edges(target), _edges(candidate)))
            )
        for feature, result in results:
            buffer = BytesIO()
            result.save(buffer, format="PNG")
            name, encoded = f"{view}-{feature}.png", buffer.getvalue()
            payloads[name] = encoded
            pairs.append(
                {
                    "view": view,
                    "feature": feature,
                    "size": list(target.size),
                    "file": name,
                    "input_sha256": input_hashes[view],
                    "render_sha256": render_hashes[view],
                    "sha256": _hash(encoded),
                }
            )
    binding = {
        "kind": "tricoder_difference_observation_v1",
        "spec": spec,
        "input_hashes": dict(input_hashes),
        "code_sha256": code_sha256,
        "feedback_status": status,
        "pairs": pairs,
        "missing_views": [v for v in permitted if v not in renders],
    }
    return {**binding, "binding_sha256": _digest(binding)}, payloads


def verify_observations(record, payloads, inputs, renders, **contract):
    """Recompute bytes, specification and provenance before processor admission."""
    expected, expected_payloads = difference_observations(inputs, renders, **contract)
    if record != expected or payloads != expected_payloads:
        raise ValueError(
            "Difference observations changed or belong to another candidate/input"
        )
    return expected
