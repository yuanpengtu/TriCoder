"""Verified image history and actual Qwen3-VL multimodal position encoding."""

import hashlib
from io import BytesIO
from pathlib import Path

from tricoder.training.feedback.visual_feedback import (
    _rgb,
    difference_observations,
    MAX_IMAGE_BYTES,
    MODEL_FAILURES,
    verify_observations,
    VIEWS,
)

from .config import integer, pin


def image_bytes(value):
    from PIL import Image

    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Original image exceeds the observation byte budget")
        value = path.read_bytes()
    elif isinstance(value, dict):
        value = value.get("bytes") or image_bytes(value.get("path"))
    if isinstance(value, Image.Image):
        buffer = BytesIO()
        value.save(buffer, format="PNG")
        value = buffer.getvalue()
    image = _rgb(value)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_hashes(images):
    return [hashlib.sha256(image_bytes(image)).hexdigest() for image in images]


def feedback(inputs, renders, *, domain, code_sha256, status, mode):
    """Only permitted input/render bytes are visible; no scores or reference code."""
    if (
        mode not in ("ordinary", "rgb", "rgb_edge")
        or domain not in ("svg", "blender")
        or status not in ("ok", *MODEL_FAILURES)
    ):
        raise ValueError("Only classified model results may become native observations")
    pin(code_sha256)
    views = ("image",) if domain == "svg" else VIEWS
    if (
        list(inputs) != list(views)
        or list(renders) != [v for v in views if v in renders]
        or status == "ok"
        and list(renders) != list(views)
    ):
        raise ValueError("Exact permitted view identities/order are required")
    input_hashes = {v: hashlib.sha256(data).hexdigest() for v, data in inputs.items()}
    render_hashes = {v: hashlib.sha256(data).hexdigest() for v, data in renders.items()}
    targets, candidates = (
        {v: _rgb(data) for v, data in inputs.items()},
        {v: _rgb(data) for v, data in renders.items()},
    )
    mismatch = any(targets[v].size != image.size for v, image in candidates.items())
    payloads, binding = {}, None
    difference_status = (
        "not_requested"
        if mode == "ordinary"
        else "dimension_mismatch"
        if mismatch
        else "ok"
    )
    if mode != "ordinary" and not mismatch:
        contract = dict(
            input_hashes=input_hashes,
            render_hashes=render_hashes,
            code_sha256=code_sha256,
            domain=domain,
            status=status,
            include_edges=mode == "rgb_edge",
        )
        binding, payloads = difference_observations(inputs, renders, **contract)
        verify_observations(binding, payloads, inputs, renders, **contract)
    images, labels = [], []
    for v, image in candidates.items():
        images.append(image)
        labels.append(v + " candidate render")
        for feature in ("rgb", "edge"):
            name = f"{v}-{feature}.png"
            if name in payloads:
                images.append(_rgb(payloads[name]))
                labels.append(v + " absolute " + feature + " difference")
    text = "Render status: " + status + ". "
    text += (
        "Image order: " + "; ".join(labels) + ". "
        if labels
        else "No candidate view was produced. "
    )
    text += (
        "Difference coverage: "
        + difference_status
        + "; no alignment or resize. Return a revised complete program, not a patch."
    )
    return {
        "images": images,
        "text": text,
        "record": {
            "domain": domain,
            "code_sha256": code_sha256,
            "status": status,
            "input_hashes": input_hashes,
            "render_hashes": render_hashes,
            "difference_status": difference_status,
            "difference_binding": binding,
            "features": list(payloads),
            "image_hashes": image_hashes(images),
        },
    }


def encode_observation(
    processor, previous_ids, images, text, *, min_pixels, max_pixels
):
    from verl.utils.dataset import process_image

    if (
        "Qwen3VLProcessor" not in type(processor).__name__
        or not previous_ids
        or not isinstance(text, str)
        or not text
    ):
        raise ValueError(
            "Use the actual admitted Qwen3-VL processor and native prior generation"
        )
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
    message = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tokenizer = processor.tokenizer
    # A length-finished generation may lack the chat EOS. Closing it is
    # environment context with zero loss, never an invented sampled token.
    ending = (
        "\n"
        if previous_ids[-1] == tokenizer.eos_token_id
        else tokenizer.decode([tokenizer.eos_token_id]) + "\n"
    )
    message = ending + message
    processed = [process_image(image, min_pixels, max_pixels) for image in images]
    if processed:
        encoded = processor(
            images=processed,
            text=[message],
            add_special_tokens=False,
            return_tensors="pt",
        )
    else:
        encoded = tokenizer([message], add_special_tokens=False, return_tensors="pt")
    return {
        "raw_ids": tokenizer.encode(message, add_special_tokens=False),
        "expanded_ids": encoded["input_ids"][0].tolist(),
        "images": list(images),
    }


def pack_layouts(
    rows,
    processor,
    *,
    prompt_width,
    response_width,
    min_pixels,
    max_pixels,
    max_images,
    device,
):
    """Pad context/response separately and recompute RoPE with ALL image grids."""
    import torch
    from verl.models.transformers.qwen3_vl import get_rope_index
    from verl.utils.dataset import process_image

    for name, value in (
        ("prompt_width", prompt_width),
        ("response_width", response_width),
        ("max_images", max_images),
    ):
        integer(value, name, 1, 131072)
    if not rows or "Qwen3VLProcessor" not in type(processor).__name__:
        raise ValueError("Actual multimodal processor and complete rows are required")
    result = {
        key: []
        for key in (
            "prompts",
            "responses",
            "input_ids",
            "attention_mask",
            "response_mask",
            "position_ids",
        )
    }
    admitted_images = []
    for layout, images in rows:
        if (
            not 1 <= len(images) <= max_images
            or len(layout.prompt_ids) > prompt_width
            or len(layout.response_ids) > response_width
        ):
            raise ValueError(
                "Native history exceeds the declared image/token capacity; never truncate"
            )
        processed = [process_image(image, min_pixels, max_pixels) for image in images]
        features = processor.image_processor(images=processed, return_tensors="pt")
        pad = processor.tokenizer.pad_token_id
        left, right = (
            prompt_width - len(layout.prompt_ids),
            response_width - len(layout.response_ids),
        )
        prompts, responses = (
            [pad] * left + list(layout.prompt_ids),
            list(layout.response_ids) + [pad] * right,
        )
        ids = torch.tensor(prompts + responses, dtype=torch.long)
        attention = torch.tensor(
            [0] * left + list(layout.attention_mask) + [0] * right, dtype=torch.long
        )
        image_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
        expected_image_tokens = int(
            (
                features["image_grid_thw"].prod(-1)
                // processor.image_processor.merge_size**2
            ).sum()
        )
        if int(((ids == image_id) & attention.bool()).sum()) != expected_image_tokens:
            raise ValueError(
                "Native image placeholder expansion differs from the complete image history"
            )
        vision_positions = get_rope_index(
            processor,
            input_ids=ids,
            image_grid_thw=features["image_grid_thw"],
            attention_mask=attention,
        )
        text_positions = torch.clamp(attention.cumsum(-1) - 1, min=0).unsqueeze(0)
        values = {
            "prompts": torch.tensor(prompts),
            "responses": torch.tensor(responses),
            "input_ids": ids,
            "attention_mask": attention,
            "response_mask": torch.tensor(list(layout.response_mask) + [0] * right),
            "position_ids": torch.cat((text_positions, vision_positions), dim=0),
        }
        for key, value in values.items():
            result[key].append(value)
        # Preserve original PILs: the native actor repeats precisely the same
        # pixel preprocessing, separately keyed by branch and image content.
        admitted_images.append(list(images))
    return {
        key: torch.stack(values).to(device) for key, values in result.items()
    }, admitted_images
