"""Pure, opt-in GVPM and final-geometry controls adapted from an earlier prototype (revision 8d4b6200).

These reference algorithms do not install a native loss hook. Runtime admission
must bind complete groups, actual sampled token spans and host-only final meshes.
In particular, official benchmark targets must not supply training geometry.
"""

import math

CONTROLS = ("outcome_only", "mask_only", "clamp_only", "combined")
MODEL_FAILURES = frozenset({"syntax_error", "model_error", "missing_mesh", "timeout"})


def _number(value, name, *, maximum=None, positive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"Invalid {name}")
    return value


def _distance(status, cd):
    if status == "ok":
        return _number(cd, "measured unaligned Chamfer")
    if status not in MODEL_FAILURES or cd is not None:
        raise ValueError("Only classified model failures may omit a distance")
    return None


def loss_mask(record, *, cd_threshold, control):
    """Keep through the first accepted complete revision; preserve late recovery."""
    _number(cd_threshold, "geometry acceptance threshold")
    if control not in CONTROLS:
        raise ValueError("Unknown trajectory control")
    mask, ids = list(record["response_mask"]), record["response_ids"]
    if (
        not mask
        or not isinstance(ids, list)
        or len(ids) != len(mask)
        or any(type(x) is not int or x < 0 for x in ids)
        or any(type(x) is not int or x not in (0, 1) for x in mask)
        or not isinstance(record["generations"], list)
        or not record["generations"]
    ):
        raise ValueError("Invalid complete native trajectory")
    previous, covered, cutoff = 0, set(), None
    for turn, generation in enumerate(record["generations"], 1):
        if not isinstance(generation, dict):
            raise ValueError("Generation metadata must be records")
        span = generation.get("response_span")
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ValueError("Each generation needs an explicit sampled-token span")
        start, end = span
        if (
            type(start) is not int
            or type(end) is not int
            or not previous <= start < end <= len(mask)
            or not isinstance(generation.get("ids"), list)
            or any(type(x) is not int or x < 0 for x in generation["ids"])
            or ids[start:end] != generation.get("ids")
            or any(m != 1 for m in mask[start:end])
        ):
            raise ValueError("Spans must identify actual sampled full-program tokens")
        covered.update(range(start, end))
        previous = end
        evidence = record["geometry_progress"][str(turn)]
        revision = evidence["mesh"]["revision"]
        if type(revision) is not int or revision != turn:
            raise ValueError("Geometry does not identify the sampled revision")
        cd = _distance(evidence["mesh"]["status"], evidence["cd"])
        if cd is not None and cutoff is None and cd <= cd_threshold:
            cutoff = end
    if covered != {i for i, m in enumerate(mask) if m}:
        raise ValueError("Every sampled loss token needs exactly one generation span")
    if cutoff is not None and control in ("mask_only", "combined"):
        mask[cutoff:] = [0] * (len(mask) - cutoff)
    if not any(mask):
        raise ValueError("Empty trainable trajectory; abort its complete group")
    return mask


def adjust(advantages, native_mask, keep_mask, control):
    """Never unmask observations or silently mask an outcome-only control."""
    if (
        control not in CONTROLS
        or not advantages
        or not len(advantages) == len(native_mask) == len(keep_mask)
    ):
        raise ValueError("Invalid trajectory-control vectors")
    result = []
    for value, native, keep in zip(advantages, native_mask, keep_mask):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Advantages must be finite numbers")
        if (
            type(native) is not int
            or type(keep) is not int
            or not 0 <= keep <= native <= 1
            or (control in ("outcome_only", "clamp_only") and keep != native)
        ):
            raise ValueError(
                "An intervention cannot change the wrong mask or unmask observations"
            )
        result.append(
            (max(0.0, value) if control in ("clamp_only", "combined") else value) * keep
        )
    return result


def geometry_reward(base_quality, cd, *, status, scale, weight, metric):
    """Blend final-code unaligned CD only; never select the best historical mesh."""
    _number(base_quality, "base quality", maximum=1)
    _number(scale, "geometry scale", positive=True)
    _number(weight, "geometry weight", maximum=1)
    if metric != "unaligned_chamfer_exp":
        raise ValueError(
            "Freeze the unaligned metric; yaw-aligned benchmark CD is different"
        )
    distance = _distance(status, cd)
    geometry = math.exp(-distance / scale) if distance is not None else 0.0
    return {
        "reward": (1 - weight) * base_quality + weight * geometry,
        "geometry_quality": geometry,
        "base_quality": base_quality,
        "metric": metric,
        "scale": scale,
        "weight": weight,
    }
