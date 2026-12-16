"""Immutable opt-in configuration; baseline omission stays disabled."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, fields

from tricoder.training.feedback.trajectory_controls import CONTROLS

BINDINGS = frozenset(
    {
        "checkpoint_sha256",
        "processor_sha256",
        "train_manifest_sha256",
        "renderer_sha256",
        "scorer_sha256",
    }
)
MODELS = frozenset(
    {
        "Qwen/Qwen3-VL-8B-Instruct",
        "DocTron-Hub/VinciCoder-8B-SFT",
        "DocTron-Hub/VinciCoder-8B",
    }
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def pin(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("An explicit SHA-256 binding is required")
    return value


def integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in {minimum}..{maximum}")
    return value


def number(value, name, minimum=0.0, maximum=1.0):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be a bounded finite number")
    return value


@dataclass(frozen=True)
class NativeConfig:
    schema_version: int = 1
    enabled: bool = False
    model_id: str = "DocTron-Hub/VinciCoder-8B-SFT"
    bindings: tuple = ()
    domains: tuple = ("svg",)
    group_size: int = 8
    max_revisions: int = 2
    feedback_mode: str = "rgb_edge"
    process_weight: float = 0.0
    process_gamma: float = 1.0
    max_prefixes: int = 4
    control: str = "outcome_only"
    geometry_weight: float = 0.0
    geometry_scale: float | None = None
    cd_threshold: float | None = None
    max_prompt_tokens: int = 16384
    max_response_tokens: int = 16384
    turn_token_limit: int = 4096
    max_model_tokens: int = 32768
    max_images: int = 20
    min_pixels: int = 3136
    max_pixels: int = 1048576
    cache_capacity: int = 128
    seed: int = 1

    @classmethod
    def load(cls, raw):
        if raw is None:
            return cls()
        if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown or invalid native research configuration")
        value = dict(raw)
        binding = value.get("bindings", {})
        if not isinstance(binding, dict) or set(binding) - (
            BINDINGS | {"calibration_sha256", "geometry_transport_sha256"}
        ):
            raise ValueError("Invalid research asset bindings")
        value["bindings"] = tuple(sorted((k, pin(v)) for k, v in binding.items()))
        domains = value.get("domains", ["svg"])
        if (
            not isinstance(domains, (list, tuple))
            or not domains
            or any(
                not isinstance(x, str) or x not in ("svg", "blender") for x in domains
            )
            or len(set(domains)) != len(domains)
        ):
            raise ValueError("Only explicit SVG and Blender domains are supported")
        value["domains"] = tuple(domains)
        return cls(**value)

    def __post_init__(self):
        try:
            binding = dict(self.bindings)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid research asset bindings") from error
        if set(binding) - (
            BINDINGS | {"calibration_sha256", "geometry_transport_sha256"}
        ):
            raise ValueError("Unknown research asset bindings")
        object.__setattr__(
            self, "bindings", tuple(sorted((k, pin(v)) for k, v in binding.items()))
        )
        if (
            not isinstance(self.domains, (list, tuple))
            or not self.domains
            or any(
                not isinstance(x, str) or x not in ("svg", "blender")
                for x in self.domains
            )
            or len(set(self.domains)) != len(self.domains)
        ):
            raise ValueError("Only explicit SVG and Blender domains are supported")
        object.__setattr__(self, "domains", tuple(self.domains))
        if "geometry_transport_sha256" in binding and self.domains != ("blender",):
            raise ValueError("The separately pinned ARM transport is Blender-only")
        result = self
        integer(result.schema_version, "schema_version", 1, 1)
        if (
            type(result.enabled) is not bool
            or not isinstance(result.model_id, str)
            or result.model_id not in MODELS
        ):
            raise ValueError(
                "An explicit enable flag and actual original-architecture 8B model are required"
            )
        if result.enabled and not BINDINGS <= set(binding):
            raise ValueError("Enabled native hooks require every asset binding")
        for name, low, high in (
            ("group_size", 2, 8),
            ("max_revisions", 2, 8),
            ("max_prefixes", 1, 64),
            ("max_prompt_tokens", 1, 131072),
            ("max_response_tokens", 1, 131072),
            ("turn_token_limit", 1, 32768),
            ("max_model_tokens", 1, 262144),
            ("max_images", 1, 64),
            ("min_pixels", 784, 4194304),
            ("max_pixels", 784, 4194304),
            ("cache_capacity", 1, 1024),
            ("seed", 0, 2**31 - 1),
        ):
            integer(getattr(result, name), name, low, high)
        if (
            result.max_prompt_tokens + result.max_response_tokens
            > result.max_model_tokens
            or result.turn_token_limit > result.max_response_tokens
        ):
            raise ValueError(
                "Declared native token capacities exceed the model envelope"
            )
        if result.min_pixels > result.max_pixels:
            raise ValueError("Processor minimum pixels exceed its declared maximum")
        if (
            result.feedback_mode not in ("ordinary", "rgb", "rgb_edge")
            or result.control not in CONTROLS
        ):
            raise ValueError("Unknown feedback or trajectory control")
        number(result.process_weight, "process_weight")
        number(result.process_gamma, "process_gamma", 1e-12)
        number(result.geometry_weight, "geometry_weight")
        if result.process_weight and "svg" not in result.domains:
            raise ValueError("SVG process credit needs an admitted SVG domain")
        geometry = result.geometry_weight > 0 or result.control in (
            "mask_only",
            "combined",
        )
        if geometry:
            if "blender" not in result.domains or "calibration_sha256" not in binding:
                raise ValueError(
                    "Geometry interventions need Blender and a frozen development calibration"
                )
            number(result.geometry_scale, "geometry_scale", 1e-12, 1e12)
            number(result.cd_threshold, "cd_threshold", 0, 1e12)
        elif result.geometry_scale is not None or result.cd_threshold is not None:
            raise ValueError(
                "Geometry settings cannot silently enable an unrequested intervention"
            )

    def to_dict(self):
        value = asdict(self)
        value["bindings"] = dict(self.bindings)
        value["domains"] = list(self.domains)
        return value

    @property
    def digest(self):
        return hashlib.sha256(canonical(self.to_dict())).hexdigest()
