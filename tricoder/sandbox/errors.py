"""Dependency-free exception shared by renderer and reward contracts."""


class RenderInfrastructureError(RuntimeError):
    """An unavailable runtime must stop a run, not penalize generated code."""
