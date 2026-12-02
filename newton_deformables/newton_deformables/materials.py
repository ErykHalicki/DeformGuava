from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """Per-particle SolverImplicitMPM parameters plus a render colour."""

    name: str
    color: tuple[float, float, float]
    density: float = 1000.0
    young_modulus: float = 1.0e15
    poisson_ratio: float = 0.3
    friction: float = 0.5
    yield_pressure: float = 1.0e15
    tensile_yield_ratio: float = 1.0
    yield_stress: float = 1.0e15
    viscosity: float = 0.0
    damping: float = 0.0
    hardening: float = 0.0
    render_scale: float = 1.5


WATER = Material("water", (0.30, 0.55, 0.95), density=1000.0, friction=0.0, yield_stress=0.0,
                 tensile_yield_ratio=1.0, viscosity=0.0, render_scale=2.3)
BROTH = Material("broth", (0.85, 0.55, 0.20), density=1050.0, friction=0.0, yield_stress=0.0,
                 tensile_yield_ratio=1.0, viscosity=0.0, render_scale=2.3)
TOFU = Material("tofu", (0.96, 0.93, 0.80), density=1050.0, young_modulus=3.0e5, poisson_ratio=0.35,
                friction=0.3)
CARROT = Material("carrot", (0.95, 0.45, 0.10), density=1050.0, young_modulus=1.0e6, poisson_ratio=0.3,
                  friction=0.3)
ROPE = Material("rope", (0.80, 0.18, 0.18), density=600.0, young_modulus=5.0e5, poisson_ratio=0.3,
                friction=0.6)
CLOTH = Material("cloth", (0.20, 0.45, 0.80), density=300.0, young_modulus=2.0e4, poisson_ratio=0.25,
                 friction=0.6)
TSHIRT = Material("tshirt", (0.90, 0.75, 0.15), density=300.0, young_modulus=2.0e4, poisson_ratio=0.25,
                  friction=0.6)
