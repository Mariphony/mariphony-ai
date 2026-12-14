"""Physics-aware signal augmentation and acoustic front ends."""

from mariphony_ai.augment.physics_augment import (
    PCEN,
    PhysicsDomainAugment,
    geometric_spreading_loss_db,
)

__all__ = ["PCEN", "PhysicsDomainAugment", "geometric_spreading_loss_db"]
