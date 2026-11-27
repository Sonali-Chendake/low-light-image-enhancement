"""
Backward compatibility module for PhysRetinexLoss.
"""
from .physics_losses import PhysRetinexLoss, charbonnier_loss, local_mean, local_variance

# Compatibility alias
PhysRetinexV5Losses = PhysRetinexLoss

__all__ = [
    'PhysRetinexLoss',
    'PhysRetinexV5Losses',
    'charbonnier_loss',
    'local_mean',
    'local_variance'
]
