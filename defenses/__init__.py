"""
Defense Mechanisms Package

Implements defense against retaliatory attacks including DP-unlearning,
embedding obfuscation, and randomized trajectories.
"""

from .defenses import (
    DPUnlearner,
    EmbeddingObfuscator,
    RandomizedUnlearner,
    DefenseOrchestrator
)

__all__ = [
    'DPUnlearner',
    'EmbeddingObfuscator',
    'RandomizedUnlearner',
    'DefenseOrchestrator'
]
