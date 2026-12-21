"""Frozen two-player policies for the SGE State -> Action API."""

from .dinoboard import dinoboard
from .resnet import resnet

__all__ = ["dinoboard", "resnet"]
