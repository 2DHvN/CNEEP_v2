"""Scalar AMB entry point for the shared ThermForceNEEP CNN."""
from .therm_force_neep import ThermForceNEEP as FieldCNN


class ThermForceNEEP(FieldCNN):
    def __init__(self, radius, width=64, depth=3):
        super().__init__(radius, channels=1, width=width, depth=depth)
