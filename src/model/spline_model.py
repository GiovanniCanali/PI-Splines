import torch
from pina.model import SplineSurface


class SplineModel(torch.nn.Module):
    """
    Spline-based model for 2D problems.
    """

    def __init__(self, order, n_knots, min_, max_, mask_type="wall"):
        """
        Initialize the Spline Model.
        """
        super().__init__()

        # Create the spline surface
        self.spline = SplineSurface(
            orders=[order, order],
            knots_u={"n": n_knots, "min": min_, "max": max_, "mode": "auto"},
            knots_v={"n": n_knots, "min": min_, "max": max_, "mode": "auto"},
            control_points=None,
        )

        # Create a mask for freezing outer control points
        mask = torch.zeros_like(self.spline.control_points)
        if mask_type == "wall":
            mask[1:-1, 1:-1] = 1.0
        elif mask_type == "temporal":
            mask[1:-1, :] = 1.0
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")
        self.register_buffer("mask", mask)

        # Register a hook to zero gradients for frozen parts
        def freeze_outer_hook(grad):
            return grad * self.mask

        self.spline.control_points.register_hook(freeze_outer_hook)

    def forward(self, x):
        """
        Forward pass through the spline surface.
        """
        return self.spline(x)
