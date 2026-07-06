from matplotlib.colors import LinearSegmentedColormap
from matplotlib import pyplot as plt
from pina import LabelTensor
import numpy as np
import torch
import os

# Custom color map for better visualization of the fields
new_colors = plt.cm.twilight(np.linspace(0.01, 0.85, 256))
cm = LinearSegmentedColormap.from_list("twilight_trimmed", new_colors)


def plot_results(problem, solver, interval, plot_dir):
    """
    Plot prediction, solution and absolute error in a single 1x3 figure.
    """

    def plot_field(ax, func, title):
        """
        Plot a single 2D field inside a given subplot axis.
        """
        # Create a grid of points in the specified interval
        min_, max_ = interval
        x = torch.linspace(min_, max_, 100)
        y = torch.linspace(min_, max_, 100)
        xv, yv = torch.meshgrid(x, y, indexing="ij")
        pts = torch.stack([xv.flatten(), yv.flatten()], dim=1)
        pts = LabelTensor(pts, labels=problem.input_variables)

        # Compute the function values on the grid and reshape for plotting
        vals = func(pts).reshape(100, 100).detach().T

        # Create an image plot of the field
        extent = [min_, max_, min_, max_]
        im = ax.imshow(vals.cpu(), origin="lower", extent=extent, cmap=cm)
        ax.set_title(title)
        ax.set_xticks([min_, (min_ + max_) / 2, max_])
        ax.set_yticks([(min_ + max_) / 2, max_])
        ax.set_xlabel(problem.input_variables[0])
        ax.set_ylabel(problem.input_variables[1])

        return im

    # Create a context for plotting with specific settings
    with plt.rc_context(
        {
            "text.usetex": False,
            "font.family": "serif",
            "mathtext.fontset": "cm",
        }
    ):
        # Create a figure with 1 row and 3 columns for the plots
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Prediction
        im0 = plot_field(
            ax=axes[0],
            func=lambda x: solver(x),
            title="Prediction",
        )
        fig.colorbar(im0, ax=axes[0])

        # Solution
        im1 = plot_field(
            ax=axes[1],
            func=lambda x: problem.solution(x),
            title="Solution",
        )
        fig.colorbar(im1, ax=axes[1])

        # Absolute error
        im2 = plot_field(
            ax=axes[2],
            func=lambda x: torch.abs(problem.solution(x) - solver(x)),
            title="Absolute error",
        )
        fig.colorbar(im2, ax=axes[2])

        # Save and close the figure
        plt.tight_layout()
        plt.savefig(
            os.path.join(plot_dir, f"comparison.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)
