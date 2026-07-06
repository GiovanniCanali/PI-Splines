from lightning.pytorch import Callback
from pina.model.block import KANBlock
from collections import defaultdict
from pina import LabelTensor
import torch


def _get_current_support(knots, order):
    """
    Get the current support of a spline from its knots.

    :param torch.Tensor knots: The knots of the spline.
    :param int order: The order of the spline.
    :return: A tuple representing the current support of the spline.
    :rtype: tuple[torch.Tensor, torch.Tensor]
    """
    return (knots[:, order - 1], knots[:, -order])


def _build_clamped_quantile_knots(
    samples,
    order,
    n_knots,
    old_knots,
    grid_eps,
    q_low,
    q_high,
    margin,
    update_rate,
):
    """
    Build clamped quantile knots for a spline.

    :param torch.Tensor samples: The collected samples from the layer.
    :param int order: The order of the spline.
    :param int n_knots: The total number of knots.
    :param torch.Tensor old_knots: The old knots of the spline.
    :param float grid_eps: The epsilon for grid adaptation.
    :param float q_low: The lower quantile.
    :param float q_high: The upper quantile.
    :param float margin: The margin for the support.
    :param float update_rate: The update rate for the support.
    :raise ValueError: If the total number of knots is too small for the given
        order.
    :return: The new knots for the spline.
    :rtype: torch.Tensor
    """
    # Get the current support of the old spline
    old_left, old_right = _get_current_support(old_knots, order)

    # Get low and high quantiles of the samples to determine new support
    low = torch.quantile(samples, q_low, dim=0)
    high = torch.quantile(samples, q_high, dim=0)

    # Adapt the support with a margin to avoid clipping
    width = torch.clamp(high - low, min=1e-6)
    low, high = low - margin * width, high + margin * width

    # Update the support with a moving average to avoid abrupt changes
    low = (1.0 - update_rate) * old_left + update_rate * low
    high = (1.0 - update_rate) * old_right + update_rate * high

    # Ensure the new support is at least as wide as the old support
    low = torch.minimum(low, old_left)
    high = torch.maximum(high, old_right)

    # Determine the number of internal knots needed
    n_int = n_knots - 2 * order
    if n_int < 0:
        raise ValueError(f"n_knots={n_knots} is too small for order={order}.")

    # Repeat the left and right support points to create clamped knots
    left_repeated = low[:, None].repeat(1, order)
    right_repeated = high[:, None].repeat(1, order)

    # If there are no internal knots, return the clamped knots directly
    if n_int == 0:
        return torch.cat([left_repeated, right_repeated], dim=1)

    # Compute the internal knots using quantiles of the samples
    probs = torch.linspace(
        0.0,
        1.0,
        n_int + 2,
        device=samples.device,
    )[1:-1]

    # Compute the internal knots as a combination of adaptive and uniform knots
    adaptive_int = torch.quantile(samples, probs, dim=0).T
    uniform_int = low[:, None] + (high - low)[:, None] * probs[None, :]
    internal = (1.0 - grid_eps) * adaptive_int + grid_eps * uniform_int

    # Keep internal knots inside support
    internal = torch.maximum(internal, low[:, None])
    internal = torch.minimum(internal, high[:, None])
    internal = internal.sort(dim=1).values

    return torch.cat([left_repeated, internal, right_repeated], dim=1)


def _refit_points(samples, left, right, min_points, max_points):
    """
    Build points used to preserve the old spline after changing the grid.

    :param torch.Tensor samples: The collected samples from the layer.
    :param torch.Tensor left: The left support of the spline.
    :param torch.Tensor right: The right support of the spline.
    :param int min_points: Minimum number of points to use for refitting.
    :param int max_points: Maximum number of points to use for refitting.
    :raise ValueError: If not enough valid points can be generated.
    :return: A tensor of points to use for refitting the spline.
    :rtype: torch.Tensor
    """
    # Extract points at random if too many for memory reasons
    if samples.shape[0] > max_points:
        idx = torch.randperm(samples.shape[0], device=samples.device)
        samples = samples[idx[:max_points]]

    # Determine the number of uniform points to add
    n_uniform = max(min_points - samples.shape[0], 0)
    n_uniform = max(n_uniform, min_points // 2)

    # Add uniform points across the support to ensure coverage
    t = torch.linspace(0.0, 1.0, n_uniform, device=samples.device)
    uniform = left[None, :] + t[:, None] * (right - left)[None, :]

    # Add the left and right support points to ensure coverage
    lower = left[None, :]
    upper = right[None, :]

    # Concatenate all points to evaluate the spline on
    pts = torch.cat([samples, uniform, lower, upper], dim=0)

    # Remove NaNs and Infs to avoid numerical issues during refitting
    valid = torch.isfinite(pts).all(dim=1)
    pts = pts[valid]

    # Raise an error if not enough valid points are available for refitting
    if pts.shape[0] < min_points:
        raise RuntimeError(
            f"Not enough valid refit points. Got {pts.shape[0]}, "
            f"need at least {min_points}."
        )

    return pts


def _refit_spline(layer, new_knots, pts, trainer):
    """
    Refit the spline control points to preserve the old spline function after
    changing the knots.

    :param KANBlock layer: The layer containing the spline to refit.
    :param torch.Tensor new_knots: The new knots for the spline.
    :param torch.Tensor pts: The points at which to evaluate the old spline.
    :param Trainer trainer: The trainer used to update optimizer state.
    """
    # Get the old spline and its control points
    spline, old_ctrl = layer.spline, layer.spline.control_points

    # Disable gradient computation for refitting to avoid affecting training
    with torch.no_grad():

        # Evaluate the old spline at the specified points to get the old outputs
        old_basis = spline.basis(pts)
        y_old = torch.einsum("bsc,soc->bso", old_basis, old_ctrl)

        # Evaluate the new spline basis at the same points
        spline.knots = new_knots
        new_basis = spline.basis(pts)

        # Solve the linear system to find new control points
        A, Y = new_basis.permute(1, 0, 2), y_old.permute(1, 0, 2)

        # Ridge regularization
        AtA, AtY = A.transpose(-1, -2) @ A, A.transpose(-1, -2) @ Y
        eye = 1e-6 * torch.eye(AtA.shape[-1], device=A.device)[None, :, :]
        coeff = torch.linalg.solve(AtA + eye, AtY)
        new_control_points = coeff.permute(0, 2, 1).contiguous()

        # If shape is unchanged, preserve optimizer state and just copy
        if old_ctrl.shape == new_control_points.shape:
            old_ctrl.copy_(new_control_points)
            return

        # Otherwise, replace the control points with the new ones
        spline.control_points = new_control_points
        new_param = spline.control_points

        # Update optimizer state to replace old control points with new ones
        if trainer is not None:
            for optimizer in trainer.optimizers:
                for group in optimizer.param_groups:
                    for i, p in enumerate(group["params"]):
                        if p is old_ctrl:
                            group["params"][i] = new_param

                # Drop old optimizer state
                if old_ctrl in optimizer.state:
                    optimizer.state.pop(old_ctrl, None)


class KANRefinementCallback(Callback):
    """
    Callback for adaptive grid refinement of KAN-like blocks during training.
    """

    def __init__(
        self,
        every_n_epochs,
        last_refinement_epoch,
        max_samples=4096,
        min_samples=128,
        q_low=0.01,
        q_high=0.99,
        margin=0.05,
        grid_eps=0.05,
        update_rate=0.5,
        refine_by=2,
        max_n_knots=40,
        samples_per_interval_to_refine=300,
        max_refit_points=8192,
    ):
        """
        Initialization of the :class:`KANRefinementCallback` class.

        :param int every_n_epochs: The frequency of refinement in epochs.
        :param int last_refinement_epoch: The epoch at which to stop refinement.
        :param int max_samples: The maximum number of samples to store per
            layer. Default is ``4096``.
        :param int min_samples: The minimum number of samples required to
            trigger refinement. Default is ``128``.
        :param float q_low: The lower quantile for determining new support.
            Default is ``0.01``.
        :param float q_high: The upper quantile for determining new support.
            Default is ``0.99``.
        :param float margin: The margin for the support to avoid clipping.
            Default is ``0.05``.
        :param float grid_eps: The epsilon for grid adaptation.
            Default is ``0.05``.
        :param float update_rate: The update rate for the support to avoid
            abrupt changes. Default is ``0.5``.
        :param int refine_by: The number of knots to add during refinement.
            Default is ``2``.
        :param int max_n_knots: The maximum number of knots allowed for the
            spline. Default is ``40``.
        :param int samples_per_interval_to_refine: The minimum number of samples
            per interval to trigger refinement. Default is ``300``.
        :param int max_refit_points: The maximum number of points to use for
            refitting the spline. Default is ``8192``.
        """
        super().__init__()

        # Store the parameters for adaptive grid refinement
        self.every_n_epochs = every_n_epochs
        self.last_refinement_epoch = last_refinement_epoch
        self.max_samples = max_samples
        self.min_samples = min_samples
        self.q_low = q_low
        self.q_high = q_high
        self.margin = margin
        self.grid_eps = grid_eps
        self.update_rate = update_rate
        self.refine_by = refine_by
        self.max_n_knots = max_n_knots
        self.samples_per_interval_to_refine = samples_per_interval_to_refine
        self.max_refit_points = max_refit_points

        # Initialize internal state for storing hooks, samples, and modules
        self._handles = []
        self._samples = defaultdict(list)
        self._modules = {}

    def on_fit_start(self, trainer, pl_module):
        """
        Register hooks on all KAN-like blocks.

        :param Trainer trainer: The trainer.
        :param LightningModule pl_module: The Lightning module being trained.
        """
        # Loop through all named modules in the Lightning module
        for name, module in pl_module.named_modules():

            if isinstance(module, KANBlock):
                self._modules[name] = module
                handle = module.register_forward_pre_hook(
                    self._make_input_hook(name)
                )
                self._handles.append(handle)

    def on_fit_end(self, trainer, pl_module):
        """
        Remove hooks and clear stored samples and modules at end of training.

        :param Trainer trainer: The trainer.
        :param LightningModule pl_module: The Lightning module being trained.
        """
        # Remove all registered hooks and clear stored samples and modules
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._samples.clear()
        self._modules.clear()

    def _make_input_hook(self, name):
        """
        Make a forward pre-hook to collect input samples for a given KAN-like
        block.

        :param str name: The name of the KAN-like block.
        :return: A forward pre-hook function that collects input samples.
        :rtype: Callable
        """

        def hook(module, inputs):
            """
            Hook function to collect input samples for a given KAN-like block.

            :param KANBlock module: The KAN-like block being hooked.
            :param tuple[torch.Tensor] inputs: The input tensors to the block.
            """
            # Detach the input tensor
            x = inputs[0].detach()
            if isinstance(x, LabelTensor):
                x = x.tensor.detach()

            # Reshape the input tensor to 2D if it has more than 2 dimensions
            if x.ndim != 2:
                x = x.reshape(-1, x.shape[-1])

            # Randomly downsample per batch to avoid memory blow-up
            if x.shape[0] > self.max_samples:
                idx = torch.randperm(x.shape[0], device=x.device)
                x = x[idx[: self.max_samples]]

            # Store on CPU to avoid accumulating GPU memory
            self._samples[name].append(x.cpu())

            # Keep bounded memory per layer
            total = sum(t.shape[0] for t in self._samples[name])
            while total > self.max_samples and len(self._samples[name]) > 1:
                removed = self._samples[name].pop(0)
                total -= removed.shape[0]

        return hook

    def on_train_epoch_end(self, trainer, pl_module):
        """
        Update the spline grids at the end of each training epoch.

        :param Trainer trainer: The trainer.
        :param LightningModule pl_module: The Lightning module being trained.
        """
        # Determine the current epoch (1-indexed)
        epoch = trainer.current_epoch + 1

        # Skip refinement if not the right epoch
        if (
            epoch % self.every_n_epochs != 0
            or epoch > self.last_refinement_epoch
        ):
            return

        # Loop through all registered KAN-like blocks and update their splines
        for name, layer in self._modules.items():
            if name not in self._samples or len(self._samples[name]) == 0:
                continue

            # Concatenate all collected samples and clear the stored samples
            samples = torch.cat(self._samples[name], dim=0)
            self._samples[name].clear()

            # Skip updating if there are not enough samples for the layer
            if samples.shape[0] < self.min_samples:
                continue

            # Update the spline grid and control points for the layer
            self._update_layer(layer=layer, samples=samples, trainer=trainer)

    def _update_layer(self, layer, samples, trainer):
        """
        Update the spline grid and control points for a given KAN-like block.

        :param KANBlock layer: The layer containing the spline to update.
        :param torch.Tensor samples: The collected samples from the layer.
        :param Trainer trainer: The trainer used to update optimizer state.
        """
        # Move samples to the same device as the spline knots for computation
        samples = samples.to(device=layer.spline.knots.device)

        # Get all information about the current spline
        order = layer.spline.order
        old_knots = layer.spline.knots
        old_n_knots = old_knots.shape[-1]
        old_left, old_right = _get_current_support(old_knots, order)
        old_n_intervals = max(1, old_n_knots - 2 * order + 1)

        # Initialize new total number of knots to the old total number of knots
        new_n_knots = old_n_knots

        # Determine the number of samples per interval
        samples_per_interval = samples.shape[0] / old_n_intervals

        # Refinement criterion
        should_refine = (
            samples_per_interval >= self.samples_per_interval_to_refine
            and old_n_knots < self.max_n_knots
        )

        # If the refinement criterion is met, increase the total number of knots
        if should_refine:
            new_n_knots = min(old_n_knots + self.refine_by, self.max_n_knots)

        # Build new clamped quantile knots
        new_knots = _build_clamped_quantile_knots(
            samples=samples,
            order=order,
            n_knots=new_n_knots,
            old_knots=old_knots,
            grid_eps=self.grid_eps,
            q_low=self.q_low,
            q_high=self.q_high,
            margin=self.margin,
            update_rate=self.update_rate,
        )

        # Get the current support of the new spline
        new_left, new_right = _get_current_support(new_knots, order)

        # Determine the number of control points and points needed for refitting
        new_n_control = new_n_knots - order
        min_refit_points = max(2 * new_n_control, 32)

        # Build points used to preserve the old spline after changing the grid
        pts = _refit_points(
            samples=samples,
            left=torch.minimum(old_left, new_left),
            right=torch.maximum(old_right, new_right),
            min_points=min_refit_points,
            max_points=self.max_refit_points,
        )

        # Refit the spline control points
        _refit_spline(
            layer=layer, new_knots=new_knots, pts=pts, trainer=trainer
        )
