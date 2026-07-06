# External imports
from pina.model import FeedForward, KolmogorovArnoldNetwork
from pina.solver import PhysicsInformedSingleModelSolver
from pina.optim import TorchOptimizer, TorchScheduler
from torch.optim.lr_scheduler import MultiStepLR
from lightning.pytorch import seed_everything
from pina.weighting import ScalarWeighting
from pina.callback import SwitchOptimizer
from pina.domain import CartesianDomain
from pina import Trainer
import torch
import os
from pina.problem.zoo import (
    AcousticWaveProblem as PinnAcousticWaveProblem,
    Poisson2DSquareProblem as PinnPoissonProblem,
)

# Internal imports
from src.model import MultiScaleMLP, SplineModel
from src.callback import KANRefinementCallback
from src.problem import (
    SplineAcousticWaveProblem,
    SplineExponentialProblem,
    SplineHelmholtzProblem,
    PinnExponentialProblem,
    PinnHelmholtzProblem,
    SplinePoissonProblem,
)
from src.utils import (
    write_results,
    get_log_dir,
    get_img_dir,
    plot_results,
    parse_args,
)


def main():
    """
    Main function to handle both training and evaluation of the physics-informed
    model based on command line arguments.
    """
    # Parse command line arguments and set seed for reproducibility
    args = parse_args()
    seed_everything(args.seed)

    # Build the problem and model based on the provided arguments
    problem, model, interval = problem_and_model_setup(args)

    # Training setup
    if args.ckpt is None:

        # Scheduler and optimizer
        scheduler = TorchScheduler(MultiStepLR, milestones=[2000], gamma=0.1)
        optimizer = TorchOptimizer(torch.optim.Adam, lr=args.lr)

        # Weights for the acoustic wave problem
        weights = {"D": 1.0, "t0": 50.0, "d0": 10.0, "boundary": 10.0}
        weighting = ScalarWeighting(weights) if args.problem == "wave" else None

        # Solver
        solver = PhysicsInformedSingleModelSolver(
            problem=problem,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            weighting=weighting,
        )

        # Callbacks
        optim = TorchOptimizer(torch.optim.LBFGS, line_search_fn="strong_wolfe")
        epoch_switch = args.epochs - args.lbfgs
        callbacks = [SwitchOptimizer(optim, epoch_switch=epoch_switch)]

        # Add Adaptive KAN Grid Callback if the model is KAN
        if args.model == "kan":
            callbacks.append(
                KANRefinementCallback(
                    every_n_epochs=100,
                    last_refinement_epoch=args.epochs - args.lbfgs - 5,
                    max_samples=4096,
                    min_samples=128,
                    q_low=0.005,
                    q_high=0.995,
                    margin=0.05,
                    grid_eps=0.25,
                    update_rate=0.25,
                    refine_by=2,
                    max_n_knots=40,
                    samples_per_interval_to_refine=300,
                    max_refit_points=8192,
                )
            )

        # Trainer
        trainer = Trainer(
            solver=solver,
            max_epochs=args.epochs,
            callbacks=callbacks,
            accelerator="gpu",
            devices=1,
            default_root_dir=get_log_dir(args),
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.train()

    # Evaluation setup
    else:

        # Raise an error if the provided checkpoint file does not exist
        if not os.path.isfile(args.ckpt):
            raise FileNotFoundError(f"Checkpoint file not found: {args.ckpt}")

        # Load the solver
        solver = PhysicsInformedSingleModelSolver.load_from_checkpoint(
            checkpoint_path=args.ckpt, problem=problem, model=model
        ).cpu()

    # Plot
    plot_dir = get_img_dir(args)
    os.makedirs(plot_dir, exist_ok=True)
    plot_results(problem, solver, interval, plot_dir)

    # Write results to text file
    write_results(args, problem, solver)


def problem_and_model_setup(args):
    """
    Build the problem and model based on the provided arguments.
    """
    # PI-Splines
    if args.model == "spline":
        return spline_setup(args)

    # Neural architectures
    else:
        return neural_setup(args)


def spline_setup(args):
    """
    Build the problem and model for PI-Splines based on the provided arguments.
    """
    # Determine the interval and number of knots based on the problem type
    interval = [-1.0, 1.0] if args.problem == "helmholtz" else [0.0, 1.0]
    n_knots = args.ctrl + args.order

    # Build the domain and sample points based on the problem type
    if args.problem in ["poisson", "helmholtz", "exponential"]:
        domain = CartesianDomain({"x": interval, "y": interval})
        pts = domain.sample(n=args.n_pts, mode="random")
        mask_type = "wall"

    # For the wave problem, consider both spatial and temporal dimensions
    else:
        domain = CartesianDomain({"x": interval, "t": interval})
        init = CartesianDomain({"x": interval, "t": 0.0})
        pts = domain.sample(n=args.n_pts, mode="random")
        init_pts = init.sample(n=args.n_pts // 5, mode="random")
        mask_type = "temporal"

    # Build the model with the specified parameters
    model = SplineModel(
        order=args.order,
        n_knots=n_knots,
        min_=interval[0],
        max_=interval[1],
        mask_type=mask_type,
    )

    # Poisson problem
    if args.problem == "poisson":
        problem = SplinePoissonProblem(pts=pts, model=model)

    # Helmholtz problem
    elif args.problem == "helmholtz":
        problem = SplineHelmholtzProblem(pts=pts, model=model)

    # Exponential problem
    elif args.problem == "exponential":
        problem = SplineExponentialProblem(pts=pts, model=model)

    # Acoustic wave problem
    elif args.problem == "wave":
        problem = SplineAcousticWaveProblem(
            pts=pts, init_pts=init_pts, model=model
        )

    return problem, model, interval


def neural_setup(args):
    """
    Build the problem and model for neural architectures based on the provided
    arguments.
    """
    # Poisson problem
    if args.problem == "poisson":
        problem = PinnPoissonProblem()

    # Helmholtz problem
    elif args.problem == "helmholtz":
        problem = PinnHelmholtzProblem(k=10.0, alpha_x=1, alpha_y=2)

    # Exponential problem
    elif args.problem == "exponential":
        problem = PinnExponentialProblem()

    # Acoustic wave problem
    elif args.problem == "wave":
        problem = PinnAcousticWaveProblem()

    # Standard MLP
    if args.model == "pinn":
        model = FeedForward(2, 1, 128, 2)

    # Multi-scale MLP
    elif args.model == "fourier":
        sigmas = (
            [0.5, 1.0, 2.0, 4.0]
            if args.problem == "wave"
            else [0.25, 0.5, 1.0, 2.0]
        )
        model = MultiScaleMLP(2, 1, sigmas, [128, 128, 128])

    # Kolmogorov-Arnold Network
    elif args.model == "kan":
        n_knots = 40 if args.problem in ["exponential", "wave"] else 20
        model = KolmogorovArnoldNetwork(
            layers=[2, 32, 1],
            n_knots=n_knots,
            spline_order=6,
            grid_range=[-2, 2],
            init_scale_base=0.1,
            init_scale_spline=0.1,
        )

    # Discretize the domain based on the problem type
    n_bound = args.n_pts // 10
    problem.discretise_domain(n=args.n_pts, mode="random", domains="D")
    problem.discretise_domain(n=n_bound, mode="random", domains=["boundary"])

    # Add initial condition points for the wave problem
    if args.problem == "wave":
        n_init = args.n_pts // 5
        problem.discretise_domain(n=n_init, mode="random", domains=["t0"])

    # Sample points for evaluation
    interval = problem.domains["D"]._range["x"]

    return problem, model, interval


if __name__ == "__main__":
    main()
