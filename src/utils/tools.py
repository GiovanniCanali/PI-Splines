import argparse
import torch
import os


def parse_args():
    """
    Parse command line arguments for the script.
    """
    # Available models and problems
    __AVAIL_MODELS__ = ["spline", "pinn", "fourier", "kan"]
    __AVAIL_PROBLEMS__ = ["poisson", "helmholtz", "exponential", "wave"]

    # Parser
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=__AVAIL_MODELS__)
    parser.add_argument("--problem", type=str, choices=__AVAIL_PROBLEMS__)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--lbfgs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--ctrl", type=int, default=10)
    parser.add_argument("--n_pts", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ckpt", type=str, default=None)

    return parser.parse_args()


def write_results(args, problem, solver):
    """
    Write the results of the evaluation to a text file in the results directory.
    """
    # Extract grid points for evaluation
    if args.model != "spline":
        pts = problem.domains["D"].sample(30, mode="grid")
    else:
        pts = problem.conditions["D"].data.data["input"]

    # Compute mean absolute error
    err = torch.abs(problem.solution(pts) - solver(pts)).mean()

    # Prepare result text
    result_text = (
        f"\n\nModel: {args.model}"
        f"\nProblem: {args.problem}"
        f"\nSeed: {args.seed}"
    )

    # Add model-specific details
    if args.model == "spline":
        result_text += (
            f"\nSpline order: {args.order}" f"\nControl points: {args.ctrl}"
        )

    # Add problem-specific details
    result_text += f"\nMean absolute error: {err.item()}"

    # Write results to a text file
    result_path = f"results/{args.model}_results.txt"
    with open(result_path, "a") as f:
        f.write(result_text)


def get_run_name(args):
    """
    Get a unique name for the run based on the model, problem, and seed.
    """
    # Extract args parameters
    model, problem, seed = args.model, args.problem, args.seed

    if model == "spline":
        return f"{problem}_order_{args.order}_ctrl_{args.ctrl}_seed_{seed}"

    return f"{problem}_seed_{seed}"


def get_log_dir(args):
    """
    Get the directory path for logging based on the model and run name.
    """
    return os.path.join("logs", args.model, get_run_name(args))


def get_img_dir(args):
    """
    Get the directory path for saving images based on the model and run name.
    """
    return os.path.join("results", "img", args.model, get_run_name(args))
