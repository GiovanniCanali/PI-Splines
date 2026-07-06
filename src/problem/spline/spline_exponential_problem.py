from pina.problem import BaseProblem
from pina.equation import Equation
from pina import Condition
import torch


class SplineExponentialProblem(BaseProblem):
    """
    Exponential problem.
    """

    input_variables = ["x", "y"]
    output_variables = ["u"]
    conditions = dict()

    def equation(self, input_, output_):
        """
        Exponential equation.
        """
        # Extract variables for readability
        x, y = input_["x"], input_["y"]
        exp_x, exp_y = torch.exp(2 * x), torch.exp(5 * y)

        # Construct the force term
        term1 = (exp_y - 1) * (y - 1) * (2 * x * exp_x - 1 - exp_x)
        term2 = (y - 1) * (exp_y - 1) * (4 * x * exp_x)
        term3 = (x - 1) * (exp_x - 1) * (25 * y * exp_y - 15 * exp_y)
        forcing = term1 + term2 + term3

        # Compute the differential operators
        lap = self.model.spline.laplacian(input_)
        dx = (self.model.spline.gradient(input_)[..., 0]).reshape(-1, 1)

        return lap + dx - forcing

    def solution(self, pts):
        """
        Solution of the equation.
        """
        # Extract variables for readability
        x, y = pts["x"], pts["y"]
        exp_x, exp_y = torch.exp(2 * x), torch.exp(5 * y)

        return (x - 1) * (y - 1) * (exp_x - 1) * (exp_y - 1)

    def __init__(self, pts, model):
        """
        Initialization of the problem.
        """
        super().__init__()
        self.model = model

        # Conditions
        self.conditions = {
            "D": Condition(input=pts, equation=Equation(self.equation)),
        }
