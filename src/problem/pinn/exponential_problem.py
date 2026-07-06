from pina.operator import laplacian, grad
from pina.equation.zoo import FixedValue
from pina.domain import CartesianDomain
from pina.problem import BaseProblem
from pina.equation import Equation
from pina import Condition
import torch


class PinnExponentialProblem(BaseProblem):
    """
    Exponential problem for PINNs.
    """

    input_variables = ["x", "y"]
    output_variables = ["u"]

    def equation(input_, output_):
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
        lap = laplacian(output_, input_)
        dx = grad(output_, input_, "u", "x")

        return lap + dx - forcing

    def solution(self, pts):
        """
        Solution of the equation.
        """
        # Extract variables for readability
        x, y = pts["x"], pts["y"]
        exp_x, exp_y = torch.exp(2 * x), torch.exp(5 * y)

        return (x - 1) * (y - 1) * (exp_x - 1) * (exp_y - 1)

    spatial_domain = CartesianDomain({"x": [0, 1], "y": [0, 1]})

    domains = {
        "D": spatial_domain,
        "boundary": spatial_domain.partial(),
    }

    conditions = {
        "boundary": Condition(domain="boundary", equation=FixedValue(0.0)),
        "D": Condition(domain="D", equation=Equation(equation)),
    }
