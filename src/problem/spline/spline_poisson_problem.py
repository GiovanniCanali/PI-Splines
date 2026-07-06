from pina.problem import BaseProblem
from pina.equation import Equation
from pina import Condition
import torch


class SplinePoissonProblem(BaseProblem):
    """
    Poisson problem.
    """

    input_variables = ["x", "y"]
    output_variables = ["u"]
    conditions = dict()

    def equation(self, input_, output_):
        """
        Poisson equation.
        """
        # Extract variables for readability
        x, y, pi = input_["x"], input_["y"], torch.pi

        # Construct the force term
        forcing = torch.sin(x * pi) * torch.sin(y * pi) * (2 * pi**2)

        # Compute the differential operators
        delta_u = self.model.spline.laplacian(input_)

        return delta_u - forcing

    def solution(self, pts):
        """
        Solution of the equation.
        """
        # Extract variables for readability
        x, y, pi = pts["x"], pts["y"], torch.pi

        return -(torch.sin(x * pi) * torch.sin(y * pi))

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
