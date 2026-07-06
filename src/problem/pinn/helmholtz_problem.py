from pina.equation.zoo import FixedValue
from pina.domain import CartesianDomain
from pina.problem import SpatialProblem
from pina.operator import laplacian
from pina.equation import Equation
from pina import Condition
import torch


class PinnHelmholtzProblem(SpatialProblem):
    """
    Helmholtz problem for PINNs.
    """

    input_variables = ["x", "y"]
    output_variables = ["u"]
    spatial_domain = CartesianDomain({"x": [-1, 1], "y": [-1, 1]})

    domains = {
        "D": spatial_domain,
        "boundary": spatial_domain.partial(),
    }

    conditions = {
        "boundary": Condition(domain="boundary", equation=FixedValue(0.0)),
    }

    def __init__(self, k=1.0, alpha_x=1, alpha_y=4):
        """
        Initialization of the problem.
        """

        super().__init__()
        self.k = k
        self.alpha_x = alpha_x
        self.alpha_y = alpha_y

        def forcing_term(input_):
            """
            Implementation of the forcing term.
            """
            x, y, pi = input_["x"], input_["y"], torch.pi
            factor = (self.alpha_x**2 + self.alpha_y**2) * pi**2
            return (
                (self.k + factor)
                * torch.sin(self.alpha_x * pi * x)
                * torch.sin(self.alpha_y * pi * y)
            )

        self.conditions["D"] = Condition(
            domain="D",
            equation=Helmholtz(self.k, forcing_term),
        )

    def solution(self, pts):
        """
        Solution of the equation.
        """
        x, y, pi = pts["x"], pts["y"], torch.pi
        sol = torch.sin(self.alpha_x * pi * x) * torch.sin(
            self.alpha_y * pi * y
        )
        sol.labels = self.output_variables
        return sol


class Helmholtz(Equation):
    """
    Helmholtz equation for PINNs.
    """

    def __init__(self, k, forcing_term):
        """
        Initialization of the equation.
        """
        self.k = k
        self.forcing_term = forcing_term

        def equation(input_, output_):
            """
            Implementation of the Helmholtz equation.
            """
            lap = laplacian(output_, input_)
            return -lap + self.k * output_ - self.forcing_term(input_)

        super().__init__(equation)
