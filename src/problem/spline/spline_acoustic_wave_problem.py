from pina.problem import BaseProblem
from pina.equation import Equation
from pina import Condition
import torch


class SplineAcousticWaveProblem(BaseProblem):
    """
    Acoustic wave problem.
    """

    input_variables = ["x", "t"]
    output_variables = ["u"]
    conditions = dict()

    def equation(self, input_, output_):
        """
        Acoustic wave equation.
        """
        # Compute second order derivatives
        u_tt = self.model.spline.derivative(input_, degree_u=0, degree_v=2)
        u_xx = self.model.spline.derivative(input_, degree_u=2, degree_v=0)

        return u_tt - 4 * u_xx

    def initial_condition(self, input_, output_):
        """
        Initial condition.
        """
        # Compute the argument for the sine functions
        arg = torch.pi * input_["x"]

        return output_ - torch.sin(arg) - 0.5 * torch.sin(4 * arg)

    def initial_derivative(self, input_, output_):
        """
        Initial time derivative condition.
        """
        return self.model.spline.derivative(input_, degree_u=0, degree_v=1)

    def solution(self, pts):
        """
        Solution of the acoustic wave equation.
        """
        # Compute the two terms of the solution
        x, t = pts["x"], pts["t"]
        term1 = torch.sin(torch.pi * x) * torch.cos(2 * torch.pi * t)
        term2 = 0.5 * torch.sin(4 * torch.pi * x) * torch.cos(8 * torch.pi * t)

        return term1 + term2

    def __init__(self, pts, init_pts, model):
        """
        Initialization of the problem.
        """
        super().__init__()
        self.model = model
        init_equation = Equation(self.initial_condition)
        der_equation = Equation(self.initial_derivative)

        # Conditions
        self.conditions = {
            "D": Condition(input=pts, equation=Equation(self.equation)),
            "t0": Condition(input=init_pts, equation=init_equation),
            "d0": Condition(input=init_pts, equation=der_equation),
        }
