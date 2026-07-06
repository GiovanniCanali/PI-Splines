from .spline.spline_acoustic_wave_problem import SplineAcousticWaveProblem
from .spline.spline_exponential_problem import SplineExponentialProblem
from .spline.spline_helmholtz_problem import SplineHelmholtzProblem
from .spline.spline_poisson_problem import SplinePoissonProblem
from .pinn.exponential_problem import PinnExponentialProblem
from .pinn.helmholtz_problem import PinnHelmholtzProblem

all = [
    "SplinePoissonProblem",
    "SplineHelmholtzProblem",
    "SplineExponentialProblem",
    "SplineAcousticWaveProblem",
    "PinnExponentialProblem",
    "PinnHelmholtzProblem",
]
