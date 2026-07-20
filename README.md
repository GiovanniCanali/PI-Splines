# PI-Splines

Official repository of the paper *Trainable Spline Representations for Physics-Informed Learning* [[paper](https://arxiv.org/abs/2607.15751)].

<figure>
  <img src="img/exponential_results.png" width="800">
<figcaption>
Exponential problem solved with PI-Splines. From left to right: PI-Spline prediction, reference solution, and pointwise absolute error.
</figcaption>
</figure>

## Description

PI-Splines approximate the solution of a differential equation through a trainable tensor-product B-spline expansion. Instead of optimizing neural-network weights, the method learns spline control coefficients, yielding a compact, local, and interpretable physics-informed representation.
The approach keeps the residual-based training paradigm of PINNs while providing:

- compactly supported basis functions;
- analytical derivatives of the trial solution;
- explicit control over smoothness through spline order and knot multiplicity;
- strong imposition of compatible boundary conditions by fixing boundary control coefficients;
- substantially fewer trainable parameters than neural physics-informed baselines.

Experiments compare PI-Splines with standard PINNs, Fourier-feature PINNs, and physics-informed KANs on Poisson, Helmholtz, exponential, and acoustic wave problems.

## Installation and Setup

Clone the repository, create a Conda environment, and install the required dependencies.

```bash
# Clone the repository
git clone https://github.com/GiovanniCanali/PI-Splines.git
cd PI-Splines

# Create and activate the conda environment
conda create --name pi_splines python=3.13 -y
conda activate pi_splines

# Install the requirements
python -m pip install -r requirements.txt
```

## Running Experiments

All experiments are implemented and run using [PINA](https://github.com/mathLab/PINA), an open-source Python library designed to make scientific machine learning development fast, intuitive, and scalable.

The script runs in two modes: if a checkpoint is not provided, the model is trained; otherwise, the checkpoint is loaded and evaluated.

### Training

To train a model, run the following command:

```bash
python main.py --model <model> --problem <problem> --epochs <epochs> --lbfgs <lbfgs> --lr <lr> --order <order> --ctrl <ctrl> --n_pts <n_pts> --seed <seed>
```

The available models are:

```text
spline, pinn, fourier, kan
```

The available benchmark problems are:

```text
poisson, helmholtz, exponential, wave
```

The model is trained with Adam for `epochs - lbfgs` epochs, then switched to L-BFGS for the final lbfgs epochs. For PI-Splines, `--order` sets the spline order and `--ctrl` sets the number of control points. These arguments are ignored by neural baselines.

Training logs and checkpoints are saved in:

```text
logs/<model>/<problem_details>/
```

Text results are appended to:
```text
results/<model>_results.txt
````

Generated images are saved to:
```text
results/img/<model>/<problem_details>/comparison.png
```

### Evaluation

To evaluate a trained model, pass the checkpoint path explicitly:

```bash
python main.py --model <model> --problem <problem> --order <order> --ctrl <ctrl> --n_pts <n_pts> --seed <seed> --ckpt <path_to_checkpoint.ckpt>
```

## Citation

If you find this work useful, please cite:
```
@misc{canali2026trainablesplinerepresentationsphysicsinformed,
      title={Trainable Spline Representations for Physics-Informed Learning}, 
      author={Giovanni Canali and Nicola Demo and Gianluigi Rozza},
      year={2026},
      eprint={2607.15751},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2607.15751}, 
}
```
