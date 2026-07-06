import torch
from .multi_scale_fourier_feature_embedding import (
    MultiScaleFourierFeatureEmbedding,
)


class MultiScaleMLP(torch.nn.Module):
    """
    Multi-scale MLP model. It consists of a multi-scale Fourier feature
    embedding followed by a series of fully connected layers with Tanh
    activations, and a final linear layer to produce the output.
    """

    def __init__(
        self, input_dimension, output_dimension, sigmas, hidden_layers
    ):
        """
        Initialization of the :class:`MultiScaleMLP` class.

        :param int input_dimension: The input dimension.
        :param int output_dimension: The output dimension.
        :param list[float] sigmas: The list of sigmas for the Fourier feature
            embeddings.
        :param list[int] hidden_layers: List of hidden layer sizes.
        """
        super().__init__()

        # Fourier embedding layer
        self.embedding = MultiScaleFourierFeatureEmbedding(
            input_dimension=input_dimension,
            output_dimension=hidden_layers[0],
            sigmas=sigmas,
        )

        # Fully connected layers
        layers = []
        for i in range(1, len(hidden_layers) - 1):
            layers.append(
                torch.nn.Linear(hidden_layers[i], hidden_layers[i + 1])
            )
            layers.append(torch.nn.Tanh())

        layers.append(torch.nn.Linear(hidden_layers[-1], output_dimension))
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass of the multi-scale MLP. It first applies the multi-scale
        Fourier feature embedding to the input, then passes the result through
        the fully connected layers.

        :param torch.Tensor x: The input tensor.
        :return: The output of the MLP.
        :rtype: torch.Tensor
        """
        x = self.embedding(x)
        return self.layers(x)
