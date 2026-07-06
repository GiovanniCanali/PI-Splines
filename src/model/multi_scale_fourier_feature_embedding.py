import torch
from pina.utils import check_consistency
from pina.model.block import FourierFeatureEmbedding


class MultiScaleFourierFeatureEmbedding(torch.nn.Module):
    """
    Multi-scale Fourier feature embedding. It takes an input and applies
    multiple Fourier feature embeddings with different sigmas, concatenating the
    results to produce a multi-scale representation.
    """

    def __init__(self, input_dimension, output_dimension, sigmas):
        """
        Initialization of the :class:`MultiScaleFourierFeatureEmbedding` class.

        :param int input_dimension: The input dimension.
        :param int output_dimension: The output dimension of the concatenated
            embeddings. Must be divisible by ``2 * len(sigmas)``.
        :param list[float] sigmas: The list of sigmas for the Fourier feature
            embeddings.
        :raises RuntimeError: If the output dimension is not divisible by
            ``2 * len(sigmas)``.
        """
        super().__init__()

        # Check input types
        check_consistency(input_dimension, int)
        check_consistency(output_dimension, int)

        # Raise error if output_dimension is not divisible by 2 * len(sigmas)
        if output_dimension % (2 * len(sigmas)) != 0:
            raise RuntimeError(
                "Expected output_dimension to be divisible by "
                f"2 * len(sigmas), got output_dimension={output_dimension}, "
                f"len(sigmas)={len(sigmas)}."
            )

        # Create a list of Fourier feature embeddings for each sigma
        self.embeddings = torch.nn.ModuleList(
            [
                FourierFeatureEmbedding(
                    input_dimension=input_dimension,
                    output_dimension=output_dimension // len(sigmas),
                    sigma=sigma,
                )
                for sigma in sigmas
            ]
        )

    def forward(self, x):
        """
        Forward pass of the multi-scale Fourier embedding. It applies each
        Fourier feature embedding to the input and concatenates the results.

        :param torch.Tensor x: The input tensor.
        :return: The concatenated multi-scale Fourier feature
            embedding.
        :rtype: torch.Tensor
        """
        return torch.cat(
            [embedding(x) for embedding in self.embeddings], dim=-1
        )
