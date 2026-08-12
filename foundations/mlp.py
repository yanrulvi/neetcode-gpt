import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        layers = len(weights)
        for W, b in zip(weights, biases):
            print(x)
            print(x.shape)
            print(W)
            print(W.shape)
            x = x @ W + b
            x = x * (x > 0).astype(float) if layers != 1 else x
            layers -= 1

        return np.round(x, 5)
