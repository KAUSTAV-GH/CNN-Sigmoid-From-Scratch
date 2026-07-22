import numpy as np


def sigmoid(x):
    """
    Apply the Sigmoid activation function.
    Converts input values into the range 0 to 1.
    """
    return 1 / (1 + np.exp(-x))

def sigmoid_backward(output_gradient, sigmoid_output):
    return output_gradient * sigmoid_output * (1 - sigmoid_output)