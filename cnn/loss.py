import numpy as np


def softmax(x):
    shifted_x = x - np.max(x)
    exp_values = np.exp(shifted_x)
    return exp_values / np.sum(exp_values)


def cross_entropy_loss(probabilities, label):
    return -np.log(probabilities[label] + 1e-12)


def loss_gradient(probabilities, label):
    gradient = probabilities.copy()
    gradient[label] -= 1
    return gradient