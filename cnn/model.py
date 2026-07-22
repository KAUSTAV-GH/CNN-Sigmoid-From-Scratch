import numpy as np

from cnn.activation import sigmoid
from cnn.convolution import convolve2d
from cnn.pooling import max_pool2d
from cnn.flatten import flatten
from cnn.dense import Dense


class SimpleCNN:
    def __init__(self, kernel, input_size, output_size=10):
        self.kernel = kernel
        self.dense = Dense(input_size, output_size)

    def forward(self, image):
        feature_map = convolve2d(image, self.kernel)
        activated_map = sigmoid(feature_map)
        pooled_map = max_pool2d(activated_map)
        flattened_output = flatten(pooled_map)
        output = self.dense.forward(flattened_output)

        return output