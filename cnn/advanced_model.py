import numpy as np

from cnn.conv_layer import Conv2D
from cnn.activation import sigmoid, sigmoid_backward
from cnn.pooling import max_pool2d_multi, max_pool2d_backward
from cnn.flatten import flatten
from cnn.dense import Dense


class AdvancedCNN:
    def __init__(self, num_filters=8, output_size=10):
        self.conv = Conv2D(
            num_filters=num_filters,
            kernel_size=3
        )

        self.dense = Dense(
            input_size=num_filters * 3 * 3,
            output_size=output_size
        )

        self.activated_output = None
        self.pooled_output = None

    def forward(self, image):
        conv_output = self.conv.forward(image)

        self.activated_output = sigmoid(conv_output)

        self.pooled_output = max_pool2d_multi(
            self.activated_output
        )

        flattened_output = flatten(
            self.pooled_output
        )

        output = self.dense.forward(
            flattened_output
        )

        return output

    def backward(self, output_gradient, learning_rate):
        dense_gradient = self.dense.backward(
            output_gradient,
            learning_rate
        )

        pooled_gradient = dense_gradient.reshape(
            self.pooled_output.shape
        )

        activation_gradient = max_pool2d_backward(
            pooled_gradient,
            self.activated_output
        )

        conv_gradient = sigmoid_backward(
            activation_gradient,
            self.activated_output
        )

        self.conv.backward(
            conv_gradient,
            learning_rate
        )