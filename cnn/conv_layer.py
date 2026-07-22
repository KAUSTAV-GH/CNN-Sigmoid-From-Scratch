import numpy as np


class Conv2D:
    def __init__(self, num_filters, kernel_size):
        self.num_filters = num_filters
        self.kernel_size = kernel_size

        scale = np.sqrt(1.0 / (kernel_size * kernel_size))

        self.filters = (
            np.random.randn(
                num_filters,
                kernel_size,
                kernel_size
            ) * scale
        )

        self.input = None

    def forward(self, image):
        self.input = image

        height, width = image.shape

        output_height = height - self.kernel_size + 1
        output_width = width - self.kernel_size + 1

        output = np.zeros(
            (
                self.num_filters,
                output_height,
                output_width
            )
        )

        for i in range(output_height):
            for j in range(output_width):
                region = image[
                    i:i + self.kernel_size,
                    j:j + self.kernel_size
                ]

                output[:, i, j] = np.sum(
                    self.filters * region,
                    axis=(1, 2)
                )

        return output

    def backward(self, output_gradient, learning_rate):
        input_gradient = np.zeros_like(self.input)
        filters_gradient = np.zeros_like(self.filters)

        output_height = output_gradient.shape[1]
        output_width = output_gradient.shape[2]

        for f in range(self.num_filters):
            for i in range(output_height):
                for j in range(output_width):
                    region = self.input[
                        i:i + self.kernel_size,
                        j:j + self.kernel_size
                    ]

                    filters_gradient[f] += (
                        output_gradient[f, i, j] * region
                    )

                    input_gradient[
                        i:i + self.kernel_size,
                        j:j + self.kernel_size
                    ] += (
                        output_gradient[f, i, j]
                        * self.filters[f]
                    )

        self.filters -= learning_rate * filters_gradient

        return input_gradient
    
    

    