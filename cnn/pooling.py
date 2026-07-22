import numpy as np


def max_pool2d(feature_map, pool_size=2, stride=2):
    height, width = feature_map.shape

    output_height = (height - pool_size) // stride + 1
    output_width = (width - pool_size) // stride + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            start_row = i * stride
            start_col = j * stride

            region = feature_map[
                start_row:start_row + pool_size,
                start_col:start_col + pool_size
            ]

            output[i, j] = np.max(region)

    return output

def max_pool2d_backward(output_gradient, input_data, pool_size=2):
    channels, height, width = input_data.shape

    output_height = height // pool_size
    output_width = width // pool_size

    input_gradient = np.zeros_like(input_data)

    for c in range(channels):
        for i in range(output_height):
            for j in range(output_width):
                region = input_data[
                    c,
                    i * pool_size:(i + 1) * pool_size,
                    j * pool_size:(j + 1) * pool_size
                ]

                max_position = np.unravel_index(
                    np.argmax(region),
                    region.shape
                )

                row = i * pool_size + max_position[0]
                col = j * pool_size + max_position[1]

                input_gradient[c, row, col] = output_gradient[c, i, j]

    return input_gradient

def max_pool2d_multi(input_data, pool_size=2):
    channels, height, width = input_data.shape

    output_height = height // pool_size
    output_width = width // pool_size

    output = np.zeros(
        (channels, output_height, output_width)
    )

    for c in range(channels):
        for i in range(output_height):
            for j in range(output_width):
                region = input_data[
                    c,
                    i * pool_size:(i + 1) * pool_size,
                    j * pool_size:(j + 1) * pool_size
                ]

                output[c, i, j] = np.max(region)

    return output
