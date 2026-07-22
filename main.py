import numpy as np

from cnn.model import SimpleCNN
from data.load_data import load_digit_data


images, labels = load_digit_data()

kernel = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
])

model = SimpleCNN(
    kernel=kernel,
    input_size=9,
    output_size=10
)

image = images[0]
label = labels[0]

output = model.forward(image)

print("Input image shape:")
print(image.shape)

print("\nActual label:")
print(label)

print("\nCNN output:")
print(output)

print("\nOutput shape:")
print(output.shape)