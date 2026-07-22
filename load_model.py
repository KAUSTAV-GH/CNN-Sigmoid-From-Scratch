import numpy as np

from sklearn.model_selection import train_test_split

from cnn.advanced_model import AdvancedCNN
from cnn.loss import softmax
from data.load_data import load_digit_data


images, labels = load_digit_data()

_, test_images, _, test_labels = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

model = AdvancedCNN(
    num_filters=8,
    output_size=10
)

saved_data = np.load("trained_model.npz")

model.conv.filters = saved_data["conv_filters"]
model.dense.weights = saved_data["dense_weights"]
model.dense.bias = saved_data["dense_bias"]

correct = 0

for image, label in zip(test_images, test_labels):
    output = model.forward(image)
    probabilities = softmax(output)
    prediction = np.argmax(probabilities)

    if prediction == label:
        correct += 1

accuracy = correct / len(test_images) * 100

print("Saved Model Verification")
print(f"Test Images: {len(test_images)}")
print(f"Loaded Model Accuracy: {accuracy:.2f}%")
