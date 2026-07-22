import numpy as np

from cnn.model import SimpleCNN
from cnn.loss import softmax, cross_entropy_loss, loss_gradient
from data.load_data import load_digit_data
from sklearn.model_selection import train_test_split

images, labels = load_digit_data()
train_images, test_images, train_labels, test_labels = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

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

learning_rate = 0.01
epochs = 10

for epoch in range(epochs):
    total_loss = 0
    correct = 0

    for image, label in zip(train_images, train_labels):
        output = model.forward(image)
        probabilities = softmax(output)

        loss = cross_entropy_loss(probabilities, label)
        total_loss += loss

        prediction = np.argmax(probabilities)

        if prediction == label:
            correct += 1

        gradient = loss_gradient(probabilities, label)

        model.dense.backward(
            gradient,
            learning_rate
        )

        average_loss = total_loss / len(train_images)
    accuracy = correct / len(train_images) * 100

    print(
        f"Epoch {epoch + 1}/{epochs} - "
        f"Loss: {average_loss:.4f} - "
        f"Accuracy: {accuracy:.2f}%"
    )

test_correct = 0

for image, label in zip(test_images, test_labels):
    output = model.forward(image)
    probabilities = softmax(output)
    prediction = np.argmax(probabilities)

    if prediction == label:
        test_correct += 1

test_accuracy = test_correct / len(test_images) * 100

print("\nFinal Test Results")
print(f"Test Images: {len(test_images)}")
print(f"Test Accuracy: {test_accuracy:.2f}%")