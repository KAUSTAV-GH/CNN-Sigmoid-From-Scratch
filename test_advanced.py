from cnn.advanced_model import AdvancedCNN
from cnn.loss import softmax, loss_gradient
from data.load_data import load_digit_data


images, labels = load_digit_data()

model = AdvancedCNN(
    num_filters=8,
    output_size=10
)

image = images[0]
label = labels[0]

output = model.forward(image)
probabilities = softmax(output)
gradient = loss_gradient(probabilities, label)

model.backward(
    gradient,
    learning_rate=0.01
)

print("Input shape:", image.shape)
print("Output shape:", output.shape)
print("Forward pass: Successful")
print("Backward pass: Successful")
