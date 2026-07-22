import time
import numpy as np

from cnn.advanced_model import AdvancedCNN
from data.load_data import load_digit_data


images, labels = load_digit_data()

benchmark_images = images[:1000]

model = AdvancedCNN(
    num_filters=8,
    output_size=10
)

saved_data = np.load("trained_model.npz")

model.conv.filters = saved_data["conv_filters"]
model.dense.weights = saved_data["dense_weights"]
model.dense.bias = saved_data["dense_bias"]

for image in benchmark_images[:10]:
    model.forward(image)

start_time = time.perf_counter()

for image in benchmark_images:
    model.forward(image)

end_time = time.perf_counter()

total_time = end_time - start_time
average_latency = total_time / len(benchmark_images)
throughput = len(benchmark_images) / total_time

print("Trained CNN Performance Benchmark")
print(f"Images processed: {len(benchmark_images)}")
print(f"Total processing time: {total_time:.4f} seconds")
print(f"Average latency per image: {average_latency * 1000:.4f} ms")
print(f"Throughput: {throughput:.2f} images/second")