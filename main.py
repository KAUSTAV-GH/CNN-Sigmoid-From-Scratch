import random
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from cnn.advanced_model import AdvancedCNN
from cnn.loss import softmax
from data.load_data import load_digit_data


def banner():
    print("\n" + "=" * 65)
    print("          CNN FROM SCRATCH")
    print("      Handwritten Digit Recognition")
    print("=" * 65)
    print("Developer : Kaustav Ghosh Hazra")
    print("Model     : Advanced CNN (Sigmoid)")
    print("Dataset   : sklearn Digits (8x8)")
    print("=" * 65)

def load_project():
    images, labels = load_digit_data()

    _, test_images, _, test_labels = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    model = AdvancedCNN(num_filters=8, output_size=10)

    saved = np.load("trained_model.npz")
    model.conv.filters = saved["conv_filters"]
    model.dense.weights = saved["dense_weights"]
    model.dense.bias = saved["dense_bias"]

    return model, images, test_images, test_labels


def live_prediction(model, test_images, test_labels):
    while True:
        idx = random.randrange(len(test_images))
        image = test_images[idx]
        label = test_labels[idx]

        probs = softmax(model.forward(image))
        pred = int(np.argmax(probs))

        print("\nActual    :", label)
        print("Predicted :", pred)
        print(f"Confidence: {probs[pred]*100:.2f}%")

        top3 = np.argsort(probs)[-3:][::-1]
        print("\nTop 3:")
        for d in top3:
            print(f"Digit {d}: {probs[d]*100:.2f}%")


        plt.imshow(image, cmap="gray")
        plt.title(f"Actual: {label} | Predicted: {pred}")
        plt.axis("off")

        plt.show(block=False)
        plt.pause(3)
        plt.close()


        if input("\nENTER = Next | m = Menu : ").lower() == "m":
            break


def accuracy(model, test_images, test_labels):

    correct = 0

    for image, label in zip(test_images, test_labels):

        output = model.forward(image)

        probabilities = softmax(output)

        prediction = np.argmax(probabilities)

        if prediction == label:
            correct += 1

    total = len(test_images)
    acc = (correct / total) * 100

    print("\n" + "=" * 60)
    print("              MODEL ACCURACY")
    print("=" * 60)
    print(f"Correct Predictions : {correct}")
    print(f"Total Images        : {total}")
    print(f"Accuracy            : {acc:.2f}%")
    print("=" * 60)

    input("\nPress ENTER to return to menu...")


def benchmark(model, images):

    print("\nRunning Benchmark...\n")

    test_images = images[:1000]

    start = time.perf_counter()

    for image in test_images:
        model.forward(image)

    end = time.perf_counter()

    total_time = end - start
    latency = (total_time / len(test_images)) * 1000
    throughput = len(test_images) / total_time

    print("=" * 60)
    print("           PERFORMANCE BENCHMARK")
    print("=" * 60)

    print(f"Images Tested      : {len(test_images)}")
    print(f"Total Time         : {total_time:.4f} sec")
    print(f"Average Latency    : {latency:.4f} ms")
    print(f"Throughput         : {throughput:.2f} images/sec")

    print("=" * 60)

    input("\nPress ENTER to return to menu...")

def pipeline():

    print("\n" + "=" * 60)
    print("                 CNN PIPELINE")
    print("=" * 60)

    print("""
           Digits Imagess
                 │
                 ▼
        Image Normalization
                 │
                 ▼
          Convolution Layer
                 │
                 ▼
         Sigmoid Activation
                 │
                 ▼
           Max Pooling
                 │
                 ▼
             Flatten
                 │
                 ▼
            Dense Layer
                 │
                 ▼
              Softmax
                 │
                 ▼
          Predicted Digit
    """)

    input("\nPress ENTER to return to menu...")


def about():
    
    print("\n" + "=" * 60)
    print("               ABOUT PROJECT")
    print("=" * 60)

    print("""
Project Name
------------
CNN From Scratch

Developer
---------
Kaustav Ghosh Hazra

Language
--------
Python

Libraries
---------
NumPy
Matplotlib
Scikit-learn

Architecture
------------
Convolution
Sigmoid
Max Pooling
Flatten
Dense
Softmax

Dataset
-------
MNIST Handwritten Digits

Features
--------
✓ CNN implemented from scratch
✓ Trained model
✓ Live prediction
✓ Accuracy evaluation
✓ Performance benchmark
""")

    input("\nPress ENTER to return to menu...")

def main():

    print("\nLoading trained model... Please wait.\n")

    model, images, test_images, test_labels = load_project()

    print("Project loaded successfully!")
    time.sleep(1)


    while True:
        banner()
        print("""
1. Live Prediction
2. Model Accuracy
3. Performance Benchmark
4. CNN Pipeline
5. About Project
6. Exit
""")
        c = input("Choose: ")

        if c == "1":
            live_prediction(model, test_images, test_labels)
        elif c == "2":
            accuracy(model, test_images, test_labels)
        elif c == "3":
            benchmark(model, images)
        elif c == "4":
            pipeline()
        elif c == "5":
            about()
        elif c == "6":

            print("\n" + "=" * 60)
            print("Thank you for viewing the project.")
            print("CNN From Scratch")
            print("Developed by Kaustav Ghosh Hazra")
            print("=" * 60)

            break

if __name__ == "__main__":
    main()
