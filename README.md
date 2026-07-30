# 🧠 CNN with Sigmoid from Scratch

A **Convolutional Neural Network (CNN)** implemented completely from scratch using **Python** and **NumPy**, without TensorFlow, PyTorch, or Keras.

This project demonstrates the complete CNN workflow for handwritten digit recognition, including convolution, sigmoid activation, max pooling, flattening, dense layers, softmax classification, training, evaluation, and inference benchmarking.

## 🚀 Highlights

- 🎯 Test Accuracy: **95.28%**
- ⚡ Throughput: **2304 images/sec**
- 🧠 Pure NumPy Implementation
- 📊 Dataset: **scikit-learn Digits (8×8)**
- 💾 Trained model included

## 📸 Application Preview

### 🏠 Main Menu

The interactive command-line interface provides access to live prediction, model evaluation, benchmarking, CNN pipeline visualization, and project information.

![Main Menu](screenshots/main-menu.png)

---

### 🎯 Live Prediction – Input Image

Displays a handwritten digit selected from the dataset for inference.

![Prediction Image](screenshots/prediction-image.png)

---

### 🤖 Live Prediction – Prediction Output

Shows the predicted digit, confidence score, and the Top-3 predicted classes.

![Prediction Output](screenshots/prediction-output.png)

---

### 📊 Model Accuracy

Displays the final evaluation accuracy achieved by the trained CNN model.

![Model Accuracy](screenshots/accuracy.png)

---

### ⚡ Performance Benchmark

Measures inference speed, latency, and throughput of the trained model.

![Benchmark](screenshots/benchmark.png)

## Features

- 🧠 CNN implemented completely from scratch using NumPy
- 🔍 Learnable convolution filters
- 📈 Sigmoid activation function
- 📦 Max pooling layer
- 🔄 Flatten layer
- 🔗 Fully connected dense layer
- 🎯 Softmax classifier
- 📉 Cross-entropy loss
- 🔄 Backpropagation
- 🎓 Model training and evaluation
- 💾 Trained model save & load
- ⚡ Inference performance benchmarking
- 🚀 Optimized forward-pass implementation


## Model Architecture

Input Image (8 x 8)

→ Convolution Layer with 8 learnable 3 x 3 filters

→ Sigmoid Activation

→ Max Pooling

→ Flatten Layer

→ Dense Layer

→ 10 Output Classes

## Dataset

The project uses the handwritten digits dataset available through scikit-learn.

The dataset contains 1,797 grayscale images of handwritten digits from 0 to 9. Each image has a resolution of 8 x 8 pixels.

The dataset is split into:

- 80% training data
- 20% testing data

A stratified split with a fixed random state is used for reproducibility.

## Results
The advanced CNN model was trained for **20 epochs** and achieved the following performance:

| Metric | Value |
|--------|-------:|
| Training Accuracy | **95.69%** |
| Test Accuracy | **95.28%** |
| Test Images | **360** |

The trained model was saved and later loaded successfully, reproducing the same **95.28%** test accuracy.

## Performance Benchmark

The trained model was benchmarked using **1,000 handwritten digit images**.

| Metric | Value |
|--------|-------:|
| Images Tested | **1000** |
| Total Processing Time | **0.4340 sec** |
| Average Latency | **0.4340 ms/image** |
| Throughput | **2304.20 images/sec** |

### Before Forward-Pass Optimization

- Average Latency: 1.3233 ms per image
- Throughput: 755.69 images per second

### After Forward-Pass Optimization

- Images Processed: 1,000
- Total Processing Time: 0.4180 seconds
- Average Latency: 0.4180 ms per image
- Throughput: 2392.37 images per second

Benchmark results may vary depending on hardware and runtime environment.

## Project Structure

CNN-Sigmoid-From-Scratch/
- cnn/
  - activation.py
  - advanced_model.py
  - conv_layer.py
  - convolution.py
  - dense.py
  - flatten.py
  - loss.py
  - model.py
  - pooling.py
- data/
  - load_data.py
- benchmark.py
- load_model.py
- main.py
- test_advanced.py
- train.py
- train_advanced.py
- trained_model.npz
- requirements.txt
- README.md

## Installation

## 🛠️ Installation

Clone the repository:

```bash
git clone https://github.com/KAUSTAV-GH/CNN-Sigmoid-From-Scratch.git
```

Move into the project directory:

```bash
cd CNN-Sigmoid-From-Scratch
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the interactive application:

```bash
python main.py
```

## Training

To train the advanced CNN:

python train_advanced.py

After training, the learned model parameters are saved in:

trained_model.npz

## Verify the Saved Model

Run:

python load_model.py

The saved model should reproduce the trained model's test accuracy.

## Performance Benchmark

Run:

python benchmark.py

This processes 1,000 images and reports total processing time, average inference latency, and throughput.

## Technologies Used

- Python
- NumPy
- scikit-learn

## Key Learning Outcomes

This project demonstrates how the main components of a Convolutional Neural Network work internally, including forward propagation, convolution, nonlinear activation, pooling, classification, loss calculation, and gradient-based learning.

It also demonstrates how NumPy vectorization can improve inference performance while preserving model accuracy.

## 📄 License

This project is licensed under the **MIT License**.

## Author

Kaustav Ghosh Hazra