# CNN with Sigmoid from Scratch

A Convolutional Neural Network (CNN) implemented from scratch using Python and NumPy for handwritten digit classification.

The project demonstrates the core internal operations of a CNN without using deep-learning frameworks such as TensorFlow or PyTorch. It includes convolution, Sigmoid activation, max pooling, flattening, a dense layer, loss calculation, and backpropagation.

## Features

- CNN implemented from scratch using NumPy
- Learnable convolution filters
- Sigmoid activation function
- Max pooling
- Flattening
- Fully connected dense layer
- Softmax classification
- Cross-entropy loss
- Backpropagation
- Model training and evaluation
- Trained model save and load
- Inference performance benchmarking
- NumPy-based forward-pass optimization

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

The advanced CNN was trained for 20 epochs.

- Training Accuracy: 95.69%
- Test Accuracy: 95.28%
- Test Images: 360

The saved model was loaded separately and reproduced the same 95.28% test accuracy.

## Performance Benchmark

The trained CNN was benchmarked on 1,000 input images.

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

Clone the repository and enter the project directory.

Create and activate a Python virtual environment.

Install the required dependencies:

pip install -r requirements.txt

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

## Author

Kaustav Ghosh Hazra