from sklearn.datasets import load_digits


def load_digit_data():
    digits = load_digits()

    images = digits.images / 16.0
    labels = digits.target

    return images, labels