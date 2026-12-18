
import numpy as np
from .load_data import load_mnist

def preprocess_images(images):

    images = images.astype(np.float32)
    images = images / 255.0 #normalization of pixels 0-1
    images = images.reshape(images.shape[0], 784)
    return images

def preprocess_dataset(x_train, y_train, x_test, y_test):

    X_train = preprocess_images(x_train)
    X_test = preprocess_images(x_test)

    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":

    x_train, y_train, x_test, y_test = load_mnist()
    X_train, y_train, X_test, y_test = preprocess_dataset(
        x_train, y_train, x_test, y_test
    )


    print("Training data:")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("Testing data:")
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    print("Normalized pixel values:")
    print("Minimum:", X_train.min())
    print("Maximum:", X_train.max())

    print("Data types:")
    print("X_train:", X_train.dtype)
    print("y_train:", y_train.dtype)
