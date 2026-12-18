
import numpy as np
import matplotlib.pyplot as plt
from .load_data import load_mnist

def inspect_dataset(x_train, y_train, x_test, y_test):


    print("Dataset shapes:")
    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)

    print(" Data types:")
    print("Images:", x_train.dtype)
    print("Labels:", y_train.dtype)

    print("Pixel values:")
    print("Minimum:", x_train.min())
    print("Maximum:", x_train.max())

    print("Classes:")
    print(np.unique(y_train))

    print("Missing values:")
    print("Training images:", np.isnan(x_train).sum())
    print("Testing images:", np.isnan(x_test).sum())

    print("Image-label counts:")
    print("Training counts match:", len(x_train) == len(y_train))
    print("Testing counts match:", len(x_test) == len(y_test))

    print("Displaying sample images")

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for i, ax in enumerate(axes.flat):
        ax.imshow(x_train[i], cmap="gray")
        ax.set_title(f"Label: {y_train[i]}")
        ax.axis("off")

    plt.suptitle("Sample MNIST Training Images")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    x_train, y_train, x_test, y_test = load_mnist()
    inspect_dataset(x_train, y_train, x_test, y_test)
