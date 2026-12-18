import numpy as np
from sklearn.datasets import load_digits
from visualize import save_each_image

def load_data():
    X, y = load_digits(return_X_y=True)
    # print("Loaded:", X.shape, "| classes:", np.bincount(y))      

    ok = ~np.isnan(X).any(1)
    X, y = X[ok], y[ok]
    _, keep = np.unique(X, axis=0, return_index=True)
    X, y = X[np.sort(keep)], y[np.sort(keep)]
    # print("After cleaning:", X.shape)
    
    X = X / 16.0

    Y = np.eye(10)[y]
    return X, y, Y

if __name__ == "__main__":
    X, y, Y = load_data()
    print("X:", X.shape, X.min(), X.max(), "| y:", y.shape, "| Y:", Y.shape)
    save_each_image(X, y)