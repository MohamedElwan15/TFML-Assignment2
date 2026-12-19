import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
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

class NeuralNetwork:
    def __init__(self, hidden_layers, activation = 'relu', input_size = 64,output_size = 10, random_state = None):
        self.hidden_layers = hidden_layers
        self.activation = activation.lower()
        self.input_size = input_size
        self.output_size = output_size

        self.layer_sizes = [self.input_size] + hidden_layers + [self.output_size]

        self.weights = []
        self.biases = []

        rng = np.random.default_rng(random_state)
        for i in range(len(self.layer_sizes) - 1):
            layer_in = self.layer_sizes[i]
            layer_out = self.layer_sizes[i + 1]

            # A suitable intialization for each activation: relu - Kaiming, sigmoid - Xavier
            if i < len(hidden_layers) and self.activation == "relu":
                std = np.sqrt(2.0 / layer_in)
            else:
                std = np.sqrt(2.0 / (layer_in + layer_out))

            self.weights.append(rng.standard_normal((layer_in, layer_out)) * std)
            self.biases.append(np.zeros((1, layer_out)))

    def relu(self, Z):
        return np.maximum(0, Z)

    def sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))

    def softmax(self, Z):
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        # Store activations and weighted sums for backpropagation
        activations = [X] 
        Z_values = []
        A = X
        for i in range(len(self.weights)):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            Z_values.append(Z)
            if i == len(self.weights) - 1:
                A = self.softmax(Z)
            elif self.activation == "relu":
                A = self.relu(Z)
            else:
                A = self.sigmoid(Z)
            activations.append(A)
        cache = {
            "A": activations,
            "Z": Z_values
        }
        return A, cache

    def predict(self, X):
        probabilities, _ = self.forward(X)
        predictions = np.argmax(probabilities, axis=1)
        if np.asarray(X).ndim == 1:
            return int(predictions[0])
        return predictions
    
    def compute_loss(self, Y_pred, Y_true):
        eps = 1e-12
        Y_pred = np.clip(Y_pred, eps, 1.0)          # avoid log(0)
        return -np.mean(np.sum(Y_true * np.log(Y_pred), axis=1))

    def backward(self, Y_true, cache):
        A, Z = cache["A"], cache["Z"]
        m = Y_true.shape[0]
        L = len(self.weights)
        dW, db = [None] * L, [None] * L

        dZ = (A[-1] - Y_true) / m

        for i in reversed(range(L)):
            dW[i] = A[i].T @ dZ
            db[i] = np.sum(dZ, axis=0, keepdims=True)

            if i > 0:
                dA = dZ @ self.weights[i].T         
                if self.activation == "relu":
                    dZ = dA * (Z[i - 1] > 0)         
                else:
                    dZ = dA * A[i] * (1 - A[i])      
        return {"dW": dW, "db": db}

    def update_parameters(self, grads, learning_rate):
        """Gradient descent step."""
        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * grads["dW"][i]
            self.biases[i] -= learning_rate * grads["db"][i]

def split_data(X, y, Y):
    X_train, X_temp, y_train, y_temp, Y_train, Y_temp = train_test_split( X, y, Y, test_size=0.30, random_state=42,stratify=y )
    X_val, X_test, y_val, y_test, Y_val, Y_test = train_test_split( X_temp, y_temp, Y_temp, test_size=0.50, random_state=42, stratify=y_temp )
    return ( X_train, X_val, X_test, y_train, y_val, y_test, Y_train, Y_val, Y_test)

def train_model(nn, X_train, Y_train, X_val, Y_val):

    for i in range(100):
        predictions, cache = nn.forward(X_train)
        grads = nn.backward(Y_train, cache)
        nn.update_parameters(grads, 0.1)

    validation_predictions, _ = nn.forward(X_val)
    validation_loss = nn.compute_loss(validation_predictions, Y_val)
    validation_accuracy = np.mean( np.argmax(validation_predictions, axis=1) == np.argmax(Y_val, axis=1) )
    print("Validation Accuracy:", f"{validation_accuracy:.2%}")
    return validation_loss

def evaluate_model(nn, X_test, Y_test):
    predictions, _ = nn.forward(X_test)
    accuracy = np.mean( np.argmax(predictions, axis=1) == np.argmax(Y_test, axis=1) )
    print("Test Accuracy:", f"{accuracy:.2%}")
    return accuracy


if __name__ == "__main__":
    X, y, Y = load_data()
    ( X_train, X_val, X_test, y_train, y_val, y_test, Y_train, Y_val, Y_test ) = split_data(X, y, Y)

    number_of_layers = int(input("Enter number of hidden layers: "))
    hidden_layers = []
    for i in range(number_of_layers):
        neurons = int(input(f"Enter number of neurons in hidden layer {i + 1}: "))
        hidden_layers.append(neurons)

    activation = input("Choose activation Relu or segmoid : ").lower()
    while activation not in ["relu", "sigmoid"]:
        activation = input(" choose relu or sigmoid : ").lower()

    nn = NeuralNetwork( hidden_layers=hidden_layers, activation=activation, random_state=42)
    train_model(nn, X_train, Y_train, X_val, Y_val)
    evaluate_model(nn, X_test, Y_test)
    sample = X_test[0]
    prediction = nn.predict(sample)
    print("Actual digit:", y_test[0])
    print("Predicted digit:", prediction)


    # print("X:", X.shape, X.min(), X.max(), "| y:", y.shape, "| Y:", Y.shape)
    # save_each_image(X, y)
    # what a learning cycle looks like
    #     P, cache = nn.forward(X)          # 1. guess
    #     loss = nn.compute_loss(P, Y)      # 2. score the guess
    #     grads = nn.backward(Y, cache)     # 3. who's to blame?
    #     nn.update_parameters(grads, 0.5)  # 4. adjust the weights