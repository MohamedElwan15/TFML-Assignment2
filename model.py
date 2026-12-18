import numpy as np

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

if __name__ == "__main__":
    num_layers = int(input("Enter number of hidden layers: "))

    hidden_layers = []
    for i in range(num_layers):
        neurons = int(input(f"Enter number of neurons in hidden layer {i + 1}: "))
        hidden_layers.append(neurons)

    activation = input("Choose activation (relu/sigmoid): ").strip().lower()

    while activation not in ["relu", "sigmoid"]:
        activation = input("Invalid choice. Enter relu or sigmoid: ").strip().lower()

    model = NeuralNetwork(hidden_layers, activation, input_size = 64, output_size = 10, random_state=42)

    print("\nNetwork architecture:", model.layer_sizes)
    print("Activation function:", model.activation)

    for i in range(len(model.weights)):
        print(f"\nLayer {i + 1}:")
        print("Weights shape:", model.weights[i].shape)
        print("Biases shape:", model.biases[i].shape)

    X_test = np.random.default_rng(42).random((5, 64))

    predictions, cache = model.forward(X_test)

    print("\nPredictions shape:", predictions.shape)
    print("Probabilities sum:", predictions.sum(axis=1))

    print("\nActivations:")
    for i, A in enumerate(cache["A"]):
        print(f"Layer {i}: {A.shape}")

    print("\nWeighted sums:")
    for i, Z in enumerate(cache["Z"]):
        print(f"Layer {i + 1}: {Z.shape}")