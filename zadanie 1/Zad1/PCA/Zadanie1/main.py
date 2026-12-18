import numpy as np


#------Wczytanie danych

def load_data(filename):
    data = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            features = [float(x) for x in parts[:-1]]
            label = 1 if parts[-1] == 'tested_positive' else 0
            data.append(features + [label])
    return np.array(data)


data = load_data('data.txt')
X = data[:, :-1]
y = data[:, -1].astype(int)
print(f"Wczytano {X.shape[0]} próbek, {X.shape[1]} cech.")


#------Przetwarzanie danych

cols_with_zeros = [1, 2, 3, 4, 5] #Lista indeksów kolumn w których wartość to 0

X_clean = X.copy()

# Zamiana wartości 0 na NaN
for col in cols_with_zeros:
    X_clean[X_clean[:, col] == 0, col] = np.nan

#Mediana
for col in cols_with_zeros:
    median_val = np.nanmedian(X_clean[:, col])
    X_clean[np.isnan(X_clean[:, col]), col] = median_val


np.random.seed(42)

#Mieszanie
n_samples = X_clean.shape[0]
indices = np.random.permutation(n_samples)
split_idx = int(0.8 * n_samples)
train_idx = indices[:split_idx]
test_idx = indices[split_idx:]

#Wybór
X_train_raw = X_clean[train_idx]
y_train = y[train_idx]
X_test_raw = X_clean[test_idx]
y_test = y[test_idx]

#Standaryzacja
mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)

X_train = (X_train_raw - mean) / std
X_test = (X_test_raw - mean) / std  # Używamy parametrów z train!



#------PCA

def pca_fit(X, variance_threshold=0.95):
    n_samples, n_features = X.shape
    cov = np.dot(X.T, X) / (n_samples - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
    cumulative_variance = np.cumsum(explained_variance_ratio)
    n_components = np.argmax(cumulative_variance >= variance_threshold) + 1
    components = eigenvectors[:, :n_components]
    return components


def pca_transform(X, components):
    return np.dot(X, components)


#Trenowanie na zbiorze treningowym
components = pca_fit(X_train)
print(f"Liczba komponentów PCA (95% wariancji): {components.shape[1]}")

X_train_pca = pca_transform(X_train, components)
X_test_pca = pca_transform(X_test, components)



#------Sieć Neuronowa

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        self.lr = learning_rate

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, X, y, output):
        n_samples = X.shape[0]

        error_output = output - y.reshape(-1, 1)
        delta_output = error_output

        # Bład wartstwy ukrytej
        error_hidden = np.dot(delta_output, self.W2.T)
        delta_hidden = error_hidden * sigmoid_derivative(self.a1)

        dW2 = np.dot(self.a1.T, delta_output) / n_samples
        db2 = np.sum(delta_output, axis=0, keepdims=True) / n_samples
        dW1 = np.dot(X.T, delta_hidden) / n_samples
        db1 = np.sum(delta_hidden, axis=0, keepdims=True) / n_samples

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=2000):
        for epoch in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output)
            if epoch % 200 == 0:
                # Strata BCE - teraz zgodna z gradientem
                loss = -np.mean(y * np.log(output + 1e-8) + (1 - y) * np.log(1 - output + 1e-8))
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X):
        output = self.forward(X)
        return (output > 0.5).astype(int).flatten()


input_size = X_train_pca.shape[1]
hidden_size = 16
output_size = 1
nn = NeuralNetwork(input_size, hidden_size, output_size, learning_rate=0.1)
nn.train(X_train_pca, y_train, epochs=2000)

#------Wynik
y_pred = nn.predict(X_test_pca)
accuracy = np.mean(y_pred == y_test)
print(f"\nDokładność na zbiorze testowym: {accuracy:.4f}")

tp = np.sum((y_test == 1) & (y_pred == 1))
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
print(f"Macierz konfuzji: TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")