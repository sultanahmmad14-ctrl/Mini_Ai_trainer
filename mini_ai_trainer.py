"""
Mini AI Model Trainer Framework
===============================
A comprehensive OOP demonstration covering:
- Class Attributes, Inheritance, Composition, Aggregation
- Abstraction (ABC), super(), Polymorphism, and Magic Methods
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np
import time


# =============================================================================
# PART 1: ABSTRACT BASE CLASS (Abstraction)
# =============================================================================

class BaseModel(ABC):
    """
    Abstract base class for all models.
    Demonstrates: Abstraction, Class Attributes, Magic Methods
    """

    # Class Attributes (shared by all subclasses)
    model_type: str = "base"
    supported_types: List[str] = ["linear", "decision_tree", "neural_network"]

    def __init__(self, name: str = "Model"):
        # Instance Attributes
        self.name = name
        self.is_trained = False
        self.metrics = {}
        self.training_history = []

    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, **kwargs) -> Dict:
        """Train the model on given data."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data."""
        pass

    @abstractmethod
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance."""
        pass

    # --- Magic Methods ---

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', trained={self.is_trained})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"

    def __len__(self) -> int:
        """Returns number of training epochs completed."""
        return len(self.training_history)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Allow model to be called like a function for predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")
        return self.predict(X)


# =============================================================================
# PART 2: OPTIMIZER CLASSES (Inheritance, Class Attributes)
# =============================================================================

class Optimizer:
    """
    Base Optimizer class with class attributes.
    Demonstrates: Class Attributes, Inheritance
    """

    # Class Attributes
    default_learning_rate: float = 0.01
    supported_optimizers: List[str] = ["sgd", "adam", "momentum"]

    def __init__(self, name: str, learning_rate: float = None):
        self.name = name
        self.learning_rate = learning_rate if learning_rate else self.default_learning_rate
        self.iterations = 0

    def step(self, gradients: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Update weights based on gradients."""
        self.iterations += 1
        return weights - self.learning_rate * gradients

    def __str__(self) -> str:
        return f"Optimizer(name='{self.name}', lr={self.learning_rate})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(learning_rate={self.learning_rate})"


class SGDOptimizer(Optimizer):
    """Stochastic Gradient Descent Optimizer with optional momentum."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        super().__init__("SGD", learning_rate)  # super() call
        self.momentum = momentum
        self.velocity = {}  # Track velocity per layer by shape

    def step(self, gradients: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Override: SGD with optional momentum."""
        self.iterations += 1

        # Use shape as key to track velocity per layer
        shape_key = gradients.shape

        if shape_key not in self.velocity:
            self.velocity[shape_key] = np.zeros_like(gradients)

        self.velocity[shape_key] = self.momentum * self.velocity[shape_key] - self.learning_rate * gradients
        return weights + self.velocity[shape_key]


class AdamOptimizer(Optimizer):
    """Adam Optimizer with adaptive learning rates."""

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9, beta2: float = 0.999):
        super().__init__("Adam", learning_rate)  # super() call
        self.beta1 = beta1
        self.beta2 = beta2
        self.m = {}  # First moment (per layer)
        self.v = {}  # Second moment (per layer)
        self.t = 0

    def step(self, gradients: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Override: Adam optimization algorithm."""
        self.t += 1

        # Use shape as key to track moments per layer
        shape_key = gradients.shape

        if shape_key not in self.m:
            self.m[shape_key] = np.zeros_like(gradients)
            self.v[shape_key] = np.zeros_like(gradients)

        # Update biased first moment estimate
        self.m[shape_key] = self.beta1 * self.m[shape_key] + (1 - self.beta1) * gradients
        # Update biased second raw moment estimate
        self.v[shape_key] = self.beta2 * self.v[shape_key] + (1 - self.beta2) * (gradients ** 2)

        # Compute bias-corrected estimates
        m_hat = self.m[shape_key] / (1 - self.beta1 ** self.t)
        v_hat = self.v[shape_key] / (1 - self.beta2 ** self.t)

        return weights - self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)


# =============================================================================
# PART 3: CONCRETE MODEL CLASSES (Inheritance & Polymorphism)
# =============================================================================

class LinearRegression(BaseModel):
    """
    Linear Regression Model.
    Demonstrates: Inheritance, super(), Polymorphism
    """

    model_type = "linear"

    def __init__(self, name: str = "LinearRegression"):
        super().__init__(name)  # super() call - calls BaseModel.__init__
        self.weights = None
        self.bias = None
        self._learning_rate = 0.01

    @property
    def learning_rate(self) -> float:
        return self._learning_rate

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, optimizer=None) -> Dict:
        """Train linear regression model."""
        n_samples, n_features = X.shape

        # Initialize weights
        if self.weights is None:
            self.weights = np.zeros(n_features)
        self.bias = 0.0

        history = {"loss": [], "epoch": []}

        for epoch in range(epochs):
            # Forward pass
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute gradients
            error = y_pred - y
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update weights
            if optimizer:
                self.weights = optimizer.step(dw, self.weights)
                self.bias = optimizer.step(db, np.array([self.bias]))[0]
            else:
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

            # Compute loss
            loss = np.mean(error ** 2)
            history["loss"].append(float(loss))
            history["epoch"].append(epoch + 1)

        self.training_history.append(history)
        self.is_trained = True
        self.metrics["final_loss"] = history["loss"][-1]

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using linear model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")
        return np.dot(X, self.weights) + self.bias

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model with various metrics."""
        y_pred = self.predict(X)
        mse = float(np.mean((y - y_pred) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(y - y_pred)))

        # R2 Score
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = float(1 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0

        return {"mse": mse, "rmse": rmse, "mae": mae, "r2_score": r2}


class DecisionTree(BaseModel):
    """Simple Decision Tree Regressor."""

    model_type = "decision_tree"

    def __init__(self, name: str = "DecisionTree", max_depth: int = 5):
        super().__init__(name)  # super() call
        self.max_depth = max_depth
        self.tree = None

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = None, optimizer=None) -> Dict:
        """Train decision tree (simplified)."""
        self.tree = self._build_tree(X, y, depth=0)
        self.is_trained = True  # Set BEFORE calling predict()

        # Compute training loss
        y_pred = self.predict(X)
        loss = float(np.mean((y - y_pred) ** 2))

        history = {"loss": [loss], "epoch": [1]}
        self.training_history.append(history)
        self.metrics["final_loss"] = loss

        return history

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Dict:
        """Recursively build decision tree."""
        if depth >= self.max_depth or len(np.unique(y)) <= 1:
            return {"leaf": True, "value": float(np.mean(y))}

        # Find best split (simplified)
        best_split = {"feature": 0, "threshold": float(np.mean(X[:, 0])), "loss": float('inf')}

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                left_loss = float(np.mean((y[left_mask] - np.mean(y[left_mask])) ** 2))
                right_loss = float(np.mean((y[right_mask] - np.mean(y[right_mask])) ** 2))
                total_loss = (np.sum(left_mask) * left_loss + np.sum(right_mask) * right_loss) / len(y)

                if total_loss < best_split["loss"]:
                    best_split = {"feature": feature, "threshold": float(threshold), "loss": total_loss}

        if best_split["loss"] == float('inf'):
            return {"leaf": True, "value": float(np.mean(y))}

        feature = best_split["feature"]
        threshold = best_split["threshold"]
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[right_mask], y[right_mask], depth + 1)
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using decision tree."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")
        return np.array([self._predict_single(x, self.tree) for x in X])

    def _predict_single(self, x: np.ndarray, node: Dict) -> float:
        """Predict single sample."""
        if node["leaf"]:
            return node["value"]

        if x[node["feature"]] <= node["threshold"]:
            return self._predict_single(x, node["left"])
        return self._predict_single(x, node["right"])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate decision tree."""
        y_pred = self.predict(X)
        mse = float(np.mean((y - y_pred) ** 2))
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = float(1 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0

        return {"mse": mse, "rmse": float(np.sqrt(mse)), "r2_score": r2}


class NeuralNetwork(BaseModel):
    """Simple Multi-Layer Perceptron."""

    model_type = "neural_network"

    def __init__(self, name: str = "NeuralNetwork", hidden_layers: List[int] = [64, 32]):
        super().__init__(name)  # super() call
        self.hidden_layers = hidden_layers
        self.weights = []
        self.biases = []

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, optimizer=None) -> Dict:
        """Train neural network (simplified)."""
        layer_sizes = [X.shape[1]] + self.hidden_layers + [1]
        n_samples = X.shape[0]

        # Initialize weights with Xavier initialization
        self.weights = [np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
                       for i in range(len(layer_sizes) - 1)]
        self.biases = [np.zeros((1, layer_sizes[i + 1])) for i in range(len(layer_sizes) - 1)]

        history = {"loss": [], "epoch": []}

        for epoch in range(epochs):
            # Forward pass
            activations = [X]
            zs = []  # Store pre-activations for backprop
            for i in range(len(self.weights)):
                z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
                zs.append(z)
                # ReLU activation (except last layer)
                if i < len(self.weights) - 1:
                    a = np.maximum(0, z)
                else:
                    a = z
                activations.append(a)

            y_pred = activations[-1].flatten()

            # Compute loss
            error = y_pred - y
            loss = float(np.mean(error ** 2))
            history["loss"].append(loss)
            history["epoch"].append(epoch + 1)

            # Backward pass
            # delta: gradient of loss w.r.t. output (before activation for output layer)
            delta = (error.reshape(-1, 1) * 2) / n_samples

            for i in range(len(self.weights) - 1, -1, -1):
                # Gradient of weights: dL/dw = a_prev.T @ delta
                dw = np.dot(activations[i].T, delta) / n_samples
                db = np.sum(delta, axis=0, keepdims=True) / n_samples

                if optimizer:
                    # Flatten gradients for optimizer
                    dw_flat = dw.ravel()
                    updated_weights = optimizer.step(dw_flat, self.weights[i].ravel()).reshape(self.weights[i].shape)
                    self.weights[i] = updated_weights
                    self.biases[i] = optimizer.step(db.ravel(), self.biases[i].ravel()).reshape(self.biases[i].shape)
                else:
                    self.weights[i] -= 0.01 * dw
                    self.biases[i] -= 0.01 * db

                # Backpropagate delta to previous layer
                if i > 0:
                    delta = np.dot(delta, self.weights[i].T)
                    # Apply ReLU derivative: dz_i/da_{i-1} * da_{i-1}/dz_{i-1}
                    delta = delta * (zs[i-1] > 0).astype(float)

        self.training_history.append(history)
        self.is_trained = True
        self.metrics["final_loss"] = history["loss"][-1]

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using neural network."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")

        activations = X
        for i in range(len(self.weights)):
            z = np.dot(activations, self.weights[i]) + self.biases[i]
            if i < len(self.weights) - 1:
                activations = np.maximum(0, z)
            else:
                activations = z

        return activations.flatten()

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate neural network."""
        y_pred = self.predict(X)
        mse = float(np.mean((y - y_pred) ** 2))
        return {"mse": mse, "rmse": float(np.sqrt(mse))}


# =============================================================================
# PART 4: DATASET CLASS (Aggregation)
# =============================================================================

class Dataset:
    """
    Dataset class for managing training and test data.
    Demonstrates: Aggregation (uses-a relationship)
    """

    def __init__(self, name: str = "Dataset"):
        self.name = name
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None

    def load_data(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray = None, y_test: np.ndarray = None):
        """Load training and test data."""
        self.validate_data(X_train, y_train)
        self.X_train = X_train
        self.y_train = y_train

        if X_test is not None and y_test is not None:
            self.validate_data(X_test, y_test)
            self.X_test = X_test
            self.y_test = y_test

    def validate_data(self, X: np.ndarray, y: np.ndarray):
        """Validate data shapes and values."""
        if X is None or y is None:
            raise ValueError("Data cannot be None!")

        if len(X) != len(y):
            raise ValueError(f"X and y must have same length. Got X: {len(X)}, y: {len(y)}")

        if np.isnan(X).any() or np.isnan(y).any():
            raise ValueError("Data contains NaN values!")

        if np.isinf(X).any() or np.isinf(y).any():
            raise ValueError("Data contains infinite values!")

    def __len__(self) -> int:
        """Returns number of training samples."""
        return len(self.X_train) if self.X_train is not None else 0

    def __str__(self) -> str:
        train_shape = tuple(self.X_train.shape) if self.X_train is not None else "Not loaded"
        test_shape = tuple(self.X_test.shape) if self.X_test is not None else "Not loaded"
        return f"Dataset(name='{self.name}', train={train_shape}, test={test_shape})"


# =============================================================================
# PART 5: TRAINING SESSION CLASS (Composition)
# =============================================================================

class TrainingSession:
    """
    Training session class.
    Demonstrates: Composition (has-a relationship - owns the model)
    Aggregation (uses-a relationship - uses dataset and optimizer)
    """

    def __init__(self, model: BaseModel, dataset: Dataset, optimizer: Optimizer = None):
        # Composition: TrainingSession HAS-A Model (owns it)
        self.model = model
        # Aggregation: TrainingSession USES-A Dataset (doesn't own it)
        self.dataset = dataset
        # Aggregation: TrainingSession USES-A Optimizer (doesn't own it)
        self.optimizer = optimizer
        self.start_time = None
        self.end_time = None
        self.best_metrics = {}

    def run(self, epochs: int = 100) -> Dict:
        """Run training session."""
        self.start_time = time.time()

        # Check if dataset is loaded
        if len(self.dataset) == 0:
            raise ValueError("Dataset is empty! Load data first.")

        # Train model
        history = self.model.train(
            self.dataset.X_train,
            self.dataset.y_train,
            epochs=epochs,
            optimizer=self.optimizer
        )

        # Evaluate on test set if available
        if self.dataset.X_test is not None:
            self.best_metrics = self.model.evaluate(self.dataset.X_test, self.dataset.y_test)
        else:
            self.best_metrics = self.model.evaluate(self.dataset.X_train, self.dataset.y_train)

        self.end_time = time.time()
        history["training_time"] = self.end_time - self.start_time
        history["final_metrics"] = self.best_metrics

        return history

    def get_summary(self) -> str:
        """Get training summary."""
        training_time = (self.end_time - self.start_time) if self.end_time else 0
        return f"""
╔══════════════════════════════════════════════════════════╗
║              TRAINING SESSION SUMMARY                     ║
╠══════════════════════════════════════════════════════════╣
║ Model:        {str(self.model):<45} ║
║ Optimizer:    {str(self.optimizer) if self.optimizer else 'None':<45} ║
║ Dataset:      {str(self.dataset):<45} ║
║ Training Time: {training_time:.4f}s                                      ║
║ Final Metrics: {self.best_metrics}                        ║
╚══════════════════════════════════════════════════════════╝
"""


# =============================================================================
# PART 6: MODEL REGISTRY (Factory Pattern with Polymorphism)
# =============================================================================

class ModelRegistry:
    """
    Registry for creating models.
    Demonstrates: Factory Pattern, Polymorphism
    """

    # Class Attribute
    _models: Dict[str, type] = {}

    @classmethod
    def register(cls, model_type: str, model_class: type):
        """Register a new model type."""
        cls._models[model_type] = model_class

    @classmethod
    def create(cls, model_type: str, **kwargs) -> BaseModel:
        """Create model by type - demonstrates polymorphism."""
        if model_type not in cls._models:
            available = list(cls._models.keys())
            raise ValueError(f"Unknown model type: {model_type}. Available: {available}")
        return cls._models[model_type](**kwargs)

    @classmethod
    def list_models(cls) -> List[str]:
        """List all registered model types."""
        return list(cls._models.keys())


# Register all model types
ModelRegistry.register("linear", LinearRegression)
ModelRegistry.register("decision_tree", DecisionTree)
ModelRegistry.register("neural_network", NeuralNetwork)


# =============================================================================
# PART 7: MAIN APPLICATION
# =============================================================================

def main():
    """Main function to demonstrate all OOP concepts."""

    print("=" * 60)
    print("MINI AI MODEL TRAINER - OOP DEMONSTRATION")
    print("=" * 60)

    # 1. CLASS ATTRIBUTES
    print("\n[CLASS ATTRIBUTES]:")
    print(f"   BaseModel.supported_types: {BaseModel.supported_types}")
    print(f"   Optimizer.default_learning_rate: {Optimizer.default_learning_rate}")
    print(f"   Optimizer.supported_optimizers: {Optimizer.supported_optimizers}")

    # 2. INSTANTIATION
    print("\n[INSTANTIATION]:")
    dataset = Dataset(name="Housing Prices")
    optimizer = AdamOptimizer(learning_rate=0.001)
    print(f"   Created: {dataset}")
    print(f"   Created: {optimizer}")

    # 3. AGGREGATION
    print("\n[AGGREGATION]:")
    print("   Dataset is AGGREGATED (used by model but not owned)")
    print("   Optimizer is AGGREGATED (used by model but not owned)")

    # Generate sample data
    np.random.seed(42)
    n_samples = 200
    X = np.random.randn(n_samples, 4)  # 4 features
    true_weights = np.array([1.5, -2.0, 3.0, 0.5])
    y = np.dot(X, true_weights) + np.random.randn(n_samples) * 0.5

    # Split data
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    dataset.load_data(X_train, y_train, X_test, y_test)
    print(f"   Loaded dataset: {len(dataset)} training samples")

    # 4. INHERITANCE & POLYMORPHISM
    print("\n[INHERITANCE & POLYMORPHISM]:")
    print("   Testing different model types with same interface...")

    results = {}

    # Train Linear Regression
    print("\n   [1] Training Linear Regression...")
    model = ModelRegistry.create("linear", name="Linear House Price Predictor")
    session = TrainingSession(model, dataset, optimizer)
    history = session.run(epochs=50)
    metrics = model.evaluate(X_test, y_test)
    results["Linear"] = metrics
    print(f"       {model}")
    print(f"       Metrics: MSE={metrics['mse']:.4f}, R2={metrics['r2_score']:.4f}")

    # Train Decision Tree
    print("\n   [2] Training Decision Tree...")
    model2 = ModelRegistry.create("decision_tree", name="Tree House Price Predictor", max_depth=5)
    session2 = TrainingSession(model2, dataset)
    history2 = session2.run(epochs=10)
    metrics2 = model2.evaluate(X_test, y_test)
    results["Decision Tree"] = metrics2
    print(f"       {model2}")
    print(f"       Metrics: MSE={metrics2['mse']:.4f}, R2={metrics2['r2_score']:.4f}")

    # Train Neural Network
    print("\n   [3] Training Neural Network...")
    model3 = ModelRegistry.create("neural_network", name="NN House Price Predictor", hidden_layers=[32, 16])
    optimizer_nn = SGDOptimizer(learning_rate=0.01, momentum=0.9)
    session3 = TrainingSession(model3, dataset, optimizer_nn)
    history3 = session3.run(epochs=100)
    metrics3 = model3.evaluate(X_test, y_test)
    results["Neural Network"] = metrics3
    print(f"       {model3}")
    print(f"       Metrics: MSE={metrics3['mse']:.4f}")

    # 5. COMPOSITION
    print("\n[COMPOSITION]:")
    print(f"   TrainingSession COMPOSES (owns) Model")
    print(f"   Session contains: {session.model}")

    # 6. MAGIC METHODS
    print("\n[MAGIC METHODS DEMONSTRATION]:")
    print(f"   __str__: {model}")
    print(f"   __repr__: {repr(model)}")
    print(f"   __len__: {len(model)} training history entries")
    print(f"   __call__: model(X_test[:1]) = {model(X_test[:1])}")

    # 7. super() DEMONSTRATION
    print("\n[super() USAGE]:")
    print("   LinearRegression.__init__ calls super().__init__(name)")
    print("   DecisionTree.__init__ calls super().__init__(name)")
    print("   NeuralNetwork.__init__ calls super().__init__(name)")
    print("   This properly initializes parent BaseModel attributes")

    # 8. ABSTRACTION
    print("\n[ABSTRACTION]:")
    print("   BaseModel is abstract with @abstractmethod decorators")
    print("   Try: base = BaseModel() -> Raises TypeError")

    try:
        base = BaseModel()
    except TypeError as e:
        print(f"   Error when trying to instantiate BaseModel: {e}")

    # 9. MODEL COMPARISON TABLE
    print("\nMODEL COMPARISON:")
    print("   " + "-" * 50)
    print(f"   {'Model Type':<20} {'MSE':<15} {'R2 Score':<10}")
    print("   " + "-" * 50)
    for name, m in results.items():
        r2 = m.get('r2_score', 'N/A')
        r2_str = f"{r2:.4f}" if isinstance(r2, float) else r2
        print(f"   {name:<20} {m['mse']:<15.4f} {r2_str:<10}")

    print("\n" + "=" * 60)
    print("OOP CONCEPTS DEMONSTRATION COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()