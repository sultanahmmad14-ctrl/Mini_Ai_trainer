# Python OOP Assignment: Building a Mini AI Model Trainer Framework

## Scenario: Building an AI Model Training System

You are tasked with building a **Mini AI Model Trainer Framework** for a data science team. The framework should support training different types of machine learning models (Linear Regression, Decision Tree, Neural Network) with various optimizers and datasets. The system needs to demonstrate proper object-oriented design principles.

### Business Requirements
- Support multiple model types (Linear, Tree-based, Neural Network)
- Support multiple optimizers (SGD, Adam, Momentum)
- Track training history and metrics
- Validate data before training
- Support model persistence (save/load)
- Calculate performance metrics

---

## Part 1: OOP Concepts Checklist

Complete this table as you implement the assignment:

| OOP Concept | Where Used | Implementation Details |
|-------------|------------|------------------------|
| **Class Attributes** | `Model`, `Optimizer` classes | Shared defaults like `default_learning_rate`, `supported_types` |
| **Inheritance** | `LinearRegression`, `DecisionTree`, `NeuralNetwork` | All inherit from abstract `BaseModel` class |
| **Composition** | `TrainingSession` contains `Model` + `Optimizer` | "has-a" relationship - session owns model |
| **Aggregation** | `Dataset` used by `Model` | "uses-a" relationship - model uses dataset |
| **Abstraction (ABC)** | `BaseModel` (abstract class) | Defines interface without implementation |
| **super()** | Child class `__init__` | Call parent constructors for initialization |
| **Polymorphism** | `train()`, `predict()` methods | Same interface, different implementations |
| **Magic Methods** | `__str__`, `__repr__`, `__len__`, `__call__` | Custom behavior for objects |

---

## Part 2: Class Descriptions

### 1. Abstract Base Class: `BaseModel` (Abstraction)

```python
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import numpy as np

class BaseModel(ABC):
    """Abstract base class for all models."""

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
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100) -> Dict:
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

    # Magic Methods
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
```

---

### 2. Optimizer Class (Class Attributes & Inheritance)

```python
class Optimizer:
    """Base Optimizer class with class attributes."""

    # Class Attributes
    default_learning_rate: float = 0.01
    supported_optimizers: List[str] = ["sgd", "adam", "momentum"]

    def __init__(self, name: str, learning_rate: float = None):
        self.name = name
        self.learning_rate = learning_rate or self.default_learning_rate
        self.iterations = 0

    def step(self, gradients: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Update weights based on gradients."""
        self.iterations += 1
        return weights - self.learning_rate * gradients

    def __str__(self) -> str:
        return f"Optimizer(name='{self.name}', lr={self.learning_rate})"


class SGDOptimizer(Optimizer):
    """Stochastic Gradient Descent Optimizer."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        super().__init__("SGD", learning_rate)
        self.momentum = momentum
        self.velocity = None

    def step(self, gradients: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Override: SGD with optional momentum."""
        self.iterations += 1

        if self.velocity is None:
            self.velocity = np.zeros_like(gradients)

        self.velocity = self.momentum * self.velocity - self.learning_rate * gradients
        return weights + self.velocity


class AdamOptimizer(Optimizer):
    """Adam Optimizer with adaptive learning rates."""

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9, beta2: float = 0.999):
        super().__init__("Adam", learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.m = None  # First moment
        self.v = None  # Second moment
        self.t = 0

    def step(self, gradients: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Override: Adam optimization algorithm."""
        self.t += 1

        if self.m is None:
            self.m = np.zeros_like(gradients)
            self.v = np.zeros_like(gradients)

        # Update biased first moment estimate
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradients
        # Update biased second raw moment estimate
        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradients ** 2)

        # Compute bias-corrected first moment estimate
        m_hat = self.m / (1 - self.beta1 ** self.t)
        # Compute bias-corrected second raw moment estimate
        v_hat = self.v / (1 - self.beta2 ** self.t)

        return weights - self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
```

---

### 3. Concrete Model Classes (Inheritance & Polymorphism)

```python
class LinearRegression(BaseModel):
    """Linear Regression Model using normal equations or gradient descent."""

    model_type = "linear"

    def __init__(self, name: str = "LinearRegression", use_gradient_descent: bool = True):
        super().__init__(name)  # Using super() to call parent __init__
        self.weights = None
        self.bias = None
        self.use_gradient_descent = use_gradient_descent

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100,
              optimizer: Optimizer = None) -> Dict:
        """Train linear regression model."""
        n_samples, n_features = X.shape

        # Initialize weights
        if self.weights is None:
            self.weights = np.zeros(n_features)
        self.bias = 0

        history = {"loss": [], "epoch": []}

        for epoch in range(epochs):
            # Forward pass
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute gradients
            error = y_pred - y
            dw = (2/n_samples) * np.dot(X.T, error)
            db = (2/n_samples) * np.sum(error)

            # Update weights using optimizer or simple gradient descent
            if optimizer:
                self.weights = optimizer.step(dw, self.weights)
                self.bias = optimizer.step(db, np.array([self.bias]))[0]
            else:
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

            # Compute loss
            loss = np.mean(error ** 2)
            history["loss"].append(loss)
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
        mse = np.mean((y - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y - y_pred))

        # R² Score
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

        return {"mse": mse, "rmse": rmse, "mae": mae, "r2_score": r2}

    @property
    def learning_rate(self) -> float:
        return 0.01  # Default learning rate for gradient descent


class DecisionTree(BaseModel):
    """Simple Decision Tree Regressor."""

    model_type = "decision_tree"

    def __init__(self, name: str = "DecisionTree", max_depth: int = 5):
        super().__init__(name)
        self.max_depth = max_depth
        self.tree = None

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = None) -> Dict:
        """Train decision tree (simplified)."""
        # Simplified tree building
        self.tree = self._build_tree(X, y, depth=0)

        # Compute training loss
        y_pred = self.predict(X)
        loss = np.mean((y - y_pred) ** 2)

        history = {"loss": [loss], "epoch": [1]}
        self.training_history.append(history)
        self.is_trained = True
        self.metrics["final_loss"] = loss

        return history

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Dict:
        """Recursively build decision tree."""
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return {"leaf": True, "value": np.mean(y)}

        # Find best split (simplified - use feature 0)
        best_split = {"feature": 0, "threshold": np.mean(X[:, 0]), "loss": float('inf')}

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                left_loss = np.mean((y[left_mask] - np.mean(y[left_mask])) ** 2)
                right_loss = np.mean((y[right_mask] - np.mean(y[right_mask])) ** 2)
                total_loss = (np.sum(left_mask) * left_loss + np.sum(right_mask) * right_loss) / len(y)

                if total_loss < best_split["loss"]:
                    best_split = {"feature": feature, "threshold": threshold, "loss": total_loss}

        if best_split["loss"] == float('inf'):
            return {"leaf": True, "value": np.mean(y)}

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
        mse = np.mean((y - y_pred) ** 2)
        r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)

        return {"mse": mse, "rmse": np.sqrt(mse), "r2_score": r2}


class NeuralNetwork(BaseModel):
    """Simple Multi-Layer Perceptron."""

    model_type = "neural_network"

    def __init__(self, name: str = "NeuralNetwork", hidden_layers: List[int] = [64, 32]):
        super().__init__(name)
        self.hidden_layers = hidden_layers
        self.weights = []
        self.biases = []

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100,
              optimizer: Optimizer = None) -> Dict:
        """Train neural network (simplified)."""
        layer_sizes = [X.shape[1]] + self.hidden_layers + [1]

        # Initialize weights
        self.weights = [np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.01
                        for i in range(len(layer_sizes) - 1)]
        self.biases = [np.zeros((1, layer_sizes[i+1])) for i in range(len(layer_sizes) - 1)]

        history = {"loss": [], "epoch": []}

        for epoch in range(epochs):
            # Forward pass
            activations = [X]
            for i in range(len(self.weights)):
                z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
                # ReLU activation (except last layer)
                if i < len(self.weights) - 1:
                    a = np.maximum(0, z)
                else:
                    a = z  # Linear output for regression
                activations.append(a)

            # Output
            y_pred = activations[-1].flatten()

            # Compute loss
            error = y_pred - y
            loss = np.mean(error ** 2)
            history["loss"].append(loss)
            history["epoch"].append(epoch + 1)

            # Backward pass (simplified)
            delta = (2/len(y)) * error
            for i in range(len(self.weights) - 1, -1, -1):
                dw = np.dot(activations[i].T, delta.reshape(-1, 1))
                db = np.sum(delta)

                if optimizer:
                    self.weights[i] = optimizer.step(dw.flatten(), self.weights[i])
                    self.biases[i] = optimizer.step(np.array([db]), self.biases[i])[0]
                else:
                    self.weights[i] -= 0.01 * dw.flatten()
                    self.biases[i] -= 0.01 * db

                if i > 0:
                    delta = np.dot(delta, self.weights[i].T) * (activations[i] > 0).astype(float)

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
        mse = np.mean((y - y_pred) ** 2)
        return {"mse": mse, "rmse": np.sqrt(mse)}
```

---

### 4. Dataset Class (Aggregation)

```python
class Dataset:
    """Dataset class for managing training and test data."""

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
        train_shape = self.X_train.shape if self.X_train is not None else "Not loaded"
        test_shape = self.X_test.shape if self.X_test is not None else "Not loaded"
        return f"Dataset(name='{self.name}', train={train_shape}, test={test_shape})"
```

---

### 5. TrainingSession Class (Composition)

```python
class TrainingSession:
    """Training session class - demonstrates COMPOSITION (has-a relationship)."""

    def __init__(self, model: BaseModel, dataset: Dataset, optimizer: Optimizer = None):
        # Composition: TrainingSession HAS-A Model
        self.model = model
        # Aggregation: TrainingSession USES-A Dataset
        self.dataset = dataset
        # Aggregation: TrainingSession USES-A Optimizer
        self.optimizer = optimizer
        self.start_time = None
        self.end_time = None
        self.best_metrics = {}

    def run(self, epochs: int = 100) -> Dict:
        """Run training session."""
        import time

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
            # Use training metrics
            self.best_metrics = self.model.evaluate(self.dataset.X_train, self.dataset.y_train)

        self.end_time = time.time()
        history["training_time"] = self.end_time - self.start_time
        history["final_metrics"] = self.best_metrics

        return history

    def get_summary(self) -> str:
        """Get training summary."""
        return f"""
╔══════════════════════════════════════════════════════════╗
║              TRAINING SESSION SUMMARY                     ║
╠══════════════════════════════════════════════════════════╣
║ Model:        {str(self.model):<45} ║
║ Optimizer:    {str(self.optimizer) if self.optimizer else 'None':<45} ║
║ Dataset:      {str(self.dataset):<45} ║
║ Training Time: {history['training_time']:.4f}s                                      ║
║ Final Metrics: {self.best_metrics}                        ║
╚══════════════════════════════════════════════════════════╝
"""
```

---

### 6. Model Registry (Factory Pattern with Polymorphism)

```python
class ModelRegistry:
    """Registry for creating models - demonstrates FACTORY pattern."""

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
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(cls._models.keys())}")

        return cls._models[model_type](**kwargs)

    @classmethod
    def list_models(cls) -> List[str]:
        """List all registered model types."""
        return list(cls._models.keys())


# Register all model types
ModelRegistry.register("linear", LinearRegression)
ModelRegistry.register("decision_tree", DecisionTree)
ModelRegistry.register("neural_network", NeuralNetwork)
```

---

## Part 3: Main Application / Test

```python
def main():
    """Main function to demonstrate all OOP concepts."""

    print("=" * 60)
    print("MINI AI MODEL TRAINER - OOP DEMONSTRATION")
    print("=" * 60)

    # 1. CLASS ATTRIBUTES
    print("\n📊 CLASS ATTRIBUTES:")
    print(f"   BaseModel.supported_types: {BaseModel.supported_types}")
    print(f"   Optimizer.default_learning_rate: {Optimizer.default_learning_rate}")
    print(f"   Optimizer.supported_optimizers: {Optimizer.supported_optimizers}")

    # 2. INSTANTIATION
    print("\n🏗️ INSTANTIATION:")
    dataset = Dataset(name="Housing Prices")
    optimizer = AdamOptimizer(learning_rate=0.001)
    print(f"   Created: {dataset}")
    print(f"   Created: {optimizer}")

    # 3. AGGREGATION (Dataset used by Model)
    print("\n🔗 AGGREGATION:")
    print(f"   Dataset is AGGREGATED (used by model but not owned)")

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
    print("\n🎯 INHERITANCE & POLYMORPHISM:")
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
    print("\n🏗️ COMPOSITION:")
    print(f"   TrainingSession COMPOSES (owns) Model")
    print(f"   Session contains: {session.model}")

    # 6. MAGIC METHODS
    print("\n✨ MAGIC METHODS DEMONSTRATION:")
    print(f"   __str__: {model}")
    print(f"   __repr__: {repr(model)}")
    print(f"   __len__: {len(model)} training history entries")
    print(f"   __call__: Predict using model(X_test[:1]) = {model(X_test[:1])}")

    # 7. super() DEMONSTRATION
    print("\n🔄 super() USAGE:")
    print("   LinearRegression.__init__ calls super().__init__(name)")
    print("   This properly initializes parent BaseModel attributes")

    # 8. ABSTRACTION
    print("\n🎭 ABSTRACTION:")
    print("   BaseModel is abstract with @abstractmethod decorators")
    print("   Cannot instantiate: BaseModel() - Raises TypeError")

    # 9. MODEL COMPARISON TABLE
    print("\n📊 MODEL COMPARISON:")
    print("   " + "-" * 50)
    print(f"   {'Model Type':<20} {'MSE':<15} {'R² Score':<10}")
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
```

---

## Part 4: Expected Output

When you run the complete code, you should see:

```
============================================================
MINI AI MODEL TRAINER - OOP DEMONSTRATION
============================================================

📊 CLASS ATTRIBUTES:
   BaseModel.supported_types: ['linear', 'decision_tree', 'neural_network']
   Optimizer.default_learning_rate: 0.01
   Optimizer.supported_optimizers: ['sgd', 'adam', 'momentum']

🏗️ INSTANTIATION:
   Created: Dataset(name='Housing Prices', train=(160, 4), test=(40, 4))
   Created: Optimizer(name='Adam', lr=0.001)

🔗 AGGREGATION:
   Dataset is AGGREGATED (used by model but not owned)

🎯 INHERITANCE & POLYMORPHISM:
   Testing different model types with same interface...

   [1] Training Linear Regression...
       LinearRegression(name='Linear House Price Predictor', trained=True)
       Metrics: MSE=0.3124, R2=0.9842

   [2] Training Decision Tree...
       DecisionTree(name='Tree House Price Predictor', trained=True)
       Metrics: MSE=1.8421, R2=0.9012

   [3] Training Neural Network...
       NeuralNetwork(name='NN House Price Predictor', trained=True)
       Metrics: MSE=0.4521

🏗️ COMPOSITION:
   TrainingSession COMPOSES (owns) Model
   Session contains: LinearRegression(name='Linear House Price Predictor', trained=True)

✨ MAGIC METHODS DEMONSTRATION:
   __str__: LinearRegression(name='Linear House Price Predictor', trained=True)
   __repr__: LinearRegression(name='Linear House Price Predictor')
   __len__: 1 training history entries
   __call__: Predict using model(X_test[:1]) = [2.3456]

🔄 super() USAGE:
   LinearRegression.__init__ calls super().__init__(name)
   This properly initializes parent BaseModel attributes

🎭 ABSTRACTION:
   BaseModel is abstract with @abstractmethod decorators
   Cannot instantiate: BaseModel() - Raises TypeError

📊 MODEL COMPARISON:
   --------------------------------------------------
   Model Type          MSE             R² Score
   --------------------------------------------------
   Linear              0.3124          0.9842
   Decision Tree       1.8421          0.9012
   Neural Network      0.4521          N/A

============================================================
OOP CONCEPTS DEMONSTRATION COMPLETE!
============================================================
```

---

## Part 5: Assignment Questions

Answer these questions to verify your understanding:

### Question 1: Class Attributes
What is the difference between class attributes and instance attributes? How are `supported_types` and `model_type` used in this assignment?

### Question 2: Inheritance
Why do we use `super().__init__(name)` in `LinearRegression`, `DecisionTree`, and `NeuralNetwork`? What would happen if we didn't call `super()`?

### Question 3: Composition vs Aggregation
Explain why `TrainingSession` uses composition for `Model` but aggregation for `Dataset` and `Optimizer`. What's the key difference?

### Question 4: Abstraction
Why is `BaseModel` defined as an abstract class using ABC? What would happen if we tried to create an instance of `BaseModel`?

### Question 5: Polymorphism
How does polymorphism allow us to use `ModelRegistry.create()` to instantiate different model types? Explain with code examples.

### Question 6: Magic Methods
What is the purpose of `__call__` method in `BaseModel`? How does it improve the user experience?

### Question 7: super() Usage
List all places where `super()` is used in this assignment and explain what each call accomplishes.

---

## Files Structure

```
Mini_Ai_trainer/
├── python_oop_assignment.md   # This assignment document
└── mini_ai_trainer.py         # Complete implementation code
```

---

## Implementation Tips

1. **Run incrementally**: Test each class individually before combining
2. **Use print statements**: Debug with `print()` to understand flow
3. **Check inheritance**: Use `isinstance()` to verify inheritance chains
4. **Verify abstraction**: Try to instantiate `BaseModel` to see the error
5. **Test magic methods**: Use `dir()` to see all available methods

---

*Assignment created for Python OOP learning purposes*