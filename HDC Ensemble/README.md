# HDC Ensemble for MNIST

A Hyperdimensional Computing (HDC) ensemble implementation for MNIST digit classification. This implementation demonstrates the effectiveness of ensemble methods in HDC by combining multiple models with:

- **Different random seeds**
- **Different patch sizes**
- **Different encoders**
- **Basic HDC ensemble (varying dimensions)**
- **Majority vote or bundled decision**

## Features

### Encoders
- **Random Projection**: Projects input onto random hyperplanes
- **Level Encoder**: Quantization-based encoding with position binding
- **Sparse Distributed**: SDR-based encoding with maintained sparsity
- **Patch Encoder**: Divides images into patches for local feature extraction
- **N-gram Encoder**: Captures spatial relationships using n-gram patterns

### Ensemble Methods
- **Majority Voting**: Each model gets one vote
- **Weighted Voting**: Models vote weighted by their accuracy
- **Soft Voting**: Averages probability distributions from all models
- **Bundled Decision**: Combines class prototypes across all models

### Adaptive Ensemble
- Weight calibration on validation data
- Model pruning based on performance threshold
- Diversity metrics for ensemble analysis

## Project Structure

```
HDC Ensemble/
├── hdc_encoders.py    # Different HDC encoding strategies
├── hdc_model.py       # Core HDC classifier implementation
├── hdc_ensemble.py    # Ensemble manager with voting methods
├── mnist_loader.py    # Simple MNIST data loader
├── main.py            # Main execution script
├── requirements.txt   # Dependencies
└── README.md          # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
```bash
cd "HDC Ensemble"
python main.py
```

### Using Individual Components

```python
from mnist_loader import load_mnist
from hdc_model import HDCModel
from hdc_ensemble import HDCEnsemble

# Load data
X_train, y_train, X_test, y_test = load_mnist()

# Create ensemble
ensemble = HDCEnsemble(num_classes=10, voting_method='soft')

# Add diverse models
for seed in [42, 142, 242]:
    model = HDCModel(
        dimension=10000,
        num_classes=10,
        encoder_type='random',
        encoder_params={'input_size': 784},
        seed=seed
    )
    ensemble.add_model(model)

# Train
ensemble.train(X_train, y_train, epochs=5)

# Evaluate
accuracy = ensemble.score(X_test, y_test)
print(f"Ensemble Accuracy: {accuracy:.4f}")

# Compare voting methods
results = ensemble.evaluate_all_methods(X_test, y_test)
for method, acc in results.items():
    print(f"{method}: {acc:.4f}")
```

### Creating a Patch-based Ensemble

```python
from hdc_ensemble import HDCEnsemble

ensemble = HDCEnsemble(num_classes=10)
ensemble.create_patch_ensemble(
    image_size=(28, 28),
    dimension=10000,
    patch_sizes=[4, 7, 14],    # Different receptive fields
    base_seed=42
)
```

### Creating a Diverse Encoder Ensemble

```python
from hdc_ensemble import HDCEnsemble

ensemble = HDCEnsemble(num_classes=10)
ensemble.create_diverse_ensemble(
    input_size=784,
    dimension=10000,
    num_models=4,
    encoder_types=['random', 'level', 'sparse', 'ngram']
)
```

### Creating a Basic HDC Ensemble

The basic HDC ensemble uses simple random projection encoding with varying hypervector dimensions to create diversity:

```python
from hdc_model import HDCModel
from hdc_ensemble import HDCEnsemble

ensemble = HDCEnsemble(num_classes=10, voting_method='soft')

# Basic HDC with varying dimensions for diversity
dimensions = [5000, 8000, 10000, 12000, 15000]
seeds = [42, 1042, 2042, 3042, 4042]

for dim, seed in zip(dimensions, seeds):
    model = HDCModel(
        dimension=dim,
        num_classes=10,
        encoder_type='random',  # Basic random projection
        encoder_params={'input_size': 784},
        seed=seed
    )
    ensemble.add_model(model)

# Train and evaluate
ensemble.train(X_train, y_train, epochs=5)
accuracy = ensemble.score(X_test, y_test)
```

## Configuration

In `main.py`, you can adjust:

```python
config = {
    'dimension': 10000,      # Hypervector dimensionality
    'epochs': 5,             # Training epochs per model
    'n_models': 5,           # Number of models in seed ensemble
    'encoder_type': 'random', # Default encoder for single model
    'n_train_samples': None,  # Limit training samples (None = all)
    'n_test_samples': None    # Limit test samples (None = all)
}
```

## How It Works

### Hyperdimensional Computing
HDC represents data as high-dimensional binary vectors (hypervectors). Classification involves:
1. Encoding input data into hypervectors
2. Bundling (adding) training samples by class to create class prototypes
3. Classifying by finding the most similar class prototype

### Ensemble Benefits
- **Different seeds**: Creates diversity through random initialization
- **Different encoders**: Captures different aspects of the data
- **Different patch sizes**: Captures features at multiple scales
- **Voting methods**: Combines model outputs for robust predictions

## Expected Results

With default settings on full MNIST:
- Single Model: ~84-88%
- Ensemble (soft voting): ~88-92%

The ensemble typically improves accuracy by 2-5% over a single model.

## References

- Kanerva, P. (2009). Hyperdimensional computing: An introduction to computing in distributed representation with high-dimensional random vectors.
- Imani, M., et al. (2019). A framework for collaborative learning in secure high-dimensional space.
