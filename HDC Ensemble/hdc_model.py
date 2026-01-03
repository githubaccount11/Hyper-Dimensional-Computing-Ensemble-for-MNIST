"""
HDC Model for Classification
Implements the core HDC classifier with associative memory
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple
from hdc_encoders import BaseEncoder, get_encoder


class HDCModel:
    """
    Hyperdimensional Computing Model for Classification
    
    Implements:
    - Encoding with configurable encoder
    - Class prototype learning (bundling)
    - Similarity-based classification
    - Iterative retraining
    """
    
    def __init__(
        self,
        dimension: int = 10000,
        num_classes: int = 10,
        encoder_type: str = 'random',
        encoder_params: Optional[Dict[str, Any]] = None,
        seed: int = 42
    ):
        """
        Initialize HDC Model
        
        Args:
            dimension: Dimensionality of hypervectors
            num_classes: Number of classes
            encoder_type: Type of encoder to use
            encoder_params: Parameters for the encoder
            seed: Random seed
        """
        self.dimension = dimension
        self.num_classes = num_classes
        self.encoder_type = encoder_type
        self.encoder_params = encoder_params or {}
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        
        # Initialize class prototypes
        self.class_hvs = np.zeros((num_classes, dimension), dtype=np.float32)
        self.class_counts = np.zeros(num_classes, dtype=np.int32)
        
        # Encoder will be initialized when input size is known
        self.encoder: Optional[BaseEncoder] = None
        self.is_trained = False
        
    def _init_encoder(self, input_size: int):
        """Initialize encoder with known input size"""
        params = {**self.encoder_params, 'seed': self.seed}
        
        if self.encoder_type == 'patch':
            # Assume square image
            side = int(np.sqrt(input_size))
            params['image_size'] = (side, side)
        else:
            params['input_size'] = input_size
            
        self.encoder = get_encoder(self.encoder_type, self.dimension, **params)
    
    def encode(self, X: np.ndarray) -> np.ndarray:
        """
        Encode input data to hypervectors
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Encoded hypervectors of shape (n_samples, dimension)
        """
        if self.encoder is None:
            self._init_encoder(X.shape[1] if X.ndim > 1 else X.shape[0])
        
        return self.encoder.encode(X)
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 1, 
              learning_rate: float = 1.0, verbose: bool = False) -> Dict[str, Any]:
        """
        Train the HDC model
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Labels of shape (n_samples,)
            epochs: Number of training epochs
            learning_rate: Learning rate for retraining
            verbose: Whether to print progress
            
        Returns:
            Training history
        """
        n_samples = X.shape[0]
        history = {'accuracy': [], 'epoch': []}
        
        # Initialize encoder if needed
        if self.encoder is None:
            self._init_encoder(X.shape[1])
        
        # Encode all training data
        if verbose:
            print("Encoding training data...")
        encoded_X = self.encode(X)
        
        # Initial training: Bundle all samples into class prototypes
        if verbose:
            print("Initial bundling...")
        self.class_hvs = np.zeros((self.num_classes, self.dimension), dtype=np.float32)
        self.class_counts = np.zeros(self.num_classes, dtype=np.int32)
        
        for i in range(n_samples):
            label = y[i]
            self.class_hvs[label] += encoded_X[i]
            self.class_counts[label] += 1
        
        # Normalize class prototypes
        for c in range(self.num_classes):
            if self.class_counts[c] > 0:
                self.class_hvs[c] = np.sign(self.class_hvs[c])
                self.class_hvs[c][self.class_hvs[c] == 0] = 1
        
        self.is_trained = True
        
        # Evaluate initial accuracy
        predictions = self._predict_encoded(encoded_X)
        accuracy = np.mean(predictions == y)
        history['accuracy'].append(accuracy)
        history['epoch'].append(0)
        
        if verbose:
            print(f"Epoch 0 (Initial): Accuracy = {accuracy:.4f}")
        
        # Iterative retraining
        for epoch in range(1, epochs + 1):
            mistakes = 0
            
            # Single-pass retraining
            for i in range(n_samples):
                prediction = self._predict_single(encoded_X[i])
                true_label = y[i]
                
                if prediction != true_label:
                    mistakes += 1
                    # Update prototypes: subtract from wrong class, add to correct class
                    self.class_hvs[prediction] -= learning_rate * encoded_X[i]
                    self.class_hvs[true_label] += learning_rate * encoded_X[i]
            
            # Re-normalize prototypes
            for c in range(self.num_classes):
                norm = np.linalg.norm(self.class_hvs[c])
                if norm > 0:
                    self.class_hvs[c] = self.class_hvs[c] / norm * self.dimension
            
            # Evaluate
            predictions = self._predict_encoded(encoded_X)
            accuracy = np.mean(predictions == y)
            history['accuracy'].append(accuracy)
            history['epoch'].append(epoch)
            
            if verbose:
                print(f"Epoch {epoch}: Accuracy = {accuracy:.4f}, Mistakes = {mistakes}")
            
            # Early stopping if perfect accuracy
            if accuracy == 1.0:
                if verbose:
                    print("Perfect accuracy reached, stopping early")
                break
        
        return history
    
    def _compute_similarity(self, hv: np.ndarray, class_hv: np.ndarray) -> float:
        """Compute cosine similarity between hypervectors"""
        dot = np.dot(hv.astype(np.float32), class_hv.astype(np.float32))
        norm1 = np.linalg.norm(hv)
        norm2 = np.linalg.norm(class_hv)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)
    
    def _predict_single(self, hv: np.ndarray) -> int:
        """Predict class for a single encoded sample"""
        similarities = []
        for c in range(self.num_classes):
            sim = self._compute_similarity(hv, self.class_hvs[c])
            similarities.append(sim)
        return int(np.argmax(similarities))
    
    def _predict_encoded(self, encoded_X: np.ndarray) -> np.ndarray:
        """Predict classes for encoded samples"""
        n_samples = encoded_X.shape[0]
        predictions = np.zeros(n_samples, dtype=np.int32)
        
        for i in range(n_samples):
            predictions[i] = self._predict_single(encoded_X[i])
        
        return predictions
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict classes for input data
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Predicted labels of shape (n_samples,)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        encoded_X = self.encode(X)
        return self._predict_encoded(encoded_X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (similarity scores) for input data
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Similarity scores of shape (n_samples, num_classes)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        encoded_X = self.encode(X)
        n_samples = encoded_X.shape[0]
        scores = np.zeros((n_samples, self.num_classes), dtype=np.float32)
        
        for i in range(n_samples):
            for c in range(self.num_classes):
                scores[i, c] = self._compute_similarity(encoded_X[i], self.class_hvs[c])
        
        # Convert to probabilities using softmax
        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        return probs
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy on given data
        
        Args:
            X: Input data
            y: True labels
            
        Returns:
            Accuracy score
        """
        predictions = self.predict(X)
        return float(np.mean(predictions == y))
    
    def get_class_prototypes(self) -> np.ndarray:
        """Get the class prototype hypervectors"""
        return self.class_hvs.copy()
    
    def get_config(self) -> Dict[str, Any]:
        """Get model configuration"""
        return {
            'dimension': self.dimension,
            'num_classes': self.num_classes,
            'encoder_type': self.encoder_type,
            'encoder_params': self.encoder_params,
            'seed': self.seed,
            'is_trained': self.is_trained
        }
    
    def save(self, filepath: str):
        """Save model to file"""
        np.savez(
            filepath,
            class_hvs=self.class_hvs,
            class_counts=self.class_counts,
            config=self.get_config()
        )
    
    @classmethod
    def load(cls, filepath: str) -> 'HDCModel':
        """Load model from file"""
        data = np.load(filepath, allow_pickle=True)
        config = data['config'].item()
        
        model = cls(
            dimension=config['dimension'],
            num_classes=config['num_classes'],
            encoder_type=config['encoder_type'],
            encoder_params=config['encoder_params'],
            seed=config['seed']
        )
        model.class_hvs = data['class_hvs']
        model.class_counts = data['class_counts']
        model.is_trained = config['is_trained']
        
        return model


class OnlineHDCModel(HDCModel):
    """
    Online learning variant of HDC Model
    Supports incremental updates without full retraining
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_buffer = {c: [] for c in range(self.num_classes)}
        self.buffer_size = 100
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray):
        """
        Incrementally update the model with new samples
        
        Args:
            X: New samples
            y: Labels for new samples
        """
        if self.encoder is None:
            self._init_encoder(X.shape[1] if X.ndim > 1 else X.shape[0])
        
        encoded_X = self.encode(X)
        
        for i in range(len(y)):
            label = y[i]
            hv = encoded_X[i]
            
            # Update class prototype incrementally
            self.class_hvs[label] += hv
            self.class_counts[label] += 1
            
            # Store in buffer for potential retraining
            self.sample_buffer[label].append(hv)
            if len(self.sample_buffer[label]) > self.buffer_size:
                self.sample_buffer[label].pop(0)
        
        # Re-normalize
        for c in range(self.num_classes):
            if self.class_counts[c] > 0:
                norm = np.linalg.norm(self.class_hvs[c])
                if norm > 0:
                    self.class_hvs[c] = self.class_hvs[c] / norm * self.dimension
        
        self.is_trained = True
    
    def retrain_from_buffer(self):
        """Retrain model using buffered samples"""
        all_hvs = []
        all_labels = []
        
        for c in range(self.num_classes):
            for hv in self.sample_buffer[c]:
                all_hvs.append(hv)
                all_labels.append(c)
        
        if len(all_hvs) == 0:
            return
        
        all_hvs = np.array(all_hvs)
        all_labels = np.array(all_labels)
        
        # Reset and retrain
        self.class_hvs = np.zeros((self.num_classes, self.dimension), dtype=np.float32)
        self.class_counts = np.zeros(self.num_classes, dtype=np.int32)
        
        for i in range(len(all_labels)):
            label = all_labels[i]
            self.class_hvs[label] += all_hvs[i]
            self.class_counts[label] += 1
        
        for c in range(self.num_classes):
            if self.class_counts[c] > 0:
                self.class_hvs[c] = np.sign(self.class_hvs[c])
                self.class_hvs[c][self.class_hvs[c] == 0] = 1
