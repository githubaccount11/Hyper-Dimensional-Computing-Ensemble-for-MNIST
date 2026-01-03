"""
HDC Ensemble Manager
Implements ensemble learning with multiple HDC models
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from hdc_model import HDCModel


class HDCEnsemble:
    """
    Ensemble of HDC Models
    
    Combines multiple HDC models trained with:
    - Different random seeds
    - Different encoders
    - Different hyperparameters
    
    Decision strategies:
    - Majority voting
    - Weighted voting
    - Soft voting (probability averaging)
    - Bundled decision (combine class prototypes)
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        voting_method: str = 'soft',
        weights: Optional[List[float]] = None
    ):
        """
        Initialize HDC Ensemble
        
        Args:
            num_classes: Number of classes
            voting_method: 'majority', 'weighted', 'soft', or 'bundled'
            weights: Optional weights for each model (used in weighted voting)
        """
        self.num_classes = num_classes
        self.voting_method = voting_method
        self.weights = weights
        self.models: List[HDCModel] = []
        self.model_configs: List[Dict[str, Any]] = []
        self.model_accuracies: List[float] = []
        
    def add_model(self, model: HDCModel, config: Optional[Dict[str, Any]] = None):
        """
        Add a model to the ensemble
        
        Args:
            model: HDC model to add
            config: Configuration used to create the model
        """
        self.models.append(model)
        self.model_configs.append(config or model.get_config())
        
    def create_diverse_ensemble(
        self,
        input_size: int,
        dimension: int = 10000,
        num_models: int = 5,
        seeds: Optional[List[int]] = None,
        encoder_types: Optional[List[str]] = None,
        encoder_params_list: Optional[List[Dict[str, Any]]] = None
    ):
        """
        Create an ensemble of diverse models
        
        Args:
            input_size: Size of input features
            dimension: Hypervector dimension
            num_models: Number of models to create
            seeds: List of random seeds (one per model)
            encoder_types: List of encoder types
            encoder_params_list: List of encoder parameters
        """
        # Default seeds with good diversity
        if seeds is None:
            seeds = [42 + i * 1000 for i in range(num_models)]
        
        # Default encoder types - cycle through available types
        available_encoders = ['random', 'level', 'sparse', 'ngram']
        if encoder_types is None:
            encoder_types = [available_encoders[i % len(available_encoders)] 
                           for i in range(num_models)]
        
        # Extend lists if needed
        while len(seeds) < num_models:
            seeds.append(seeds[-1] + 1000)
        while len(encoder_types) < num_models:
            encoder_types.append(encoder_types[0])
        
        # Default encoder params - provide input_size
        if encoder_params_list is None:
            encoder_params_list = [{'input_size': input_size} for _ in range(num_models)]
        while len(encoder_params_list) < num_models:
            encoder_params_list.append({'input_size': input_size})
        
        # Create models
        for i in range(num_models):
            params = encoder_params_list[i].copy()
            if 'input_size' not in params and encoder_types[i] != 'patch':
                params['input_size'] = input_size
            
            model = HDCModel(
                dimension=dimension,
                num_classes=self.num_classes,
                encoder_type=encoder_types[i],
                encoder_params=params,
                seed=seeds[i]
            )
            
            config = {
                'dimension': dimension,
                'encoder_type': encoder_types[i],
                'encoder_params': params,
                'seed': seeds[i]
            }
            
            self.add_model(model, config)
    
    def create_patch_ensemble(
        self,
        image_size: Tuple[int, int] = (28, 28),
        dimension: int = 10000,
        patch_sizes: List[int] = [4, 7, 14],
        strides: Optional[List[int]] = None,
        base_seed: int = 42
    ):
        """
        Create an ensemble using different patch sizes
        
        Args:
            image_size: Size of input images
            dimension: Hypervector dimension
            patch_sizes: Different patch sizes to use
            strides: Stride for each patch size (defaults to patch_size)
            base_seed: Base random seed
        """
        if strides is None:
            strides = [ps // 2 for ps in patch_sizes]  # 50% overlap
        
        for i, (ps, stride) in enumerate(zip(patch_sizes, strides)):
            model = HDCModel(
                dimension=dimension,
                num_classes=self.num_classes,
                encoder_type='patch',
                encoder_params={
                    'image_size': image_size,
                    'patch_size': ps,
                    'stride': stride
                },
                seed=base_seed + i * 1000
            )
            
            config = {
                'dimension': dimension,
                'encoder_type': 'patch',
                'patch_size': ps,
                'stride': stride,
                'seed': base_seed + i * 1000
            }
            
            self.add_model(model, config)
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 5,
        learning_rate: float = 1.0,
        parallel: bool = False,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Train all models in the ensemble
        
        Args:
            X: Training data
            y: Training labels
            epochs: Number of training epochs per model
            learning_rate: Learning rate for retraining
            parallel: Whether to train models in parallel
            verbose: Whether to print progress
            
        Returns:
            Training history for all models
        """
        histories = []
        self.model_accuracies = []
        
        def train_single_model(idx, model):
            if verbose:
                print(f"\nTraining model {idx + 1}/{len(self.models)}")
                print(f"  Encoder: {model.encoder_type}")
                print(f"  Seed: {model.seed}")
            
            history = model.train(
                X, y,
                epochs=epochs,
                learning_rate=learning_rate,
                verbose=verbose
            )
            return idx, history
        
        if parallel:
            with ThreadPoolExecutor() as executor:
                futures = [
                    executor.submit(train_single_model, i, model)
                    for i, model in enumerate(self.models)
                ]
                
                for future in as_completed(futures):
                    idx, history = future.result()
                    histories.append((idx, history))
            
            # Sort by index
            histories.sort(key=lambda x: x[0])
            histories = [h for _, h in histories]
        else:
            for i, model in enumerate(self.models):
                _, history = train_single_model(i, model)
                histories.append(history)
        
        # Store final accuracies
        for history in histories:
            self.model_accuracies.append(history['accuracy'][-1])
        
        # Update weights based on accuracy if using weighted voting
        if self.voting_method == 'weighted' and self.weights is None:
            self.weights = self.model_accuracies
        
        if verbose:
            print(f"\nAll models trained!")
            print(f"Individual accuracies: {[f'{acc:.4f}' for acc in self.model_accuracies]}")
        
        return {
            'model_histories': histories,
            'model_accuracies': self.model_accuracies
        }
    
    def predict_majority_vote(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using majority voting
        
        Args:
            X: Input data
            
        Returns:
            Predicted labels
        """
        n_samples = X.shape[0]
        votes = np.zeros((n_samples, self.num_classes), dtype=np.int32)
        
        for model in self.models:
            predictions = model.predict(X)
            for i, pred in enumerate(predictions):
                votes[i, pred] += 1
        
        return np.argmax(votes, axis=1)
    
    def predict_weighted_vote(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using weighted voting
        
        Args:
            X: Input data
            
        Returns:
            Predicted labels
        """
        if self.weights is None:
            weights = np.ones(len(self.models))
        else:
            weights = np.array(self.weights)
        
        n_samples = X.shape[0]
        votes = np.zeros((n_samples, self.num_classes), dtype=np.float32)
        
        for model, weight in zip(self.models, weights):
            predictions = model.predict(X)
            for i, pred in enumerate(predictions):
                votes[i, pred] += weight
        
        return np.argmax(votes, axis=1)
    
    def predict_soft_vote(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using soft voting (probability averaging)
        
        Args:
            X: Input data
            
        Returns:
            Predicted labels
        """
        n_samples = X.shape[0]
        avg_probs = np.zeros((n_samples, self.num_classes), dtype=np.float32)
        
        if self.weights is None:
            weights = np.ones(len(self.models))
        else:
            weights = np.array(self.weights)
        weights = weights / np.sum(weights)  # Normalize
        
        for model, weight in zip(self.models, weights):
            probs = model.predict_proba(X)
            avg_probs += weight * probs
        
        return np.argmax(avg_probs, axis=1)
    
    def predict_bundled(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using bundled class prototypes from all models
        
        This creates a meta-hypervector by bundling prototypes
        across all ensemble members.
        
        Args:
            X: Input data
            
        Returns:
            Predicted labels
        """
        # Bundle class prototypes across models
        bundled_prototypes = np.zeros(
            (self.num_classes, self.models[0].dimension),
            dtype=np.float32
        )
        
        for model in self.models:
            bundled_prototypes += model.get_class_prototypes()
        
        # Normalize bundled prototypes
        for c in range(self.num_classes):
            norm = np.linalg.norm(bundled_prototypes[c])
            if norm > 0:
                bundled_prototypes[c] = bundled_prototypes[c] / norm
        
        # Use first model's encoder for consistency
        # (could also average encodings from all models)
        encoded_X = self.models[0].encode(X)
        
        # Compute similarities and predict
        n_samples = encoded_X.shape[0]
        predictions = np.zeros(n_samples, dtype=np.int32)
        
        for i in range(n_samples):
            similarities = []
            for c in range(self.num_classes):
                hv = encoded_X[i].astype(np.float32)
                class_hv = bundled_prototypes[c]
                sim = np.dot(hv, class_hv) / (np.linalg.norm(hv) * np.linalg.norm(class_hv) + 1e-10)
                similarities.append(sim)
            predictions[i] = np.argmax(similarities)
        
        return predictions
    
    def predict(self, X: np.ndarray, method: Optional[str] = None) -> np.ndarray:
        """
        Predict using the specified or default voting method
        
        Args:
            X: Input data
            method: Voting method override
            
        Returns:
            Predicted labels
        """
        method = method or self.voting_method
        
        if method == 'majority':
            return self.predict_majority_vote(X)
        elif method == 'weighted':
            return self.predict_weighted_vote(X)
        elif method == 'soft':
            return self.predict_soft_vote(X)
        elif method == 'bundled':
            return self.predict_bundled(X)
        else:
            raise ValueError(f"Unknown voting method: {method}")
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Input data
            
        Returns:
            Class probabilities
        """
        n_samples = X.shape[0]
        avg_probs = np.zeros((n_samples, self.num_classes), dtype=np.float32)
        
        if self.weights is None:
            weights = np.ones(len(self.models))
        else:
            weights = np.array(self.weights)
        weights = weights / np.sum(weights)
        
        for model, weight in zip(self.models, weights):
            probs = model.predict_proba(X)
            avg_probs += weight * probs
        
        return avg_probs
    
    def score(self, X: np.ndarray, y: np.ndarray, method: Optional[str] = None) -> float:
        """
        Calculate accuracy on given data
        
        Args:
            X: Input data
            y: True labels
            method: Voting method override
            
        Returns:
            Accuracy score
        """
        predictions = self.predict(X, method)
        return float(np.mean(predictions == y))
    
    def evaluate_all_methods(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate all voting methods
        
        Args:
            X: Input data
            y: True labels
            
        Returns:
            Dictionary of method -> accuracy
        """
        results = {}
        methods = ['majority', 'weighted', 'soft', 'bundled']
        
        for method in methods:
            try:
                accuracy = self.score(X, y, method)
                results[method] = accuracy
            except Exception as e:
                results[method] = f"Error: {str(e)}"
        
        return results
    
    def get_individual_predictions(self, X: np.ndarray) -> np.ndarray:
        """
        Get predictions from each individual model
        
        Args:
            X: Input data
            
        Returns:
            Array of shape (num_models, n_samples)
        """
        predictions = []
        for model in self.models:
            predictions.append(model.predict(X))
        return np.array(predictions)
    
    def get_agreement_rate(self, X: np.ndarray) -> float:
        """
        Calculate the rate of agreement among models
        
        Args:
            X: Input data
            
        Returns:
            Agreement rate (0-1)
        """
        predictions = self.get_individual_predictions(X)
        n_samples = predictions.shape[1]
        
        agreements = 0
        for i in range(n_samples):
            sample_preds = predictions[:, i]
            # Check if all predictions agree
            if len(set(sample_preds)) == 1:
                agreements += 1
        
        return agreements / n_samples
    
    def get_diversity_metrics(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Calculate diversity metrics for the ensemble
        
        Args:
            X: Input data
            y: True labels
            
        Returns:
            Dictionary with diversity metrics
        """
        predictions = self.get_individual_predictions(X)
        n_models = len(self.models)
        n_samples = len(y)
        
        # Calculate pairwise disagreement
        disagreements = []
        for i in range(n_models):
            for j in range(i + 1, n_models):
                disagreement = np.mean(predictions[i] != predictions[j])
                disagreements.append(disagreement)
        
        # Double fault measure (both wrong)
        correct = predictions == y
        double_faults = []
        for i in range(n_models):
            for j in range(i + 1, n_models):
                both_wrong = np.mean(~correct[i] & ~correct[j])
                double_faults.append(both_wrong)
        
        return {
            'average_disagreement': np.mean(disagreements) if disagreements else 0,
            'max_disagreement': np.max(disagreements) if disagreements else 0,
            'min_disagreement': np.min(disagreements) if disagreements else 0,
            'average_double_fault': np.mean(double_faults) if double_faults else 0,
            'agreement_rate': self.get_agreement_rate(X)
        }
    
    def get_config(self) -> Dict[str, Any]:
        """Get ensemble configuration"""
        return {
            'num_classes': self.num_classes,
            'voting_method': self.voting_method,
            'num_models': len(self.models),
            'model_configs': self.model_configs,
            'model_accuracies': self.model_accuracies
        }


class AdaptiveHDCEnsemble(HDCEnsemble):
    """
    Adaptive ensemble that adjusts weights based on performance
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.validation_scores = []
    
    def calibrate_weights(self, X_val: np.ndarray, y_val: np.ndarray):
        """
        Calibrate model weights using validation data
        
        Args:
            X_val: Validation data
            y_val: Validation labels
        """
        self.validation_scores = []
        
        for model in self.models:
            score = model.score(X_val, y_val)
            self.validation_scores.append(score)
        
        # Convert scores to weights (higher score = higher weight)
        scores = np.array(self.validation_scores)
        
        # Use softmax-style weighting
        exp_scores = np.exp(10 * (scores - np.mean(scores)))
        self.weights = exp_scores / np.sum(exp_scores)
        self.weights = list(self.weights)
        
        return self.validation_scores, self.weights
    
    def prune_models(self, threshold: float = 0.5):
        """
        Remove models with accuracy below threshold
        
        Args:
            threshold: Minimum accuracy threshold
        """
        keep_indices = []
        
        for i, score in enumerate(self.validation_scores):
            if score >= threshold:
                keep_indices.append(i)
        
        if len(keep_indices) < 1:
            # Keep at least the best model
            keep_indices = [np.argmax(self.validation_scores)]
        
        self.models = [self.models[i] for i in keep_indices]
        self.model_configs = [self.model_configs[i] for i in keep_indices]
        self.model_accuracies = [self.model_accuracies[i] for i in keep_indices]
        self.validation_scores = [self.validation_scores[i] for i in keep_indices]
        
        if self.weights:
            self.weights = [self.weights[i] for i in keep_indices]
            # Re-normalize weights
            total = sum(self.weights)
            self.weights = [w / total for w in self.weights]


class StackedHDCEnsemble(HDCEnsemble):
    """
    Stacked ensemble with meta-learner
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.meta_model: Optional[HDCModel] = None
    
    def train_meta_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        dimension: int = 5000,
        epochs: int = 5
    ):
        """
        Train a meta-model on base model predictions
        
        Args:
            X_train: Training data
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels
            dimension: Meta-model hypervector dimension
            epochs: Training epochs for meta-model
        """
        # Get predictions from base models as meta-features
        train_meta_features = self._create_meta_features(X_train)
        val_meta_features = self._create_meta_features(X_val)
        
        # Create and train meta-model
        self.meta_model = HDCModel(
            dimension=dimension,
            num_classes=self.num_classes,
            encoder_type='random',
            encoder_params={'input_size': train_meta_features.shape[1]},
            seed=999
        )
        
        self.meta_model.train(
            train_meta_features, y_train,
            epochs=epochs,
            verbose=True
        )
        
        # Evaluate on validation
        val_accuracy = self.meta_model.score(val_meta_features, y_val)
        print(f"Meta-model validation accuracy: {val_accuracy:.4f}")
        
        return val_accuracy
    
    def _create_meta_features(self, X: np.ndarray) -> np.ndarray:
        """Create meta-features from base model predictions"""
        meta_features = []
        
        for model in self.models:
            probs = model.predict_proba(X)
            meta_features.append(probs)
        
        # Concatenate all probability predictions
        return np.concatenate(meta_features, axis=1)
    
    def predict_stacked(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using stacked ensemble
        
        Args:
            X: Input data
            
        Returns:
            Predicted labels
        """
        if self.meta_model is None:
            raise RuntimeError("Meta-model not trained. Call train_meta_model first.")
        
        meta_features = self._create_meta_features(X)
        return self.meta_model.predict(meta_features)
    
    def score_stacked(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate stacked ensemble accuracy"""
        predictions = self.predict_stacked(X)
        return float(np.mean(predictions == y))
