"""
HDC Ensemble for MNIST - Main Execution Script

Demonstrates ensemble HDC classification with:
- Multiple random seeds
- Different patch sizes
- Different encoders
- Majority vote and soft voting decision
"""

import numpy as np
import time
from typing import Dict, Any

# Import our modules
from mnist_loader import load_mnist, create_subset, split_train_val
from hdc_model import HDCModel
from hdc_ensemble import HDCEnsemble, AdaptiveHDCEnsemble


def run_single_model_baseline(X_train, y_train, X_test, y_test, config: Dict[str, Any]):
    """Train and evaluate a single HDC model"""
    print("\n" + "="*60)
    print("SINGLE MODEL BASELINE")
    print("="*60)
    
    model = HDCModel(
        dimension=config['dimension'],
        num_classes=10,
        encoder_type=config['encoder_type'],
        encoder_params=config.get('encoder_params', {'input_size': 784}),
        seed=config['seed']
    )
    
    start_time = time.time()
    history = model.train(
        X_train, y_train,
        epochs=config['epochs'],
        verbose=True
    )
    train_time = time.time() - start_time
    
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"\nSingle Model Results:")
    print(f"  Encoder: {config['encoder_type']}")
    print(f"  Training time: {train_time:.2f}s")
    print(f"  Train accuracy: {train_accuracy:.4f}")
    print(f"  Test accuracy: {test_accuracy:.4f}")
    
    return test_accuracy


def run_diverse_encoder_ensemble(X_train, y_train, X_test, y_test, config: Dict[str, Any]):
    """Train ensemble with different encoders"""
    print("\n" + "="*60)
    print("DIVERSE ENCODER ENSEMBLE")
    print("="*60)
    
    ensemble = HDCEnsemble(num_classes=10, voting_method='soft')
    
    # Create ensemble with different encoders
    encoder_types = ['random', 'level', 'sparse', 'ngram']
    seeds = [42, 1042, 2042, 3042]
    
    print(f"\nCreating {len(encoder_types)} models with different encoders...")
    
    for enc_type, seed in zip(encoder_types, seeds):
        model = HDCModel(
            dimension=config['dimension'],
            num_classes=10,
            encoder_type=enc_type,
            encoder_params={'input_size': 784},
            seed=seed
        )
        ensemble.add_model(model)
    
    # Train all models
    start_time = time.time()
    history = ensemble.train(
        X_train, y_train,
        epochs=config['epochs'],
        verbose=True
    )
    train_time = time.time() - start_time
    
    # Evaluate with different voting methods
    print(f"\nEnsemble Results (train time: {train_time:.2f}s):")
    print("-" * 40)
    
    results = ensemble.evaluate_all_methods(X_test, y_test)
    for method, accuracy in results.items():
        print(f"  {method.capitalize():12s}: {accuracy:.4f}")
    
    # Diversity metrics
    diversity = ensemble.get_diversity_metrics(X_test, y_test)
    print(f"\nDiversity Metrics:")
    print(f"  Agreement rate: {diversity['agreement_rate']:.4f}")
    print(f"  Average disagreement: {diversity['average_disagreement']:.4f}")
    
    return results['soft']


def run_random_seed_ensemble(X_train, y_train, X_test, y_test, config: Dict[str, Any]):
    """Train ensemble with different random seeds (same encoder)"""
    print("\n" + "="*60)
    print("RANDOM SEED ENSEMBLE")
    print("="*60)
    
    ensemble = HDCEnsemble(num_classes=10, voting_method='soft')
    
    # Create ensemble with different seeds
    n_models = config.get('n_models', 5)
    seeds = [42 + i * 1000 for i in range(n_models)]
    
    print(f"\nCreating {n_models} models with different seeds...")
    
    for seed in seeds:
        model = HDCModel(
            dimension=config['dimension'],
            num_classes=10,
            encoder_type='random',
            encoder_params={'input_size': 784},
            seed=seed
        )
        ensemble.add_model(model)
    
    # Train all models
    start_time = time.time()
    history = ensemble.train(
        X_train, y_train,
        epochs=config['epochs'],
        verbose=True
    )
    train_time = time.time() - start_time
    
    # Evaluate
    print(f"\nEnsemble Results (train time: {train_time:.2f}s):")
    print("-" * 40)
    
    results = ensemble.evaluate_all_methods(X_test, y_test)
    for method, accuracy in results.items():
        print(f"  {method.capitalize():12s}: {accuracy:.4f}")
    
    return results['soft']


def run_basic_hdc_ensemble(X_train, y_train, X_test, y_test, config: Dict[str, Any]):
    """Train ensemble using basic HDC implementation with random encoding only"""
    print("\n" + "="*60)
    print("BASIC HDC ENSEMBLE")
    print("="*60)
    
    ensemble = HDCEnsemble(num_classes=10, voting_method='soft')
    
    # Basic HDC uses simple random projection encoding
    # Create ensemble with different seeds and dimensions for diversity
    n_models = config.get('n_models', 5)
    seeds = [42 + i * 1000 for i in range(n_models)]
    dimensions = [5000, 8000, 10000, 12000, 15000][:n_models]
    
    print(f"\nCreating {n_models} basic HDC models:")
    print("  - Simple random projection encoding")
    print("  - Varying dimensions for diversity")
    
    for seed, dim in zip(seeds, dimensions):
        model = HDCModel(
            dimension=dim,
            num_classes=10,
            encoder_type='random',  # Basic random projection
            encoder_params={'input_size': 784},
            seed=seed
        )
        ensemble.add_model(model)
        print(f"    Model: seed={seed}, dim={dim}")
    
    # Train all models
    start_time = time.time()
    history = ensemble.train(
        X_train, y_train,
        epochs=config['epochs'],
        verbose=True
    )
    train_time = time.time() - start_time
    
    # Evaluate
    print(f"\nBasic HDC Ensemble Results (train time: {train_time:.2f}s):")
    print("-" * 40)
    
    results = ensemble.evaluate_all_methods(X_test, y_test)
    for method, accuracy in results.items():
        print(f"  {method.capitalize():12s}: {accuracy:.4f}")
    
    # Diversity metrics
    diversity = ensemble.get_diversity_metrics(X_test, y_test)
    print(f"\nDiversity Metrics:")
    print(f"  Agreement rate: {diversity['agreement_rate']:.4f}")
    print(f"  Average disagreement: {diversity['average_disagreement']:.4f}")
    
    return results['soft']


def run_patch_size_ensemble(X_train, y_train, X_test, y_test, config: Dict[str, Any]):
    """Train ensemble with different patch sizes"""
    print("\n" + "="*60)
    print("PATCH SIZE ENSEMBLE")
    print("="*60)
    
    ensemble = HDCEnsemble(num_classes=10, voting_method='soft')
    
    # Different patch sizes for 28x28 MNIST images
    patch_sizes = [4, 7, 14]
    strides = [2, 3, 7]
    
    print(f"\nCreating models with patch sizes: {patch_sizes}")
    
    for i, (ps, stride) in enumerate(zip(patch_sizes, strides)):
        model = HDCModel(
            dimension=config['dimension'],
            num_classes=10,
            encoder_type='patch',
            encoder_params={
                'image_size': (28, 28),
                'patch_size': ps,
                'stride': stride
            },
            seed=42 + i * 1000
        )
        ensemble.add_model(model)
    
    # Train all models
    start_time = time.time()
    history = ensemble.train(
        X_train, y_train,
        epochs=config['epochs'],
        verbose=True
    )
    train_time = time.time() - start_time
    
    # Evaluate
    print(f"\nEnsemble Results (train time: {train_time:.2f}s):")
    print("-" * 40)
    
    results = ensemble.evaluate_all_methods(X_test, y_test)
    for method, accuracy in results.items():
        print(f"  {method.capitalize():12s}: {accuracy:.4f}")
    
    return results['soft']


def run_full_ensemble(X_train, y_train, X_test, y_test, config: Dict[str, Any]):
    """Train the full ensemble combining all strategies"""
    print("\n" + "="*60)
    print("FULL COMBINED ENSEMBLE")
    print("="*60)
    
    ensemble = AdaptiveHDCEnsemble(num_classes=10, voting_method='soft')
    
    # Split training data for calibration
    X_tr, y_tr, X_val, y_val = split_train_val(X_train, y_train, val_ratio=0.1)
    
    print("\nCreating diverse ensemble with:")
    print("  - Multiple random seeds")
    print("  - Multiple encoders")
    print("  - Multiple patch sizes")
    
    # Add models with different random seeds (Random encoder)
    for seed in [42, 1042, 2042]:
        model = HDCModel(
            dimension=config['dimension'],
            num_classes=10,
            encoder_type='random',
            encoder_params={'input_size': 784},
            seed=seed
        )
        ensemble.add_model(model)
    
    # Add models with different encoders
    for enc_type, seed in [('level', 100), ('sparse', 200), ('ngram', 300)]:
        model = HDCModel(
            dimension=config['dimension'],
            num_classes=10,
            encoder_type=enc_type,
            encoder_params={'input_size': 784},
            seed=seed
        )
        ensemble.add_model(model)
    
    # Add patch-based models
    for ps, stride, seed in [(4, 2, 400), (7, 3, 500), (14, 7, 600)]:
        model = HDCModel(
            dimension=config['dimension'],
            num_classes=10,
            encoder_type='patch',
            encoder_params={
                'image_size': (28, 28),
                'patch_size': ps,
                'stride': stride
            },
            seed=seed
        )
        ensemble.add_model(model)
    
    print(f"\nTotal models in ensemble: {len(ensemble.models)}")
    
    # Train all models
    start_time = time.time()
    history = ensemble.train(
        X_tr, y_tr,
        epochs=config['epochs'],
        verbose=True
    )
    train_time = time.time() - start_time
    
    # Calibrate weights using validation set
    print("\nCalibrating model weights on validation set...")
    val_scores, weights = ensemble.calibrate_weights(X_val, y_val)
    print("Validation scores:", [f"{s:.4f}" for s in val_scores])
    print("Calibrated weights:", [f"{w:.4f}" for w in weights])
    
    # Evaluate on test set
    print(f"\nEnsemble Results (train time: {train_time:.2f}s):")
    print("-" * 40)
    
    results = ensemble.evaluate_all_methods(X_test, y_test)
    for method, accuracy in results.items():
        print(f"  {method.capitalize():12s}: {accuracy:.4f}")
    
    # Get diversity metrics
    diversity = ensemble.get_diversity_metrics(X_test, y_test)
    print(f"\nDiversity Metrics:")
    print(f"  Agreement rate: {diversity['agreement_rate']:.4f}")
    print(f"  Average disagreement: {diversity['average_disagreement']:.4f}")
    print(f"  Double fault rate: {diversity['average_double_fault']:.4f}")
    
    return results


def main():
    """Main execution function"""
    print("="*60)
    print(" HDC ENSEMBLE FOR MNIST")
    print("="*60)
    
    # Configuration
    config = {
        'dimension': 10000,      # Hypervector dimensionality
        'epochs': 5,             # Training epochs per model
        'n_models': 5,           # Number of models in seed ensemble
        'encoder_type': 'random', # Default encoder for single model
        'encoder_params': {'input_size': 784},
        'seed': 42,
        'n_train_samples': None,  # Use all training samples (set to int for subset)
        'n_test_samples': None    # Use all test samples
    }
    
    # Load MNIST data
    print("\nLoading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_mnist()
    
    # Optionally use subset for faster testing
    if config['n_train_samples']:
        X_train, y_train = create_subset(X_train, y_train, config['n_train_samples'])
        print(f"Using {config['n_train_samples']} training samples")
    if config['n_test_samples']:
        X_test, y_test = create_subset(X_test, y_test, config['n_test_samples'])
        print(f"Using {config['n_test_samples']} test samples")
    
    results_summary = {}
    
    # 1. Single model baseline
    baseline_acc = run_single_model_baseline(X_train, y_train, X_test, y_test, config)
    results_summary['single_model'] = baseline_acc
    
    # 2. Basic HDC ensemble (simple random projection with varying dimensions)
    basic_acc = run_basic_hdc_ensemble(X_train, y_train, X_test, y_test, config)
    results_summary['basic_hdc_ensemble'] = basic_acc
    
    # # 3. Different random seeds ensemble
    # seed_acc = run_random_seed_ensemble(X_train, y_train, X_test, y_test, config)
    # results_summary['seed_ensemble'] = seed_acc
    
    # # 4. Different encoders ensemble
    # encoder_acc = run_diverse_encoder_ensemble(X_train, y_train, X_test, y_test, config)
    # results_summary['encoder_ensemble'] = encoder_acc
    
    # # 5. Different patch sizes ensemble
    # patch_acc = run_patch_size_ensemble(X_train, y_train, X_test, y_test, config)
    # results_summary['patch_ensemble'] = patch_acc
    
    # 6. Full combined ensemble
    full_results = run_full_ensemble(X_train, y_train, X_test, y_test, config)
    results_summary['full_ensemble'] = full_results
    
    # Final Summary
    print("\n" + "="*60)
    print(" FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"\nSingle Model Baseline:   {results_summary['single_model']:.4f}")
    print(f"Basic HDC Ensemble:      {results_summary['basic_hdc_ensemble']:.4f}")
    # print(f"Seed Ensemble:           {results_summary['seed_ensemble']:.4f}")
    # print(f"Encoder Ensemble:        {results_summary['encoder_ensemble']:.4f}")
    # print(f"Patch Ensemble:          {results_summary['patch_ensemble']:.4f}")
    print(f"\nFull Ensemble Methods:")
    for method, acc in results_summary['full_ensemble'].items():
        print(f"  {method.capitalize():12s}: {acc:.4f}")
    
    # Find best individual ensemble type
    individual_ensembles = {
        'basic_hdc': results_summary['basic_hdc_ensemble'],
        'seed': results_summary['seed_ensemble'],
        'encoder': results_summary['encoder_ensemble'],
        'patch': results_summary['patch_ensemble'],
    }
    best_individual = max(individual_ensembles.items(), key=lambda x: x[1])
    best_method = max(results_summary['full_ensemble'].items(), key=lambda x: x[1])
    
    print(f"\nBest individual ensemble: {best_individual[0]} ({best_individual[1]:.4f})")
    print(f"Best full ensemble method: {best_method[0]} ({best_method[1]:.4f})")
    
    improvement = best_method[1] - results_summary['single_model']
    print(f"Improvement over single model: +{improvement:.4f} ({improvement/results_summary['single_model']*100:.1f}%)")
    
    # Compare basic HDC vs other methods
    basic_vs_single = results_summary['basic_hdc_ensemble'] - results_summary['single_model']
    print(f"\nBasic HDC Ensemble vs Single Model: {'+' if basic_vs_single >= 0 else ''}{basic_vs_single:.4f}")


if __name__ == '__main__':
    main()
