#!/usr/bin/env python3
"""
Complete Experimental Pipeline - Part 4

This module orchestrates the entire experimental workflow:
1. Data loading and preprocessing
2. Baseline model training
3. Deep learning model training
4. Cross-validation
5. Statistical testing
6. Figure generation
7. Results compilation

Usage:
    python -m src.experiment_pipeline --data data/data2.csv --output results/
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import from other modules (using relative imports for module execution)
from .main import (
    set_seed, setup_device, create_output_directories,
    ThalassemiaDataProcessor, ThalassemiaDataset,
    MultiTaskTransformer, ImprovedMLP,
    DEFAULT_HYPERPARAMS, FEATURE_COLUMNS, CLASS_TARGET,
    REGRESSION_TARGET, SEVERITY_LABELS
)
from .trainer import (
    BaselineModels, CrossValidator, StatisticalTester,
    ConfidenceIntervalCalculator, ModelComparisonReport,
    TrainingManager
)
from .visualization import FigureGenerator


# ============================================================================
# EXPERIMENT PIPELINE
# ============================================================================

class ExperimentPipeline:
    """
    Complete experimental pipeline for publication-ready results.
    
    Workflow:
    1. Data loading and validation
    2. Feature engineering
    3. Train/validation/test split
    4. Baseline model comparison
    5. Deep learning model training
    6. Cross-validation
    7. Statistical significance testing
    8. Figure generation
    9. Results compilation
    """
    
    def __init__(
        self,
        data_path: str,
        output_dir: str,
        random_seed: int = 42,
        test_size: float = 0.15,
        val_size: float = 0.15,
        use_cross_validation: bool = True,
        n_cv_folds: int = 5
    ):
        self.data_path = data_path
        self.output_dir = output_dir
        self.random_seed = random_seed
        self.test_size = test_size
        self.val_size = val_size
        self.use_cross_validation = use_cross_validation
        self.n_cv_folds = n_cv_folds
        
        # Setup
        set_seed(random_seed)
        self.device = setup_device()
        self.dirs = create_output_directories(output_dir)
        
        # Results storage
        self.results = {}
        self.cv_results = {}
        
        # Initialize components
        self.data_processor = ThalassemiaDataProcessor(
            FEATURE_COLUMNS, CLASS_TARGET, REGRESSION_TARGET
        )
        
        print(f"\n{'='*80}")
        print(f"EXPERIMENT PIPELINE INITIALIZED")
        print(f"{'='*80}")
        print(f"Output directory: {output_dir}")
        print(f"Random seed: {random_seed}")
        print(f"Device: {self.device}")
        print(f"Cross-validation: {use_cross_validation} ({n_cv_folds} folds)")
    
    def load_and_prepare_data(self) -> Dict[str, Any]:
        """Load and prepare dataset with train/val/test splits."""
        
        print(f"\n{'='*60}")
        print("STEP 1: DATA LOADING AND PREPARATION")
        print(f"{'='*60}")
        
        # Load data
        df = self.data_processor.load_and_validate(self.data_path)
        
        # Handle missing values
        df = self.data_processor.handle_missing_values(df)
        
        # Engineer features
        df = self.data_processor.engineer_features(df)
        
        # Compute and print statistics
        stats = self.data_processor.compute_statistics(df)
        self.data_processor.print_statistics()
        
        # Get features
        all_features = self.data_processor.get_all_features()
        X = df[all_features].values
        y_class = df[CLASS_TARGET].values
        y_reg = df[REGRESSION_TARGET].values
        
        # Split data: train + val / test
        X_temp, X_test, y_class_temp, y_class_test, y_reg_temp, y_reg_test = train_test_split(
            X, y_class, y_reg,
            test_size=self.test_size,
            stratify=y_class,
            random_state=self.random_seed
        )
        
        # Split temp into train / val
        val_size_adjusted = self.val_size / (1 - self.test_size)
        X_train, X_val, y_class_train, y_class_val, y_reg_train, y_reg_val = train_test_split(
            X_temp, y_class_temp, y_reg_temp,
            test_size=val_size_adjusted,
            stratify=y_class_temp,
            random_state=self.random_seed
        )
        
        print(f"\n✓ Data split completed:")
        print(f"  Training:   {len(X_train):5d} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"  Validation: {len(X_val):5d} samples ({len(X_val)/len(X)*100:.1f}%)")
        print(f"  Test:       {len(X_test):5d} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        # Standardize features
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        
        # Store for later use
        self.X_full = self.scaler.transform(X)
        self.y_class_full = y_class
        self.y_reg_full = y_reg
        self.feature_names = all_features
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_class_train': y_class_train, 'y_class_val': y_class_val, 'y_class_test': y_class_test,
            'y_reg_train': y_reg_train, 'y_reg_val': y_reg_val, 'y_reg_test': y_reg_test,
            'feature_names': all_features,
            'stats': stats
        }
    
    def train_baseline_models(self, data: Dict) -> Dict[str, Any]:
        """Train and evaluate baseline machine learning models."""
        
        print(f"\n{'='*60}")
        print("STEP 2: BASELINE MODEL COMPARISON")
        print(f"{'='*60}\n")
        
        baseline_models = BaselineModels(random_state=self.random_seed)
        
        # Train on train set, evaluate on validation set
        baseline_results = baseline_models.train_and_evaluate(
            data['X_train'], data['y_class_train'],
            data['X_val'], data['y_class_val']
        )
        
        # Evaluate on test set
        print(f"\n{'='*40}")
        print("Test Set Performance:")
        print(f"{'='*40}")
        
        for name, result in baseline_results.items():
            model = result['model']
            y_pred = model.predict(data['X_test'])
            y_proba = model.predict_proba(data['X_test'])
            
            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
            
            test_acc = accuracy_score(data['y_class_test'], y_pred)
            test_f1 = f1_score(data['y_class_test'], y_pred, average='macro', zero_division=0)
            test_auc = roc_auc_score(data['y_class_test'], y_proba, multi_class='ovr', average='macro')
            
            baseline_results[name]['test_accuracy'] = test_acc
            baseline_results[name]['test_f1_macro'] = test_f1
            baseline_results[name]['test_auc_roc'] = test_auc
            
            print(f"{name:25s}: Acc={test_acc:.4f}, F1={test_f1:.4f}, AUC={test_auc:.4f}")
        
        return baseline_results
    
    def train_deep_learning_models(self, data: Dict) -> Dict[str, Any]:
        """Train deep learning models (Transformer and MLP)."""
        
        print(f"\n{'='*60}")
        print("STEP 3: DEEP LEARNING MODEL TRAINING")
        print(f"{'='*60}")
        
        # Create data loaders
        train_dataset = ThalassemiaDataset(
            data['X_train'], data['y_class_train'], data['y_reg_train']
        )
        val_dataset = ThalassemiaDataset(
            data['X_val'], data['y_class_val'], data['y_reg_val']
        )
        test_dataset = ThalassemiaDataset(
            data['X_test'], data['y_class_test'], data['y_reg_test']
        )
        
        from torch.utils.data import DataLoader
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=DEFAULT_HYPERPARAMS['batch_size'],
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=DEFAULT_HYPERPARAMS['batch_size'],
            shuffle=False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=DEFAULT_HYPERPARAMS['batch_size'],
            shuffle=False
        )
        
        training_manager = TrainingManager(self.output_dir, self.device)
        dl_results = {}
        
        # 1. Train Multi-Task Transformer
        print(f"\n{'='*60}")
        print("Training Multi-Task Transformer...")
        print(f"{'='*60}")
        
        transformer_model = MultiTaskTransformer(
            input_dim=len(self.feature_names),
            embed_dim=DEFAULT_HYPERPARAMS['embed_dim'],
            num_layers=DEFAULT_HYPERPARAMS['num_layers'],
            num_heads=DEFAULT_HYPERPARAMS['num_heads'],
            hidden_dim=DEFAULT_HYPERPARAMS['hidden_dim'],
            dropout=DEFAULT_HYPERPARAMS['dropout']
        ).to(self.device)
        
        transformer_results = training_manager.train_model(
            transformer_model,
            train_loader,
            val_loader,
            DEFAULT_HYPERPARAMS,
            model_name="transformer"
        )
        
        # Evaluate on test set
        from .main import evaluate_model
        test_metrics = evaluate_model(transformer_model, test_loader, self.device)
        transformer_results['test_metrics'] = test_metrics
        
        print(f"\n✓ Transformer Test Performance:")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  F1 Score: {test_metrics['f1_macro']:.4f}")
        print(f"  AUC-ROC:  {test_metrics['auc_roc']:.4f}")
        print(f"  R² Score: {test_metrics['r2']:.4f}")
        
        dl_results['Multi-Task Transformer'] = {
            'model': transformer_model,
            'metrics': test_metrics,
            'history': transformer_results['history']
        }
        
        # 2. Train Improved MLP
        print(f"\n{'='*60}")
        print("Training Improved MLP...")
        print(f"{'='*60}")
        
        mlp_model = ImprovedMLP(
            input_dim=len(self.feature_names),
            hidden_dims=[256, 128, 64],
            dropout=DEFAULT_HYPERPARAMS['dropout']
        ).to(self.device)
        
        # Reset training manager history
        training_manager.history = {
            'train_loss': [], 'val_accuracy': [], 'val_f1': [], 
            'val_r2': [], 'learning_rates': []
        }
        
        mlp_results = training_manager.train_model(
            mlp_model,
            train_loader,
            val_loader,
            DEFAULT_HYPERPARAMS,
            model_name="mlp"
        )
        
        # Evaluate on test set
        test_metrics_mlp = evaluate_model(mlp_model, test_loader, self.device)
        mlp_results['test_metrics'] = test_metrics_mlp
        
        print(f"\n✓ MLP Test Performance:")
        print(f"  Accuracy: {test_metrics_mlp['accuracy']:.4f}")
        print(f"  F1 Score: {test_metrics_mlp['f1_macro']:.4f}")
        print(f"  AUC-ROC:  {test_metrics_mlp['auc_roc']:.4f}")
        print(f"  R² Score: {test_metrics_mlp['r2']:.4f}")
        
        dl_results['Improved MLP'] = {
            'model': mlp_model,
            'metrics': test_metrics_mlp,
            'history': mlp_results['history']
        }
        
        return dl_results
    
    def perform_cross_validation(self, data: Dict) -> Dict[str, Any]:
        """Perform k-fold cross-validation on best models."""
        
        if not self.use_cross_validation:
            print("\n⊘ Cross-validation skipped")
            return {}
        
        print(f"\n{'='*60}")
        print("STEP 4: CROSS-VALIDATION")
        print(f"{'='*60}")
        
        cv = CrossValidator(n_splits=self.n_cv_folds, random_state=self.random_seed)
        
        # Cross-validate Transformer
        print("\n" + "="*60)
        print("Cross-validating Multi-Task Transformer...")
        print("="*60)
        
        transformer_cv = cv.cross_validate_pytorch(
            MultiTaskTransformer,
            {
                'input_dim': len(self.feature_names),
                'embed_dim': DEFAULT_HYPERPARAMS['embed_dim'],
                'num_layers': DEFAULT_HYPERPARAMS['num_layers'],
                'num_heads': DEFAULT_HYPERPARAMS['num_heads'],
                'hidden_dim': DEFAULT_HYPERPARAMS['hidden_dim'],
                'dropout': DEFAULT_HYPERPARAMS['dropout']
            },
            self.X_full,
            self.y_class_full,
            self.y_reg_full,
            self.device,
            DEFAULT_HYPERPARAMS
        )
        
        # Add confidence intervals
        transformer_cv = ConfidenceIntervalCalculator.add_ci_to_results(transformer_cv)
        
        cv_results = {
            'Multi-Task Transformer': transformer_cv
        }
        
        # Cross-validate sklearn baselines
        print("\n" + "="*60)
        print("Cross-validating baseline models...")
        print("="*60)
        
        from sklearn.ensemble import RandomForestClassifier
        rf_model = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=self.random_seed, n_jobs=-1
        )
        rf_cv = cv.cross_validate_sklearn(rf_model, self.X_full, self.y_class_full)
        cv_results['Random Forest'] = rf_cv
        
        return cv_results
    
    def statistical_testing(self) -> pd.DataFrame:
        """Perform statistical significance testing."""
        
        print(f"\n{'='*60}")
        print("STEP 5: STATISTICAL SIGNIFICANCE TESTING")
        print(f"{'='*60}")
        
        if not self.cv_results:
            print("⊘ No cross-validation results available")
            return None
        
        # Extract accuracy scores for comparison
        model_scores = {}
        for model_name, cv_result in self.cv_results.items():
            if 'accuracy' in cv_result:
                model_scores[model_name] = np.array(cv_result['accuracy']['values'])
        
        if len(model_scores) < 2:
            print("⊘ Need at least 2 models for comparison")
            return None
        
        # Compare against best baseline
        baseline_models = [m for m in model_scores.keys() if 'Transformer' not in m and 'MLP' not in m]
        if baseline_models:
            reference_model = max(baseline_models, key=lambda m: np.mean(model_scores[m]))
        else:
            reference_model = list(model_scores.keys())[0]
        
        print(f"\nReference model: {reference_model}")
        
        comparison_df = StatisticalTester.compare_models(
            model_scores,
            reference_model=reference_model,
            alpha=0.05
        )
        
        print("\n" + "="*80)
        print(comparison_df.to_string(index=False))
        print("="*80)
        
        return comparison_df
    
    def generate_figures(self):
        """Generate all publication figures."""
        
        print(f"\n{'='*60}")
        print("STEP 6: FIGURE GENERATION")
        print(f"{'='*60}")
        
        figure_generator = FigureGenerator(self.output_dir)
        figure_generator.generate_all_figures(
            self.results,
            self.feature_names,
            self.cv_results
        )
    
    def compile_results(self, statistical_tests: Optional[pd.DataFrame] = None):
        """Compile and save all results."""
        
        print(f"\n{'='*60}")
        print("STEP 7: COMPILING RESULTS")
        print(f"{'='*60}")
        
        # Performance summary
        performance_summary = []
        for model_name, result in self.results.items():
            metrics = result['metrics']
            performance_summary.append({
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision_macro']:.4f}",
                'Recall': f"{metrics['recall_macro']:.4f}",
                'F1 Score': f"{metrics['f1_macro']:.4f}",
                'AUC-ROC': f"{metrics['auc_roc']:.4f}",
                'Cohen Kappa': f"{metrics['cohen_kappa']:.4f}",
                'MAE (HbF)': f"{metrics['mae']:.2f}",
                'RMSE (HbF)': f"{metrics['rmse']:.2f}",
                'R² (HbF)': f"{metrics['r2']:.4f}"
            })
        
        perf_df = pd.DataFrame(performance_summary)
        
        # Save to CSV
        results_dir = self.dirs['results']
        perf_df.to_csv(results_dir / 'model_performance.csv', index=False)
        
        # Print summary
        print("\n" + "="*80)
        print("MODEL PERFORMANCE SUMMARY")
        print("="*80)
        print(perf_df.to_string(index=False))
        
        # Cross-validation results
        if self.cv_results:
            print("\n" + "="*80)
            print("CROSS-VALIDATION RESULTS")
            print("="*80)
            
            cv_summary = ModelComparisonReport.generate_comparison_table(
                self.cv_results,
                metrics=['accuracy', 'f1_macro']
            )
            print(cv_summary.to_string(index=False))
            cv_summary.to_csv(results_dir / 'cv_results.csv', index=False)
        
        # Statistical tests
        if statistical_tests is not None:
            statistical_tests.to_csv(results_dir / 'statistical_tests.csv', index=False)
        
        # Save complete results as JSON
        results_json = {
            'experiment_info': {
                'timestamp': datetime.now().isoformat(),
                'data_path': self.data_path,
                'random_seed': self.random_seed,
                'test_size': self.test_size,
                'val_size': self.val_size
            },
            'performance': performance_summary,
            'cross_validation': {
                model: {k: v for k, v in cv_result.items() if k != 'values'}
                for model, cv_result in self.cv_results.items()
            } if self.cv_results else {}
        }
        
        with open(results_dir / 'complete_results.json', 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"\n✓ Results saved to: {results_dir}")
    
    def run_complete_pipeline(self):
        """Execute the complete experimental pipeline."""
        
        start_time = datetime.now()
        
        print(f"\n{'#'*80}")
        print(f"#{'':^78}#")
        print(f"#{'BETA-THALASSEMIA PREDICTION - COMPLETE PIPELINE':^78}#")
        print(f"#{'':^78}#")
        print(f"{'#'*80}\n")
        
        try:
            # Step 1: Data preparation
            data = self.load_and_prepare_data()
            
            # Step 2: Baseline models
            baseline_results = self.train_baseline_models(data)
            
            # Step 3: Deep learning models
            dl_results = self.train_deep_learning_models(data)
            
            # Combine results
            self.results = {**dl_results}
            
            # Step 4: Cross-validation
            self.cv_results = self.perform_cross_validation(data)
            
            # Step 5: Statistical testing
            statistical_tests = self.statistical_testing()
            
            # Step 6: Generate figures
            self.generate_figures()
            
            # Step 7: Compile results
            self.compile_results(statistical_tests)
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            print(f"\n{'#'*80}")
            print(f"#{'':^78}#")
            print(f"#{'PIPELINE COMPLETED SUCCESSFULLY':^78}#")
            print(f"#{'':^78}#")
            print(f"{'#'*80}")
            print(f"\nTotal execution time: {duration:.1f} seconds ({duration/60:.1f} minutes)")
            print(f"Results saved to: {self.output_dir}")
            
        except Exception as e:
            print(f"\n{'!'*80}")
            print(f"ERROR: Pipeline failed with exception:")
            print(f"{'!'*80}")
            print(f"{type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Complete experimental pipeline for Beta-Thalassemia prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Path to dataset CSV file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.15,
        help='Test set proportion'
    )
    
    parser.add_argument(
        '--val-size',
        type=float,
        default=0.15,
        help='Validation set proportion'
    )
    
    parser.add_argument(
        '--cv-folds',
        type=int,
        default=5,
        help='Number of cross-validation folds'
    )
    
    parser.add_argument(
        '--no-cv',
        action='store_true',
        help='Skip cross-validation (faster but less rigorous)'
    )
    
    args = parser.parse_args()
    
    # Create and run pipeline
    pipeline = ExperimentPipeline(
        data_path=args.data,
        output_dir=args.output,
        random_seed=args.seed,
        test_size=args.test_size,
        val_size=args.val_size,
        use_cross_validation=not args.no_cv,
        n_cv_folds=args.cv_folds
    )
    
    pipeline.run_complete_pipeline()


if __name__ == '__main__':
    main()


print("✓ Experiment pipeline ready")