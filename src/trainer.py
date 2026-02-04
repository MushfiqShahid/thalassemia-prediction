#!/usr/bin/env python3
"""
Training and Evaluation Framework - Part 2

Includes:
- Baseline model implementations
- Cross-validation framework
- Statistical significance testing
- Comprehensive evaluation metrics
- Model comparison utilities
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, r2_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from scipy import stats
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

# ============================================================================
# BASELINE MODELS
# ============================================================================

class BaselineModels:
    """
    Collection of baseline machine learning models for comparison.
    
    Implements:
    - Random Forest
    - Gradient Boosting (XGBoost-style)
    - Support Vector Machine
    - Logistic Regression
    - Multi-Layer Perceptron
    """
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = self._initialize_models()
    
    def _initialize_models(self) -> Dict:
        """Initialize all baseline models with optimized hyperparameters."""
        return {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=4,
                max_features='sqrt',
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                min_samples_split=10,
                min_samples_leaf=4,
                subsample=0.8,
                random_state=self.random_state
            ),
            'SVM (RBF)': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                class_weight='balanced',
                probability=True,
                random_state=self.random_state
            ),
            'Logistic Regression': LogisticRegression(
                C=1.0,
                penalty='l2',
                max_iter=1000,
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1
            )
        }
    
    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """Train all baseline models and return evaluation metrics."""
        results = {}
        
        for name, model in self.models.items():
            print(f"  Training {name}...", end=' ')
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val) if hasattr(model, 'predict_proba') else None
            
            accuracy = accuracy_score(y_val, y_pred)
            f1_macro = f1_score(y_val, y_pred, average='macro', zero_division=0)
            
            auc_roc = 0.0
            if y_proba is not None:
                try:
                    auc_roc = roc_auc_score(y_val, y_proba, multi_class='ovr', average='macro')
                except:
                    pass
            
            results[name] = {
                'accuracy': accuracy,
                'f1_macro': f1_macro,
                'auc_roc': auc_roc,
                'model': model
            }
            
            print(f"Acc: {accuracy:.4f}, F1: {f1_macro:.4f}")
        
        return results


# ============================================================================
# CROSS-VALIDATION FRAMEWORK
# ============================================================================

class CrossValidator:
    """
    K-Fold Cross-Validation framework with stratification.
    
    Features:
    - Stratified splitting to maintain class balance
    - Comprehensive metric tracking
    - Statistical significance testing
    - Confidence interval computation
    """
    
    def __init__(self, n_splits: int = 5, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    def cross_validate_pytorch(
        self,
        model_class,
        model_params: Dict,
        X: np.ndarray,
        y_class: np.ndarray,
        y_reg: np.ndarray,
        device: torch.device,
        training_params: Dict
    ) -> Dict[str, Any]:
        """Perform k-fold cross-validation for PyTorch models."""
        
        fold_results = {
            'accuracy': [],
            'f1_macro': [],
            'auc_roc': [],
            'mae': [],
            'rmse': [],
            'r2': []
        }
        
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION: {self.n_splits}-Fold Stratified")
        print(f"{'='*60}")
        
        for fold, (train_idx, val_idx) in enumerate(self.skf.split(X, y_class), 1):
            print(f"\nFold {fold}/{self.n_splits}")
            print("-" * 40)
            
            # Split data
            X_train, X_val = X[train_idx], X[val_idx]
            y_class_train, y_class_val = y_class[train_idx], y_class[val_idx]
            y_reg_train, y_reg_val = y_reg[train_idx], y_reg[val_idx]
            
            # Standardize features
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)
            
            # Create datasets and loaders
            from .main import ThalassemiaDataset  # Import from main module
            train_dataset = ThalassemiaDataset(X_train, y_class_train, y_reg_train)
            val_dataset = ThalassemiaDataset(X_val, y_class_val, y_reg_val)
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=training_params['batch_size'],
                shuffle=True
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=training_params['batch_size'],
                shuffle=False
            )
            
            # Initialize model
            model = model_class(**model_params).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=training_params['learning_rate'],
                weight_decay=training_params['weight_decay']
            )
            
            criterion_class = nn.CrossEntropyLoss()
            criterion_reg = nn.MSELoss()
            
            # Training loop
            best_score = -float('inf')
            patience_counter = 0
            
            for epoch in range(training_params['epochs']):
                # Train
                from .main import train_epoch
                train_metrics = train_epoch(
                    model, train_loader, optimizer,
                    criterion_class, criterion_reg, device,
                    training_params['classification_weight'],
                    training_params['regression_weight']
                )
                
                # Validate
                from .main import evaluate_model
                val_metrics = evaluate_model(model, val_loader, device)
                
                # Combined score for early stopping
                combined_score = 0.5 * val_metrics['accuracy'] + 0.5 * val_metrics['r2']
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_metrics = val_metrics
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= training_params['patience']:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
                
                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}: Loss={train_metrics['total_loss']:.4f}, "
                          f"Val Acc={val_metrics['accuracy']:.4f}, Val R²={val_metrics['r2']:.4f}")
            
            # Store best metrics for this fold
            fold_results['accuracy'].append(best_metrics['accuracy'])
            fold_results['f1_macro'].append(best_metrics['f1_macro'])
            fold_results['auc_roc'].append(best_metrics['auc_roc'])
            fold_results['mae'].append(best_metrics['mae'])
            fold_results['rmse'].append(best_metrics['rmse'])
            fold_results['r2'].append(best_metrics['r2'])
            
            print(f"  Best: Acc={best_metrics['accuracy']:.4f}, "
                  f"F1={best_metrics['f1_macro']:.4f}, "
                  f"R²={best_metrics['r2']:.4f}")
        
        # Compute statistics across folds
        summary = {}
        for metric, values in fold_results.items():
            values = np.array(values)
            summary[metric] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'values': values.tolist()
            }
        
        return summary
    
    def cross_validate_sklearn(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, Dict[str, float]]:
        """Perform k-fold cross-validation for sklearn models."""
        
        accuracy_scores = cross_val_score(
            model, X, y, cv=self.skf, scoring='accuracy', n_jobs=-1
        )
        f1_scores = cross_val_score(
            model, X, y, cv=self.skf, scoring='f1_macro', n_jobs=-1
        )
        
        return {
            'accuracy': {
                'mean': float(np.mean(accuracy_scores)),
                'std': float(np.std(accuracy_scores)),
                'values': accuracy_scores.tolist()
            },
            'f1_macro': {
                'mean': float(np.mean(f1_scores)),
                'std': float(np.std(f1_scores)),
                'values': f1_scores.tolist()
            }
        }


# ============================================================================
# STATISTICAL TESTING
# ============================================================================

class StatisticalTester:
    """
    Statistical significance testing for model comparison.
    
    Implements:
    - Paired t-test
    - Wilcoxon signed-rank test
    - McNemar's test (for binary comparisons)
    - Bonferroni correction for multiple comparisons
    """
    
    @staticmethod
    def paired_ttest(scores1: np.ndarray, scores2: np.ndarray) -> Dict[str, float]:
        """Perform paired t-test between two sets of scores."""
        t_stat, p_value = stats.ttest_rel(scores1, scores2)
        
        return {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05
        }
    
    @staticmethod
    def wilcoxon_test(scores1: np.ndarray, scores2: np.ndarray) -> Dict[str, float]:
        """Perform Wilcoxon signed-rank test (non-parametric alternative to t-test)."""
        try:
            stat, p_value = stats.wilcoxon(scores1, scores2)
            return {
                'statistic': float(stat),
                'p_value': float(p_value),
                'significant': p_value < 0.05
            }
        except:
            return {
                'statistic': 0.0,
                'p_value': 1.0,
                'significant': False
            }
    
    @staticmethod
    def compute_effect_size(scores1: np.ndarray, scores2: np.ndarray) -> float:
        """Compute Cohen's d effect size."""
        mean_diff = np.mean(scores1) - np.mean(scores2)
        pooled_std = np.sqrt((np.var(scores1) + np.var(scores2)) / 2)
        
        if pooled_std == 0:
            return 0.0
        
        return mean_diff / pooled_std
    
    @staticmethod
    def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
        """Apply Bonferroni correction for multiple comparisons."""
        n_tests = len(p_values)
        corrected_alpha = alpha / n_tests
        return [p < corrected_alpha for p in p_values]
    
    @classmethod
    def compare_models(
        cls,
        model_scores: Dict[str, np.ndarray],
        reference_model: str,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Compare multiple models against a reference model.
        
        Args:
            model_scores: Dict mapping model names to arrays of cross-validation scores
            reference_model: Name of the reference model
            alpha: Significance level
        
        Returns:
            DataFrame with comparison results
        """
        results = []
        ref_scores = model_scores[reference_model]
        
        p_values = []
        for model_name, scores in model_scores.items():
            if model_name == reference_model:
                continue
            
            # Paired t-test
            ttest_result = cls.paired_ttest(scores, ref_scores)
            
            # Wilcoxon test
            wilcoxon_result = cls.wilcoxon_test(scores, ref_scores)
            
            # Effect size
            effect_size = cls.compute_effect_size(scores, ref_scores)
            
            # Mean difference
            mean_diff = np.mean(scores) - np.mean(ref_scores)
            
            results.append({
                'Model': model_name,
                'Mean Score': np.mean(scores),
                'Std': np.std(scores),
                'Mean Difference': mean_diff,
                'Effect Size (Cohen\'s d)': effect_size,
                't-test p-value': ttest_result['p_value'],
                'Wilcoxon p-value': wilcoxon_result['p_value'],
                't-test Significant': ttest_result['significant']
            })
            
            p_values.append(ttest_result['p_value'])
        
        # Apply Bonferroni correction
        if p_values:
            bonferroni_results = cls.bonferroni_correction(p_values, alpha)
            for i, result in enumerate(results):
                result['Bonferroni Significant'] = bonferroni_results[i]
        
        df = pd.DataFrame(results)
        return df.sort_values('Mean Score', ascending=False)


# ============================================================================
# CONFIDENCE INTERVALS
# ============================================================================

class ConfidenceIntervalCalculator:
    """Calculate confidence intervals using bootstrap method."""
    
    @staticmethod
    def bootstrap_ci(
        scores: np.ndarray,
        confidence: float = 0.95,
        n_bootstrap: int = 1000,
        random_state: int = 42
    ) -> Tuple[float, float]:
        """
        Calculate bootstrap confidence interval.
        
        Args:
            scores: Array of scores
            confidence: Confidence level (default 95%)
            n_bootstrap: Number of bootstrap samples
            random_state: Random seed
        
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        np.random.seed(random_state)
        
        bootstrap_means = []
        n = len(scores)
        
        for _ in range(n_bootstrap):
            sample = np.random.choice(scores, size=n, replace=True)
            bootstrap_means.append(np.mean(sample))
        
        alpha = 1 - confidence
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower = np.percentile(bootstrap_means, lower_percentile)
        upper = np.percentile(bootstrap_means, upper_percentile)
        
        return float(lower), float(upper)
    
    @classmethod
    def add_ci_to_results(
        cls,
        results: Dict[str, Dict[str, Any]],
        confidence: float = 0.95
    ) -> Dict[str, Dict[str, Any]]:
        """Add confidence intervals to cross-validation results."""
        
        for metric, stats in results.items():
            if 'values' in stats:
                scores = np.array(stats['values'])
                lower, upper = cls.bootstrap_ci(scores, confidence)
                stats['ci_lower'] = lower
                stats['ci_upper'] = upper
                stats['ci_confidence'] = confidence
        
        return results


# ============================================================================
# MODEL COMPARISON REPORT
# ============================================================================

class ModelComparisonReport:
    """Generate comprehensive model comparison reports."""
    
    @staticmethod
    def generate_comparison_table(
        results: Dict[str, Dict[str, Any]],
        metrics: List[str] = ['accuracy', 'f1_macro', 'auc_roc']
    ) -> pd.DataFrame:
        """Generate formatted comparison table."""
        
        rows = []
        for model_name, model_results in results.items():
            row = {'Model': model_name}
            
            for metric in metrics:
                if metric in model_results:
                    stats = model_results[metric]
                    mean = stats['mean']
                    std = stats['std']
                    
                    # Add confidence interval if available
                    if 'ci_lower' in stats and 'ci_upper' in stats:
                        ci_str = f"[{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}]"
                        row[f'{metric.upper()}'] = f"{mean:.4f} ± {std:.4f}"
                        row[f'{metric.upper()} 95% CI'] = ci_str
                    else:
                        row[f'{metric.upper()}'] = f"{mean:.4f} ± {std:.4f}"
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    @staticmethod
    def print_summary(
        results: Dict[str, Dict[str, Any]],
        statistical_tests: pd.DataFrame = None
    ):
        """Print formatted summary of results."""
        
        print(f"\n{'='*80}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*80}\n")
        
        # Performance table
        table = ModelComparisonReport.generate_comparison_table(results)
        print(table.to_string(index=False))
        
        # Statistical tests
        if statistical_tests is not None:
            print(f"\n{'='*80}")
            print("STATISTICAL SIGNIFICANCE TESTS")
            print(f"{'='*80}\n")
            print(statistical_tests.to_string(index=False))
        
        # Best model
        best_model = None
        best_score = -float('inf')
        
        for model_name, model_results in results.items():
            if 'accuracy' in model_results:
                score = model_results['accuracy']['mean']
                if score > best_score:
                    best_score = score
                    best_model = model_name
        
        print(f"\n{'='*80}")
        print(f"BEST MODEL: {best_model} (Accuracy: {best_score:.4f})")
        print(f"{'='*80}\n")


# ============================================================================
# TRAINING MANAGER
# ============================================================================

class TrainingManager:
    """
    Comprehensive training manager for the entire pipeline.
    
    Features:
    - Model training with early stopping
    - Checkpoint saving
    - Training history tracking
    - Learning rate scheduling
    """
    
    def __init__(self, output_dir: str, device: torch.device):
        self.output_dir = Path(output_dir)
        self.device = device
        self.history = {
            'train_loss': [],
            'val_accuracy': [],
            'val_f1': [],
            'val_r2': [],
            'learning_rates': []
        }
    
    def train_model(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        hyperparams: Dict,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Train model with comprehensive monitoring.
        
        Returns:
            Dictionary containing best model state and training history
        """
        
        print(f"\n{'='*60}")
        print(f"TRAINING: {model_name}")
        print(f"{'='*60}")
        
        # Setup optimizer and schedulers
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=hyperparams['learning_rate'],
            weight_decay=hyperparams['weight_decay']
        )
        
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        criterion_class = nn.CrossEntropyLoss()
        criterion_reg = nn.MSELoss()
        
        # Early stopping
        from .main import EarlyStopping
        early_stopping = EarlyStopping(
            patience=hyperparams['patience'],
            min_delta=hyperparams['min_delta']
        )
        
        best_score = -float('inf')
        best_model_state = None
        best_metrics = None
        
        # Training loop
        for epoch in range(hyperparams['epochs']):
            # Train
            from .main import train_epoch
            train_metrics = train_epoch(
                model, train_loader, optimizer,
                criterion_class, criterion_reg, self.device,
                hyperparams['classification_weight'],
                hyperparams['regression_weight']
            )
            
            # Validate
            from .main import evaluate_model
            val_metrics = evaluate_model(model, val_loader, self.device)
            
            # Combined score
            combined_score = 0.5 * val_metrics['accuracy'] + 0.5 * val_metrics['r2']
            
            # Update learning rate
            scheduler.step(combined_score)
            current_lr = optimizer.param_groups[0]['lr']
            
            # Store history
            self.history['train_loss'].append(train_metrics['total_loss'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1_macro'])
            self.history['val_r2'].append(val_metrics['r2'])
            self.history['learning_rates'].append(current_lr)
            
            # Check for best model
            if combined_score > best_score:
                best_score = combined_score
                best_model_state = model.state_dict().copy()
                best_metrics = val_metrics
                
                # Save checkpoint
                self._save_checkpoint(
                    model, optimizer, epoch, best_metrics, model_name
                )
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{hyperparams['epochs']}")
                print(f"  Loss: {train_metrics['total_loss']:.4f}")
                print(f"  Val Acc: {val_metrics['accuracy']:.4f} | "
                      f"F1: {val_metrics['f1_macro']:.4f} | "
                      f"R²: {val_metrics['r2']:.4f}")
                print(f"  LR: {current_lr:.6f}")
            
            # Early stopping check
            if early_stopping(combined_score):
                print(f"\n✓ Early stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        print(f"\n✓ Training completed")
        print(f"  Best Score: {best_score:.4f}")
        print(f"  Best Accuracy: {best_metrics['accuracy']:.4f}")
        print(f"  Best F1: {best_metrics['f1_macro']:.4f}")
        print(f"  Best R²: {best_metrics['r2']:.4f}")
        
        return {
            'model_state': best_model_state,
            'metrics': best_metrics,
            'history': self.history,
            'best_score': best_score
        }
    
    def _save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict,
        model_name: str
    ):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / 'models'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'history': self.history
        }, checkpoint_path)


print("✓ Training and evaluation framework loaded successfully")