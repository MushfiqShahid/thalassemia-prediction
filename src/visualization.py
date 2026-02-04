#!/usr/bin/env python3
"""
Visualization and Analysis Module - Part 3

Includes:
- Publication-quality figures
- Feature importance analysis
- Model interpretation (SHAP)
- ROC curves and calibration plots
- Confusion matrices
- Training history visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
from pathlib import Path
from sklearn.metrics import roc_curve, auc, confusion_matrix, precision_recall_curve
from sklearn.calibration import calibration_curve
import torch
import torch.nn as nn

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.2)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

# Color palette for severity classes
SEVERITY_COLORS = {
    0: '#2ecc71',  # Normal - Green
    1: '#f39c12',  # Mild - Orange
    2: '#e74c3c'   # Severe - Red
}

SEVERITY_LABELS = {0: "Normal", 1: "Mild", 2: "Severe"}


# ============================================================================
# CONFUSION MATRIX VISUALIZATION
# ============================================================================

class ConfusionMatrixPlotter:
    """Create publication-quality confusion matrices."""
    
    @staticmethod
    def plot_confusion_matrix(
        cm: np.ndarray,
        labels: List[str],
        normalize: bool = True,
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None
    ):
        """
        Plot confusion matrix with percentages.
        
        Args:
            cm: Confusion matrix
            labels: Class labels
            normalize: Whether to normalize by row (true labels)
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if normalize:
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_display = cm_norm
            fmt = '.2%'
        else:
            cm_display = cm
            fmt = 'd'
        
        # Create heatmap
        sns.heatmap(
            cm_display,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'},
            ax=ax,
            square=True,
            linewidths=1,
            linecolor='gray'
        )
        
        # Add counts as text if normalized
        if normalize:
            for i in range(len(labels)):
                for j in range(len(labels)):
                    text = ax.text(
                        j + 0.5, i + 0.7,
                        f'n={cm[i, j]}',
                        ha="center", va="center",
                        color="gray", fontsize=8
                    )
        
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_xlabel('Predicted Label', fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_multi_model_confusion_matrices(
        results: Dict[str, Dict],
        labels: List[str],
        save_dir: str
    ):
        """Plot confusion matrices for multiple models side by side."""
        
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, model_results) in enumerate(results.items()):
            cm = model_results['metrics']['confusion_matrix']
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(
                cm_norm,
                annot=True,
                fmt='.2%',
                cmap='Blues',
                xticklabels=labels,
                yticklabels=labels,
                ax=axes[idx],
                square=True,
                cbar=True,
                linewidths=1
            )
            
            axes[idx].set_title(model_name, fontweight='bold')
            axes[idx].set_ylabel('True Label' if idx == 0 else '')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        save_path = Path(save_dir) / 'multi_model_confusion_matrices.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()


# ============================================================================
# ROC CURVES
# ============================================================================

class ROCCurvePlotter:
    """Create ROC curves for multi-class classification."""
    
    @staticmethod
    def plot_multiclass_roc(
        y_true: np.ndarray,
        y_probs: np.ndarray,
        class_names: Dict[int, str],
        title: str = "ROC Curves - One-vs-Rest",
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curves for each class vs rest.
        
        Args:
            y_true: True labels
            y_probs: Predicted probabilities (n_samples x n_classes)
            class_names: Mapping of class indices to names
            title: Plot title
            save_path: Path to save figure
        """
        n_classes = y_probs.shape[1]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Compute ROC curve and AUC for each class
        for i in range(n_classes):
            y_true_binary = (y_true == i).astype(int)
            y_score = y_probs[:, i]
            
            fpr, tpr, _ = roc_curve(y_true_binary, y_score)
            roc_auc = auc(fpr, tpr)
            
            color = list(SEVERITY_COLORS.values())[i]
            ax.plot(
                fpr, tpr,
                color=color,
                lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc:.3f})'
            )
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=20)
        ax.legend(loc="lower right", frameon=True, shadow=True)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_model_comparison_roc(
        results: Dict[str, Dict],
        class_idx: int = 2,
        save_path: Optional[str] = None
    ):
        """Compare ROC curves across multiple models for a specific class."""
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for idx, (model_name, model_results) in enumerate(results.items()):
            preds = model_results['metrics']['predictions']
            y_true = preds['class_true']
            y_probs = preds['class_probs']
            
            y_true_binary = (y_true == class_idx).astype(int)
            y_score = y_probs[:, class_idx]
            
            fpr, tpr, _ = roc_curve(y_true_binary, y_score)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(
                fpr, tpr,
                color=colors[idx],
                lw=2,
                label=f'{model_name} (AUC = {roc_auc:.3f})'
            )
        
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.set_title(
            f'ROC Curve Comparison - {SEVERITY_LABELS[class_idx]} Class',
            fontweight='bold',
            pad=20
        )
        ax.legend(loc="lower right", frameon=True, shadow=True)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()


# ============================================================================
# REGRESSION ANALYSIS
# ============================================================================

class RegressionAnalysisPlotter:
    """Visualization for HbF regression predictions."""
    
    @staticmethod
    def plot_prediction_vs_actual(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "HbF Target: Predicted vs Actual",
        save_path: Optional[str] = None
    ):
        """
        Scatter plot of predictions vs actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            save_path: Path to save figure
        """
        from sklearn.metrics import r2_score, mean_absolute_error
        
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.6, s=50, edgecolors='k', linewidths=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # Add metrics text
        textstr = f'R² = {r2:.3f}\nMAE = {mae:.2f}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', bbox=props)
        
        ax.set_xlabel('Actual HbF Target (%)', fontweight='bold')
        ax.set_ylabel('Predicted HbF Target (%)', fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=20)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_residuals(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot residual analysis."""
        
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.6, s=50, edgecolors='k', linewidths=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted HbF Target (%)', fontweight='bold')
        axes[0].set_ylabel('Residuals (%)', fontweight='bold')
        axes[0].set_title('Residual Plot', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Histogram of residuals
        axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Residuals (%)', fontweight='bold')
        axes[1].set_ylabel('Frequency', fontweight='bold')
        axes[1].set_title('Residual Distribution', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()


# ============================================================================
# TRAINING HISTORY
# ============================================================================

class TrainingHistoryPlotter:
    """Visualize training history and convergence."""
    
    @staticmethod
    def plot_training_curves(
        history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ):
        """
        Plot training and validation metrics over epochs.
        
        Args:
            history: Dictionary with training history
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch', fontweight='bold')
        axes[0, 0].set_ylabel('Loss', fontweight='bold')
        axes[0, 0].set_title('Training Loss', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(epochs, history['val_accuracy'], 'g-', label='Validation Accuracy', linewidth=2)
        axes[0, 1].set_xlabel('Epoch', fontweight='bold')
        axes[0, 1].set_ylabel('Accuracy', fontweight='bold')
        axes[0, 1].set_title('Validation Accuracy', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # F1 Score
        axes[1, 0].plot(epochs, history['val_f1'], 'r-', label='Validation F1', linewidth=2)
        axes[1, 0].set_xlabel('Epoch', fontweight='bold')
        axes[1, 0].set_ylabel('F1 Score', fontweight='bold')
        axes[1, 0].set_title('Validation F1 Score', fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # R² Score
        axes[1, 1].plot(epochs, history['val_r2'], 'm-', label='Validation R²', linewidth=2)
        axes[1, 1].set_xlabel('Epoch', fontweight='bold')
        axes[1, 1].set_ylabel('R² Score', fontweight='bold')
        axes[1, 1].set_title('Validation R² Score (HbF)', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_learning_rate_schedule(
        history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ):
        """Plot learning rate schedule."""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(history['learning_rates']) + 1)
        ax.plot(epochs, history['learning_rates'], 'b-', linewidth=2)
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Learning Rate', fontweight='bold')
        ax.set_title('Learning Rate Schedule', fontweight='bold', pad=20)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()


# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================

class FeatureImportancePlotter:
    """Visualize feature importance from various sources."""
    
    @staticmethod
    def plot_feature_importance(
        feature_names: List[str],
        importances: np.ndarray,
        top_n: int = 15,
        title: str = "Feature Importance",
        save_path: Optional[str] = None
    ):
        """
        Plot top N important features.
        
        Args:
            feature_names: List of feature names
            importances: Importance scores
            top_n: Number of top features to show
            title: Plot title
            save_path: Path to save figure
        """
        # Sort features by importance
        indices = np.argsort(importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        bars = ax.barh(range(len(top_features)), top_importances, color=colors, edgecolor='black')
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score', fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top_importances)):
            ax.text(val, i, f' {val:.3f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_feature_importance_comparison(
        feature_names: List[str],
        importance_dict: Dict[str, np.ndarray],
        top_n: int = 15,
        save_path: Optional[str] = None
    ):
        """Compare feature importance across multiple models."""
        
        # Combine and sort by average importance
        avg_importance = np.mean([imp for imp in importance_dict.values()], axis=0)
        indices = np.argsort(avg_importance)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        
        # Prepare data for grouped bar plot
        n_features = len(top_features)
        n_models = len(importance_dict)
        x = np.arange(n_features)
        width = 0.8 / n_models
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, n_models))
        
        for idx, (model_name, importances) in enumerate(importance_dict.items()):
            top_imp = importances[indices]
            offset = (idx - n_models/2) * width + width/2
            ax.barh(x + offset, top_imp, width, label=model_name, color=colors[idx])
        
        ax.set_yticks(x)
        ax.set_yticklabels(top_features)
        ax.invert_yaxis()
        ax.set_xlabel('Importance Score', fontweight='bold')
        ax.set_title('Feature Importance Comparison', fontweight='bold', pad=20)
        ax.legend(loc='lower right', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()


# ============================================================================
# CALIBRATION CURVES
# ============================================================================

class CalibrationPlotter:
    """Plot calibration curves for probability predictions."""
    
    @staticmethod
    def plot_calibration_curve(
        y_true: np.ndarray,
        y_probs: np.ndarray,
        class_idx: int,
        n_bins: int = 10,
        save_path: Optional[str] = None
    ):
        """
        Plot calibration curve for a specific class.
        
        Args:
            y_true: True labels
            y_probs: Predicted probabilities
            class_idx: Class index to plot
            n_bins: Number of bins for calibration
            save_path: Path to save figure
        """
        y_true_binary = (y_true == class_idx).astype(int)
        y_prob = y_probs[:, class_idx]
        
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true_binary, y_prob, n_bins=n_bins, strategy='uniform'
        )
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Plot calibration curve
        ax.plot(mean_predicted_value, fraction_of_positives, 's-', 
                label=f'{SEVERITY_LABELS[class_idx]} Class', linewidth=2, markersize=8)
        
        # Plot perfect calibration
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
        
        ax.set_xlabel('Mean Predicted Probability', fontweight='bold')
        ax.set_ylabel('Fraction of Positives', fontweight='bold')
        ax.set_title(f'Calibration Curve - {SEVERITY_LABELS[class_idx]} Class', 
                     fontweight='bold', pad=20)
        ax.legend(loc='lower right', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")
        
        plt.close()


# ============================================================================
# COMPREHENSIVE FIGURE GENERATOR
# ============================================================================

class FigureGenerator:
    """Generate all publication figures."""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.figures_dir = self.output_dir / 'figures'
        self.figures_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_all_figures(
        self,
        results: Dict[str, Dict],
        feature_names: List[str],
        cv_results: Optional[Dict] = None
    ):
        """Generate complete set of publication figures."""
        
        print(f"\n{'='*60}")
        print("GENERATING PUBLICATION FIGURES")
        print(f"{'='*60}\n")
        
        # Best model results
        best_model_name = max(results.keys(), 
                             key=lambda k: results[k]['metrics']['accuracy'])
        best_results = results[best_model_name]
        metrics = best_results['metrics']
        preds = metrics['predictions']
        
        # 1. Confusion Matrix
        print("1. Confusion matrix...")
        ConfusionMatrixPlotter.plot_confusion_matrix(
            metrics['confusion_matrix'],
            list(SEVERITY_LABELS.values()),
            normalize=True,
            title=f"Confusion Matrix - {best_model_name}",
            save_path=str(self.figures_dir / 'confusion_matrix.png')
        )
        
        # 2. Multi-model confusion matrices
        print("2. Multi-model confusion matrices...")
        ConfusionMatrixPlotter.plot_multi_model_confusion_matrices(
            results,
            list(SEVERITY_LABELS.values()),
            str(self.figures_dir)
        )
        
        # 3. ROC Curves
        print("3. ROC curves...")
        ROCCurvePlotter.plot_multiclass_roc(
            preds['class_true'],
            preds['class_probs'],
            SEVERITY_LABELS,
            title=f"ROC Curves - {best_model_name}",
            save_path=str(self.figures_dir / 'roc_curves.png')
        )
        
        # 4. Model comparison ROC (for Severe class)
        print("4. Model comparison ROC...")
        ROCCurvePlotter.plot_model_comparison_roc(
            results,
            class_idx=2,
            save_path=str(self.figures_dir / 'roc_comparison_severe.png')
        )
        
        # 5. Regression scatter plot
        print("5. Regression analysis...")
        RegressionAnalysisPlotter.plot_prediction_vs_actual(
            preds['reg_true'],
            preds['reg_pred'],
            title=f"HbF Prediction - {best_model_name}",
            save_path=str(self.figures_dir / 'hbf_prediction_scatter.png')
        )
        
        # 6. Residual analysis
        print("6. Residual analysis...")
        RegressionAnalysisPlotter.plot_residuals(
            preds['reg_true'],
            preds['reg_pred'],
            save_path=str(self.figures_dir / 'residual_analysis.png')
        )
        
        # 7. Training history
        if 'history' in best_results:
            print("7. Training history...")
            TrainingHistoryPlotter.plot_training_curves(
                best_results['history'],
                save_path=str(self.figures_dir / 'training_history.png')
            )
            
            TrainingHistoryPlotter.plot_learning_rate_schedule(
                best_results['history'],
                save_path=str(self.figures_dir / 'learning_rate_schedule.png')
            )
        
        # 8. Calibration curves
        print("8. Calibration curves...")
        for class_idx in [0, 1, 2]:
            CalibrationPlotter.plot_calibration_curve(
                preds['class_true'],
                preds['class_probs'],
                class_idx,
                save_path=str(self.figures_dir / f'calibration_class_{class_idx}.png')
            )
        
        print(f"\n✓ All figures saved to: {self.figures_dir}")


print("✓ Visualization module loaded successfully")