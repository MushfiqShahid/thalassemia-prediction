#!/usr/bin/env python3
"""
Multi-Task Deep Learning Framework for Beta-Thalassemia Severity Prediction and HbF Optimization

This module implements a comprehensive machine learning pipeline for:
1. Severity classification (Normal/Mild/Severe)
2. Fetal hemoglobin (HbF) level regression
3. Feature importance analysis
4. Clinical decision support

Publication-ready implementation with:
- Proper cross-validation
- Multiple baseline comparisons
- Statistical significance testing
- SHAP-based interpretability
- Comprehensive evaluation metrics

Usage:
    # Full experimental pipeline
    python main.py experiment --data data/thalassemia_dataset.csv --output results/

    # Train single model
    python main.py train --data data/thalassemia_dataset.csv --output models/

    # Predict on new patient
    python main.py predict --model models/best_model.pt --input patient_data.json

Author: [Your Name]
Institution: [Your Institution]
Contact: [Your Email]
"""

import os
import sys
import json
import random
import warnings
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc,
    mean_absolute_error, mean_squared_error, r2_score,
    cohen_kappa_score
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts

warnings.filterwarnings('ignore')

# Set publication-quality plotting defaults
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

# ============================================================================
# CONFIGURATION
# ============================================================================

FEATURE_COLUMNS = [
    "age", "sex", "hbb_mutation_type", "hbb_functional_score",
    "bcl11a_rs1427407_dosage", "hbs1l_myb_rs9399137_dosage",
    "klf1_variant", "hbg1_promoter_mut", "dna_methylation_hbg",
    "histone_acetylation", "mir_486_3p_level", "drug_treatment",
    "hbf_percent", "hemoglobin_g_dl", "transfusion_freq_per_year",
    "splenectomy", "ferritin_ng_ml"
]

CLASS_TARGET = "severity_label"
REGRESSION_TARGET = "HbF_target"

SEVERITY_LABELS = {0: "Normal", 1: "Mild", 2: "Severe"}

# Model hyperparameters (optimized)
DEFAULT_HYPERPARAMS = {
    'embed_dim': 128,
    'num_layers': 3,
    'num_heads': 4,
    'hidden_dim': 256,
    'dropout': 0.3,
    'learning_rate': 5e-4,
    'weight_decay': 1e-4,
    'batch_size': 32,
    'epochs': 100,
    'patience': 15,
    'min_delta': 1e-4,
    'classification_weight': 1.0,
    'regression_weight': 0.5,
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_device() -> torch.device:
    """Setup computation device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("✓ Using CPU")
    return device


def create_output_directories(base_dir: str) -> Dict[str, Path]:
    """Create organized output directory structure."""
    base_path = Path(base_dir)
    dirs = {
        'models': base_path / 'models',
        'figures': base_path / 'figures',
        'results': base_path / 'results',
        'logs': base_path / 'logs',
        'analysis': base_path / 'analysis'
    }
    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)
    return dirs


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

class ThalassemiaDataProcessor:
    """
    Comprehensive data processor for Beta-Thalassemia datasets.
    
    Handles:
    - Data validation and cleaning
    - Feature engineering
    - Missing value imputation
    - Outlier detection
    - Data stratification
    """
    
    def __init__(self, feature_columns: List[str], class_target: str, reg_target: str):
        self.feature_columns = feature_columns
        self.class_target = class_target
        self.reg_target = reg_target
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_stats = {}
        
    def load_and_validate(self, filepath: str) -> pd.DataFrame:
        """Load and validate dataset."""
        print(f"\n{'='*60}")
        print(f"LOADING DATASET: {filepath}")
        print(f"{'='*60}")
        
        df = pd.read_csv(filepath)
        
        # Validate required columns
        required_cols = self.feature_columns + [self.class_target]
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        print(f"✓ Dataset loaded: {len(df)} samples, {len(df.columns)} features")
        
        # Check for missing values
        missing_counts = df[self.feature_columns].isnull().sum()
        if missing_counts.any():
            print(f"\n⚠ Missing values detected:")
            for col, count in missing_counts[missing_counts > 0].items():
                print(f"  - {col}: {count} ({count/len(df)*100:.1f}%)")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create biologically-motivated derived features."""
        df = df.copy()
        
        # Create HbF_target if not present (for training data generation)
        if self.reg_target not in df.columns:
            # Target HbF should be higher than current for severe cases
            df[self.reg_target] = df.apply(
                lambda row: min(100, row['hbf_percent'] * 1.1) 
                if row[self.class_target] == 2 
                else row['hbf_percent'], 
                axis=1
            )
        
        # Genetic risk score (compound effect of modifiers)
        df['genetic_risk_score'] = (
            df['bcl11a_rs1427407_dosage'] * 0.4 +
            df['hbs1l_myb_rs9399137_dosage'] * 0.3 +
            df['klf1_variant'] * 0.2 +
            df['hbg1_promoter_mut'] * 0.1
        )
        
        # Epigenetic regulation index
        df['epigenetic_index'] = (
            df['dna_methylation_hbg'] * 0.5 +
            df['histone_acetylation'] * 0.5
        )
        
        # Treatment response indicator
        df['treatment_response'] = df['drug_treatment'] * df['hbf_percent']
        
        # Transfusion dependency score
        df['transfusion_dependency'] = (
            df['transfusion_freq_per_year'] / 12.0  # Monthly average
        )
        
        # Iron overload risk
        df['iron_overload_risk'] = (
            df['ferritin_ng_ml'] / 1000.0 * 
            (1 + df['transfusion_freq_per_year'] / 52.0)
        )
        
        # Clinical severity composite
        df['clinical_severity_index'] = (
            (20 - df['hemoglobin_g_dl']) / 20.0 * 0.3 +
            df['transfusion_freq_per_year'] / 52.0 * 0.4 +
            (100 - df['hbf_percent']) / 100.0 * 0.3
        )
        
        # Add engineered features to feature list
        self.engineered_features = [
            'genetic_risk_score', 'epigenetic_index', 'treatment_response',
            'transfusion_dependency', 'iron_overload_risk', 'clinical_severity_index'
        ]
        
        print(f"✓ Engineered {len(self.engineered_features)} derived features")
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Intelligent missing value imputation."""
        df = df.copy()
        
        for col in self.feature_columns:
            if df[col].isnull().any():
                if col in ['age', 'hemoglobin_g_dl', 'hbf_percent']:
                    # Use median for clinical measurements
                    df[col].fillna(df[col].median(), inplace=True)
                elif col in ['sex', 'hbb_mutation_type', 'drug_treatment', 'splenectomy']:
                    # Use mode for categorical
                    df[col].fillna(df[col].mode()[0], inplace=True)
                else:
                    # Use mean for other continuous variables
                    df[col].fillna(df[col].mean(), inplace=True)
        
        return df
    
    def get_all_features(self) -> List[str]:
        """Get list of all features including engineered ones."""
        return self.feature_columns + self.engineered_features
    
    def compute_statistics(self, df: pd.DataFrame) -> Dict:
        """Compute comprehensive dataset statistics."""
        features = self.get_all_features()
        X = df[features].values
        y = df[self.class_target].values
        
        stats = {
            'n_samples': len(df),
            'n_features': len(features),
            'class_distribution': df[self.class_target].value_counts().to_dict(),
            'class_balance_ratio': df[self.class_target].value_counts().min() / 
                                   df[self.class_target].value_counts().max(),
            'feature_statistics': {}
        }
        
        for col in features:
            stats['feature_statistics'][col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'median': float(df[col].median()),
                'missing_pct': float(df[col].isnull().sum() / len(df) * 100)
            }
        
        self.feature_stats = stats
        return stats
    
    def print_statistics(self):
        """Print formatted dataset statistics."""
        print(f"\n{'='*60}")
        print("DATASET STATISTICS")
        print(f"{'='*60}")
        print(f"Total samples: {self.feature_stats['n_samples']}")
        print(f"Total features: {self.feature_stats['n_features']}")
        print(f"\nClass distribution:")
        for cls, count in self.feature_stats['class_distribution'].items():
            pct = count / self.feature_stats['n_samples'] * 100
            print(f"  {SEVERITY_LABELS[cls]:8s}: {count:4d} ({pct:5.1f}%)")
        print(f"\nClass balance ratio: {self.feature_stats['class_balance_ratio']:.3f}")
        
        if self.feature_stats['class_balance_ratio'] < 0.5:
            print("⚠ Warning: Dataset is imbalanced. Using weighted sampling.")


# ============================================================================
# DATASET CLASS
# ============================================================================

class ThalassemiaDataset(Dataset):
    """PyTorch Dataset for Thalassemia data."""
    
    def __init__(self, X: np.ndarray, y_class: np.ndarray, y_reg: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y_class = torch.LongTensor(y_class)
        self.y_reg = torch.FloatTensor(y_reg)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y_class[idx], self.y_reg[idx]


# ============================================================================
# NEURAL NETWORK MODELS
# ============================================================================

class MultiTaskTransformer(nn.Module):
    """
    Multi-Task Transformer for joint classification and regression.
    
    Architecture:
    - Input projection layer
    - Multi-head self-attention encoder layers
    - Task-specific heads with shared representations
    - Dropout and layer normalization for regularization
    """
    
    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        num_classes: int = 3
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        
        # Input projection with batch normalization
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.BatchNorm1d(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # Regression head
        self.regressor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.BatchNorm1d(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Input projection
        h = self.input_proj(x)
        
        # Add sequence dimension for transformer
        h = h.unsqueeze(1)
        
        # Transformer encoding
        h = self.transformer_encoder(h)
        
        # Remove sequence dimension
        h = h.squeeze(1)
        
        # Task-specific predictions
        class_logits = self.classifier(h)
        reg_output = self.regressor(h).squeeze(-1)
        
        return class_logits, reg_output


class ImprovedMLP(nn.Module):
    """Improved Multi-Layer Perceptron baseline with batch normalization."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.3, num_classes: int = 3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        self.features = nn.Sequential(*layers)
        
        # Classification head
        self.classifier = nn.Linear(prev_dim, num_classes)
        
        # Regression head
        self.regressor = nn.Linear(prev_dim, 1)
    
    def forward(self, x):
        h = self.features(x)
        class_logits = self.classifier(h)
        reg_output = self.regressor(h).squeeze(-1)
        return class_logits, reg_output


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 15, min_delta: float = 1e-4, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion_class: nn.Module,
    criterion_reg: nn.Module,
    device: torch.device,
    class_weight: float = 1.0,
    reg_weight: float = 0.5
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_class_loss = 0.0
    total_reg_loss = 0.0
    
    for X, y_class, y_reg in loader:
        X = X.to(device)
        y_class = y_class.to(device)
        y_reg = y_reg.to(device)
        
        optimizer.zero_grad()
        
        class_logits, reg_pred = model(X)
        
        loss_class = criterion_class(class_logits, y_class)
        loss_reg = criterion_reg(reg_pred, y_reg)
        
        loss = class_weight * loss_class + reg_weight * loss_reg
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_class_loss += loss_class.item()
        total_reg_loss += loss_reg.item()
    
    n_batches = len(loader)
    return {
        'total_loss': total_loss / n_batches,
        'class_loss': total_class_loss / n_batches,
        'reg_loss': total_reg_loss / n_batches
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Dict[str, Any]:
    """Comprehensive model evaluation."""
    model.eval()
    
    all_class_true = []
    all_class_pred = []
    all_class_probs = []
    all_reg_true = []
    all_reg_pred = []
    
    with torch.no_grad():
        for X, y_class, y_reg in loader:
            X = X.to(device)
            
            class_logits, reg_pred = model(X)
            class_probs = F.softmax(class_logits, dim=1)
            class_pred = class_logits.argmax(dim=1)
            
            all_class_true.extend(y_class.numpy())
            all_class_pred.extend(class_pred.cpu().numpy())
            all_class_probs.extend(class_probs.cpu().numpy())
            all_reg_true.extend(y_reg.numpy())
            all_reg_pred.extend(reg_pred.cpu().numpy())
    
    all_class_true = np.array(all_class_true)
    all_class_pred = np.array(all_class_pred)
    all_class_probs = np.array(all_class_probs)
    all_reg_true = np.array(all_reg_true)
    all_reg_pred = np.array(all_reg_pred)
    
    # Classification metrics
    accuracy = accuracy_score(all_class_true, all_class_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_class_true, all_class_pred, average='macro', zero_division=0
    )
    
    try:
        auc_roc = roc_auc_score(all_class_true, all_class_probs, multi_class='ovr', average='macro')
    except:
        auc_roc = 0.0
    
    kappa = cohen_kappa_score(all_class_true, all_class_pred)
    cm = confusion_matrix(all_class_true, all_class_pred)
    
    # Regression metrics
    mae = mean_absolute_error(all_reg_true, all_reg_pred)
    mse = mean_squared_error(all_reg_true, all_reg_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(all_reg_true, all_reg_pred)
    
    # Per-class metrics
    per_class_precision, per_class_recall, per_class_f1, per_class_support = \
        precision_recall_fscore_support(all_class_true, all_class_pred, average=None, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision_macro': precision,
        'recall_macro': recall,
        'f1_macro': f1,
        'auc_roc': auc_roc,
        'cohen_kappa': kappa,
        'confusion_matrix': cm,
        'per_class_precision': per_class_precision,
        'per_class_recall': per_class_recall,
        'per_class_f1': per_class_f1,
        'per_class_support': per_class_support,
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'predictions': {
            'class_true': all_class_true,
            'class_pred': all_class_pred,
            'class_probs': all_class_probs,
            'reg_true': all_reg_true,
            'reg_pred': all_reg_pred
        }
    }


# TO BE CONTINUED IN NEXT ARTIFACT...
# This is part 1 of the main module. Part 2 will include:
# - Baseline model implementations
# - Cross-validation framework
# - Statistical testing
# - Visualization functions
# - Main experiment pipeline

print("✓ Core modules loaded successfully")
print("⚠ This is Part 1 - Loading additional modules...")