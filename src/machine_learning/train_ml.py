"""
Machine Learning Models Training (Binary) with PCA
Optimized: PCA + Random Forest, FAST Linear SVM, XGBoost for Violence Detection
"""
import numpy as np
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import json
import sys
import os

# XGBoost (FAR faster than sklearn GradientBoosting)
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config


class MLTrainer:
    def __init__(self, use_pca=True, n_components=100):
        self.features_dir = Path(config.FEATURES_DIR)
        self.models_dir = Path(config.ML_MODELS_DIR)
        self.results_dir = Path(config.RESULTS_DIR)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.class_names = ['NonViolence', 'Violence']

        # PCA settings
        self.use_pca = use_pca
        self.n_components = n_components
        self.pca = None
        self.scaler = None

    # -----------------------------------------------------------
    # LOAD FEATURES
    # -----------------------------------------------------------
    def load_features(self, dataset_type='train', feature_type='all'):
        """Load extracted features"""
        feature_path = self.features_dir / f'{dataset_type}_{feature_type}_features.pkl'
        with open(feature_path, 'rb') as f:
            data = pickle.load(f)
        return data['features'], data['labels']

    # -----------------------------------------------------------
    # PCA DIMENSIONALITY REDUCTION
    # -----------------------------------------------------------
    def apply_pca(self, X_train, X_val, X_test):
        """
        Apply PCA to reduce feature dimensions
        This dramatically speeds up training!
        """
        print(f"\n🔬 Applying PCA (reducing to {self.n_components} components)...")
        print(f"   Original feature dimensions: {X_train.shape[1]}")

        # Step 1: Standardize features (important for PCA!)
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)

        # Step 2: Apply PCA
        self.pca = PCA(n_components=self.n_components, random_state=config.RANDOM_STATE)
        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_val_pca = self.pca.transform(X_val_scaled)
        X_test_pca = self.pca.transform(X_test_scaled)

        # Show variance explained
        variance_explained = np.sum(self.pca.explained_variance_ratio_) * 100
        print(f"✅ PCA applied!")
        print(f"   New dimensions: {X_train_pca.shape[1]}")
        print(f"   Variance explained: {variance_explained:.2f}%")
        print(f"   Speed improvement: ~{X_train.shape[1] / self.n_components:.1f}x faster!")

        # Save PCA and scaler for later use
        pca_path = self.models_dir / 'pca_transform.pkl'
        scaler_path = self.models_dir / 'scaler.pkl'

        with open(pca_path, 'wb') as f:
            pickle.dump(self.pca, f)
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)

        print(f"   Saved PCA: {pca_path}")
        print(f"   Saved Scaler: {scaler_path}")

        return X_train_pca, X_val_pca, X_test_pca

    def plot_pca_variance(self):
        """Plot cumulative variance explained by PCA components"""
        if self.pca is None:
            return

        plt.figure(figsize=(10, 6))

        cumulative_variance = np.cumsum(self.pca.explained_variance_ratio_) * 100

        plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance,
                marker='o', linestyle='-', linewidth=2, markersize=4)
        plt.axhline(y=95, color='r', linestyle='--', label='95% Variance')
        plt.axhline(y=99, color='g', linestyle='--', label='99% Variance')

        plt.xlabel('Number of Principal Components', fontweight='bold')
        plt.ylabel('Cumulative Variance Explained (%)', fontweight='bold')
        plt.title('PCA: Cumulative Variance Explained', fontweight='bold', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plot_path = self.results_dir / 'plots' / 'pca_variance_explained.png'
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"✅ PCA variance plot saved: {plot_path}")

    # -----------------------------------------------------------
    # RANDOM FOREST (OPTIMIZED)
    # -----------------------------------------------------------
    def train_random_forest(self, X_train, y_train):
        print("\n🌲 Training Random Forest (PCA-Optimized)...")
        model = RandomForestClassifier(
            n_estimators=100,      # Can use more trees now (faster with PCA!)
            max_depth=20,          # Can go deeper (less features to overfit on)
            min_samples_split=5,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=1
        )
        model.fit(X_train, y_train)
        print("✅ Random Forest trained!")
        return model

    # -----------------------------------------------------------
    # XGBOOST (REPLACES GradientBoostingClassifier)
    # -----------------------------------------------------------
    def train_gradient_boosting(self, X_train, y_train):
        print("\n⚡ Training XGBoost (PCA-Optimized)...")
        model = XGBClassifier(
            n_estimators=300,      # Can afford more trees (faster with PCA!)
            max_depth=6,
            learning_rate=0.1,
            eval_metric='logloss',
            tree_method='hist',    # SUPER FAST CPU training
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        print("✅ XGBoost trained!")
        return model

    # -----------------------------------------------------------
    # FAST LINEAR SVM
    # -----------------------------------------------------------
    def train_svm(self, X_train, y_train):
        print("\n⚡ Training FAST Linear SVM (PCA-Optimized)...")
        model = LinearSVC(
            C=1.0,
            dual="auto",
            max_iter=2000,        # Can increase iterations (faster with PCA!)
            verbose=1
        )
        model.fit(X_train, y_train)
        print("✅ Linear SVM trained!")
        return model

    # -----------------------------------------------------------
    # EVALUATION
    # -----------------------------------------------------------
    def evaluate_model(self, model, X_test, y_test, model_name):
        print(f"\n📊 Evaluating {model_name}...")

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n{'=' * 60}")
        print(f"{model_name} ACCURACY: {accuracy * 100:.2f}%")
        print(f"{'=' * 60}")

        report = classification_report(
            y_test, y_pred,
            target_names=self.class_names,
            output_dict=True
        )

        print("\n" + classification_report(y_test, y_pred, target_names=self.class_names))

        cm = confusion_matrix(y_test, y_pred)

        return accuracy, report, cm

    # -----------------------------------------------------------
    # CONFUSION MATRIX PLOT
    # -----------------------------------------------------------
    def plot_confusion_matrix(self, cm, model_name):
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - {model_name}', fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        plot_path = self.results_dir / 'plots' / f'confusion_matrix_ml_{model_name}.png'
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

    # -----------------------------------------------------------
    # TRAIN ALL MODELS
    # -----------------------------------------------------------
    def train_all_models(self):
        print("=" * 70)
        print("MACHINE LEARNING TRAINING (Binary) with PCA")
        print("=" * 70)

        print("\n📂 Loading features...")
        X_train, y_train = self.load_features('train', 'all')
        X_val, y_val = self.load_features('val', 'all')
        X_test, y_test = self.load_features('test', 'all')

        print(f"✓ Features loaded")
        print(f"  Train: {X_train.shape}")
        print(f"  Val:   {X_val.shape}")
        print(f"  Test:  {X_test.shape}")

        # Apply PCA if enabled
        if self.use_pca:
            X_train, X_val, X_test = self.apply_pca(X_train, X_val, X_test)
            self.plot_pca_variance()
        else:
            print("\n⚠️  PCA disabled - training with full features")

        # TRAIN MODELS
        print("\n" + "=" * 70)
        print("TRAINING MODELS")
        print("=" * 70)

        models = {
            'RandomForest': self.train_random_forest(X_train, y_train),
            'XGBoost': self.train_gradient_boosting(X_train, y_train),
            'LinearSVM': self.train_svm(X_train, y_train)
        }

        results_summary = {}

        # EVALUATE AND SAVE
        print("\n" + "=" * 70)
        print("EVALUATION")
        print("=" * 70)

        for model_name, model in models.items():
            accuracy, report, cm = self.evaluate_model(model, X_test, y_test, model_name)

            self.plot_confusion_matrix(cm, model_name)

            model_path = self.models_dir / f'{model_name.lower()}.pkl'
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)

            print(f"✅ Model saved: {model_path}")

            results_summary[model_name] = {
                'accuracy': float(accuracy),
                'precision_violence': float(report['Violence']['precision']),
                'recall_violence': float(report['Violence']['recall']),
                'f1_violence': float(report['Violence']['f1-score']),
                'confusion_matrix': cm.tolist(),
                'used_pca': self.use_pca,
                'n_components': self.n_components if self.use_pca else None
            }

        # SAVE METRICS
        results_path = self.results_dir / 'metrics' / 'ml_results.json'
        results_path.parent.mkdir(parents=True, exist_ok=True)

        with open(results_path, 'w') as f:
            json.dump(results_summary, f, indent=4)

        print("\n" + "=" * 70)
        print("📊 RESULTS SUMMARY - MACHINE LEARNING (PCA)")
        print("=" * 70)

        if self.use_pca:
            print(f"PCA Components: {self.n_components}")
            print(f"Speed Improvement: ~{X_train.shape[1] / self.n_components:.1f}x faster")
            print("-" * 70)

        sorted_results = sorted(results_summary.items(),
                               key=lambda x: x[1]['accuracy'],
                               reverse=True)

        for model_name, results in sorted_results:
            print(f"{model_name:20s}: {results['accuracy'] * 100:.2f}%  "
                  f"(F1-Violence: {results['f1_violence']:.3f})")

        print("\n✅ ML TRAINING COMPLETE!")
        print("   Next: python src/deep_learning/train_dl.py")

        return results_summary


def main():
    # Option 1: Use PCA (FAST - Recommended)
    trainer = MLTrainer(use_pca=True, n_components=100)

    # Option 2: Without PCA (slower but might be slightly more accurate)
    # trainer = MLTrainer(use_pca=False)

    trainer.train_all_models()


if __name__ == "__main__":
    main()