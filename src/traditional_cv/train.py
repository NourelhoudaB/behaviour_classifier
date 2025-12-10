"""
Traditional Computer Vision - Training (Binary)
FAST VERSION with PCA + Linear SVM
"""
import numpy as np
import pickle
from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config


class TraditionalCVTrainer:
    def __init__(self, feature_type='hog'):
        self.feature_type = feature_type
        self.model = None
        self.pca = PCA(n_components=512, whiten=True)
        self.features_dir = Path(config.FEATURES_DIR)
        self.models_dir = Path(config.TRADITIONAL_MODELS_DIR)
        self.results_dir = Path(config.RESULTS_DIR)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.class_names = ['NonViolence', 'Violence']

    def load_features(self, dataset_type='train'):
        feature_path = self.features_dir / f'{dataset_type}_{self.feature_type}_features.pkl'

        if not feature_path.exists():
            raise FileNotFoundError(f"Features not found: {feature_path}")

        with open(feature_path, 'rb') as f:
            data = pickle.load(f)

        return data['features'], data['labels']

    def apply_pca(self, X_train, X_val, X_test):
        print("\n⚡ Applying PCA dimensionality reduction...")
        print("   Original shape:", X_train.shape)

        X_train_pca = self.pca.fit_transform(X_train)
        X_val_pca = self.pca.transform(X_val)
        X_test_pca = self.pca.transform(X_test)

        print("   Reduced shape:", X_train_pca.shape)
        print("   PCA explained variance:", np.sum(self.pca.explained_variance_ratio_))

        return X_train_pca, X_val_pca, X_test_pca

    def train_svm(self, X_train, y_train):
        print("\n🚀 Training FAST Linear SVM...")
        print(f"   Training samples: {X_train.shape[0]}")
        print(f"   Feature dimension: {X_train.shape[1]}")

        self.model = LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=config.RANDOM_STATE
        )

        self.model.fit(X_train, y_train)

        print("✅ Linear SVM training complete!")
        return self.model

    def evaluate(self, X_test, y_test, dataset_name='test'):
        print(f"\n📊 Evaluating on {dataset_name} set...")

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n{'='*60}")
        print(f"ACCURACY: {accuracy * 100:.2f}%")
        print(f"{'='*60}")

        report = classification_report(
            y_test, y_pred,
            target_names=self.class_names,
            output_dict=True
        )

        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=self.class_names))

        cm = confusion_matrix(y_test, y_pred)

        results = {
            'accuracy': float(accuracy),
            'feature_type': self.feature_type,
            'model_type': 'LinearSVM + PCA',
            'precision_violence': float(report['Violence']['precision']),
            'recall_violence': float(report['Violence']['recall']),
            'f1_violence': float(report['Violence']['f1-score']),
            'precision_nonviolence': float(report['NonViolence']['precision']),
            'recall_nonviolence': float(report['NonViolence']['recall']),
            'f1_nonviolence': float(report['NonViolence']['f1-score']),
            'confusion_matrix': cm.tolist()
        }

        results_path = self.results_dir / 'metrics' / f'trad_cv_{self.feature_type}_results.json'
        results_path.parent.mkdir(parents=True, exist_ok=True)

        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)

        self.plot_confusion_matrix(cm)
        return accuracy, results

    def plot_confusion_matrix(self, cm):
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - Traditional CV ({self.feature_type})')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        plot_path = self.results_dir / 'plots' / f'cm_traditional_{self.feature_type}.png'
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path, dpi=150)
        plt.close()

    def save_model(self):
        model_path = self.models_dir / f'svm_{self.feature_type}.pkl'
        pca_path = self.models_dir / f'pca_{self.feature_type}.pkl'

        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        with open(pca_path, 'wb') as f:
            pickle.dump(self.pca, f)

        print(f"💾 Model saved: {model_path}")
        print(f"💾 PCA saved: {pca_path}")

    def train_and_evaluate(self):
        print("=" * 70)
        print(f"FAST TRAINING - {self.feature_type.upper()} Features")
        print("=" * 70)

        X_train, y_train = self.load_features('train')
        X_val, y_val = self.load_features('val')
        X_test, y_test = self.load_features('test')

        X_train_pca, X_val_pca, X_test_pca = self.apply_pca(X_train, X_val, X_test)

        self.train_svm(X_train_pca, y_train)

        val_acc, _ = self.evaluate(X_val_pca, y_val, 'validation')
        test_acc, _ = self.evaluate(X_test_pca, y_test, 'test')

        self.save_model()

        print("\n" + "=" * 70)
        print("🎉 FAST TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Validation Accuracy: {val_acc * 100:.2f}%")
        print(f"Test Accuracy: {test_acc * 100:.2f}%")

        return test_acc


def main():
    print("=" * 70)
    print("FAST TRADITIONAL CV - BINARY CLASSIFICATION")
    print("=" * 70)

    feature_types = ['hog']
    results_summary = {}

    for feature_type in feature_types:
        try:
            trainer = TraditionalCVTrainer(feature_type=feature_type)
            accuracy = trainer.train_and_evaluate()
            results_summary[feature_type] = accuracy
        except Exception as e:
            print(f" Error training with {feature_type}: {e}")

    print("\n" + "=" * 70)
    print(" RESULTS SUMMARY - FAST TRADITIONAL CV")
    print("=" * 70)
    for feature_type, acc in results_summary.items():
        print(f"{feature_type.upper():10s}: {acc * 100:.2f}%")


if __name__ == "__main__":
    main()
