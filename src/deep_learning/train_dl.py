import os
import sys
import json
import pickle
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import config


class DLTrainer:
    def __init__(self):
        self.features_dir = Path(config.FEATURES_DIR)
        self.models_dir = Path(config.DL_MODELS_DIR)
        self.results_dir = Path(config.RESULTS_DIR)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.class_names = ["NonViolence", "Violence"]

        print("✔ DL Trainer initialized.\n")

    # ------------------------------------------------------------------
    # LOAD FEATURES
    # ------------------------------------------------------------------
    def load_features(self, name):
        path = self.features_dir / f"{name}_all_features.pkl"
        with open(path, "rb") as f:
            data = pickle.load(f)
        return data["features"], data["labels"]

    # ------------------------------------------------------------------
    # BUILD DEEP LEARNING MODEL
    # ------------------------------------------------------------------
    def build_model(self, input_dim):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(1024, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),

            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.15),

            tf.keras.layers.Dense(1, activation="sigmoid")  # Binary classification
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        return model

    # ------------------------------------------------------------------
    # TRAINING PIPELINE
    # ------------------------------------------------------------------
    def train(self):
        print("📂 Loading PCA features...")
        X_train, y_train = self.load_features("train")
        X_val, y_val = self.load_features("val")
        X_test, y_test = self.load_features("test")

        print(f"✓ Train: {X_train.shape}")
        print(f"✓ Val:   {X_val.shape}")
        print(f"✓ Test:  {X_test.shape}\n")

        input_dim = X_train.shape[1]
        model = self.build_model(input_dim)
        model.summary()

        # Callbacks
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, verbose=1),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.models_dir / "best_dl_model.h5"),  # <-- .h5 format
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1
            )
        ]

        print("\n🚀 Training deep learning model...\n")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=80,
            batch_size=64,
            callbacks=callbacks,
            verbose=1
        )

        print("\n🎯 Training complete. Evaluating model...")

        # Load best model
        model = tf.keras.models.load_model(self.models_dir / "best_dl_model.h5")

        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int)

        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=self.class_names, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        print(f"\n🔥 TEST ACCURACY = {accuracy * 100:.2f}%")
        print(classification_report(y_test, y_pred, target_names=self.class_names))

        # Save results
        results_path = self.results_dir / "metrics" / "dl_results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)

        with open(results_path, "w") as f:
            json.dump({
                "accuracy": float(accuracy),
                "classification_report": report,
                "confusion_matrix": cm.tolist()
            }, f, indent=4)

        print(f"\n📁 Saved DL results to: {results_path}")
        print(f"💾 Saved best model to: {self.models_dir / 'best_dl_model.h5'}\n")
        print("✅ Deep Learning training finished!")

        return accuracy


def main():
    trainer = DLTrainer()
    trainer.train()


if __name__ == "__main__":
    main()
