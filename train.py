"""
Train a simple Iris flower classifier using scikit-learn
and push it to Hugging Face Hub.
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def train(output_dir: str = "model_output", n_estimators: int = 100, test_size: float = 0.2):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    print("Loading Iris dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = list(iris.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # 2. Pre-process
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 3. Train model
    print(f"Training RandomForest with {n_estimators} estimators...")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    print(f"Test accuracy: {accuracy:.4f}")

    # 5. Save artefacts
    with open(output_path / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(output_path / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    metrics = {"accuracy": accuracy, "classification_report": report}
    with open(output_path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # 6. Generate README.md (model card)
    readme = f"""# Iris Classifier (Random Forest)
Trained on the Iris dataset using scikit-learn.

- Test accuracy: {accuracy:.4f}
- n_estimators: {n_estimators}
- test_size: {test_size}
"""
    with open(output_path / "README.md", "w") as f:
        f.write(readme)

    return output_path

def push_to_hub(output_dir: str, repo_id: str):
    from huggingface_hub import HfApi, login
    login(token=os.environ["HF_TOKEN"])
    api = HfApi()
    api.upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"Pushed to https://huggingface.co/{repo_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="model_output")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--repo-id", type=str)
    args = parser.parse_args()

    output_path = train(
        output_dir=args.output_dir,
        n_estimators=args.n_estimators,
        test_size=args.test_size
    )

    if args.push_to_hub:
        if not args.repo_id:
            raise ValueError("--repo-id is required when using --push-to-hub")
        push_to_hub(args.output_dir, args.repo_id)