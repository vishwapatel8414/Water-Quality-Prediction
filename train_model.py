"""Train all water quality models, evaluate them, and save the best pipeline."""

from pathlib import Path

from src.ml_pipeline import load_dataset, save_artifacts, train_and_evaluate


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "water_potability.csv"
    model_path = base_dir / "models" / "best_water_quality_model.joblib"
    metadata_path = base_dir / "models" / "model_metadata.json"

    df = load_dataset(data_path)
    results = train_and_evaluate(df)
    save_artifacts(results, model_path, metadata_path)

    print("Model Evaluation Comparison Table:")
    print(results["comparison_table"].to_string(index=False))
    print(f"\nBest Model Selected: {results['best_model_name']}")
    print(f"Saved model pipeline to: {model_path}")
    print(f"Saved evaluation metadata to: {metadata_path}")


if __name__ == "__main__":
    main()
