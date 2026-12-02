"""Загрузка сохранённой модели и предсказание цен автомобилей."""

import argparse
import pickle
from pathlib import Path

import pandas as pd


DEFAULT_MODEL = Path(__file__).resolve().with_name("car_price_model.pickle")


def load_artifact(model_path=DEFAULT_MODEL):
    with Path(model_path).open("rb") as file:
        return pickle.load(file)


def prepare_features(data, artifact):
    """Принимает таблицу с исходными строковыми или уже числовыми признаками."""
    columns = artifact["feature_columns"]
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Не хватает столбцов: {', '.join(missing_columns)}")

    features = data.loc[:, columns].copy()
    for column in ["mileage", "engine", "max_power"]:
        cleaned = (
            features[column].astype("string")
            .str.replace(r"\s*(kmpl|km/kg|CC|bhp)\s*$", "", regex=True)
            .str.strip()
        )
        features[column] = pd.to_numeric(cleaned, errors="coerce").astype(float)

    for column in ["year", "km_driven", "seats"]:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    # Используем медианы, посчитанные на train, а не на новых машинах.
    numeric_columns = artifact["numeric_input_columns"]
    features[numeric_columns] = features[numeric_columns].fillna(artifact["medians"])
    features[["engine", "seats"]] = features[["engine", "seats"]].astype(int)

    categorical_columns = ["fuel", "seller_type", "transmission", "owner"]
    if features[categorical_columns].isna().any().any():
        raise ValueError("Заполните fuel, seller_type, transmission и owner.")
    return features


def predict_prices(data, model_path=DEFAULT_MODEL):
    artifact = load_artifact(model_path)
    features = prepare_features(data, artifact)
    return artifact["pipeline"].predict(features)


def main():
    parser = argparse.ArgumentParser(description="Предсказание стоимости автомобилей")
    parser.add_argument("--input", required=True, type=Path, help="CSV с признаками машин")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, help="Куда сохранить CSV с предсказаниями")
    args = parser.parse_args()

    result = pd.read_csv(args.input)
    result["predicted_price"] = predict_prices(result, args.model)
    if args.output:
        result.to_csv(args.output, index=False)
    else:
        print(result[["predicted_price"]].to_string(index=False))


if __name__ == "__main__":
    main()
