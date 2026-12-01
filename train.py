"""Evaluate the selected Titanic model and write a Kaggle submission."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def extract_title(names):
    return names.str.extract(r",\s*([^.]+)\.")[0].str.strip()


class PassengerFeatures(BaseEstimator, TransformerMixin):
    """Learn age medians and derive the selected passenger features."""

    def fit(self, X, y=None):
        observed = X.loc[X["Age"].notna(), ["Name", "Pclass", "Age"]].copy()
        observed["Title"] = extract_title(observed["Name"])
        self.class_age_ = observed.groupby(["Title", "Pclass"])["Age"].median()
        self.title_age_ = observed.groupby("Title")["Age"].median()
        self.global_age_ = observed["Age"].median()
        return self

    def transform(self, X):
        features = X.copy()
        features["Title"] = extract_title(features["Name"])
        features["Age_was_missing"] = features["Age"].isna().astype(int)
        class_age = features.join(
            self.class_age_.rename("EstimatedAge"), on=["Title", "Pclass"]
        )["EstimatedAge"]
        features["Age"] = (
            features["Age"]
            .fillna(class_age)
            .fillna(features["Title"].map(self.title_age_))
            .fillna(self.global_age_)
        )
        features["Has_Cabin"] = features["Cabin"].notna().astype(int)
        titles = features["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        features["Title_Group"] = titles.where(
            titles.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare"
        )
        return features


def build_pipeline():
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numerical", numerical, ["Age", "Fare", "SibSp", "Parch", "Age_was_missing"]),
        ("categorical", categorical, ["Sex", "Pclass", "Embarked", "Title_Group"]),
        ("cabin", "passthrough", ["Has_Cabin"]),
    ])
    return Pipeline([
        ("features", PassengerFeatures()),
        ("preprocessing", preprocessing),
        ("model", SVC(kernel="rbf", C=50, gamma=0.01, random_state=42)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission.csv"))
    args = parser.parse_args()
    try:
        train = pd.read_csv(args.data_dir / "train.csv")
        test = pd.read_csv(args.data_dir / "test.csv")
    except FileNotFoundError as error:
        parser.error(f"Missing {error.filename}. Download the Titanic competition CSVs first.")

    passenger_ids = test["PassengerId"]
    if passenger_ids.isna().any() or not passenger_ids.is_unique:
        parser.error("Test PassengerId values must be present and unique.")

    X = train.drop(columns="Survived")
    y = train["Survived"]
    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, error_score="raise")
    for metric in scoring:
        values = scores[f"test_{metric}"]
        print(f"{metric:>9}  {values.mean():.4f} ± {values.std():.4f}")

    pipeline.fit(X, y)
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": pipeline.predict(test).astype(int),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {len(submission)} predictions to {args.output}")


if __name__ == "__main__":
    main()
