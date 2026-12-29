import pandas as pd
import numpy as np
import joblib

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_breast_cancer


# ==========================================
# STEP 1: CUSTOM DATA VALIDATION TRANSFORMER
# ==========================================

class StrictDataValidator(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        self.validate_data(X)
        self.feature_names_in_ = X.columns.tolist()

        return self

    def transform(self, X):

        self.validate_data(X)

        if X.columns.tolist() != self.feature_names_in_:
            raise ValueError("Input columns do not match training columns!")

        return X

    def validate_data(self, X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame!")

        if not X.columns.is_unique:
            raise ValueError("Duplicate column names detected!")

        if not all(pd.api.types.is_numeric_dtype(dtype)
                   for dtype in X.dtypes):
            raise TypeError("All features must have numerical data types!")

        if X.isnull().values.any():
            raise ValueError("Missing values detected!")

        if not np.isfinite(X.to_numpy()).all():
            raise ValueError("Infinite values detected!")


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

def load_dataset():

    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    print("Dataset loaded successfully!")
    print("Original dataset shape:", X.shape)

    return X


# ==========================================
# STEP 3: BUILD ML PIPELINE
# ==========================================

def create_pipeline():

    pipeline = Pipeline([
        ("validator", StrictDataValidator()),

        ("scaler", StandardScaler()),

        ("pca", PCA(n_components=0.95))
    ])

    return pipeline


# ==========================================
# STEP 4: EXECUTE PIPELINE
# ==========================================

def main():

    X = load_dataset()

    pipeline = create_pipeline()

    reduced_data = pipeline.fit_transform(X)

    print("\nPipeline executed successfully!")

    pca = pipeline.named_steps["pca"]

    print("\nOriginal Features:", X.shape[1])
    print("Reduced Features:", reduced_data.shape[1])

    variance = np.sum(pca.explained_variance_ratio_)

    print("\nExplained Variance Ratio:")
    print(pca.explained_variance_ratio_)

    print("\nTotal Variance Preserved: {:.2f}%".format(
        variance * 100
    ))

    # Convert output into DataFrame

    columns = [
        f"PC{i+1}" for i in range(reduced_data.shape[1])
    ]

    output_df = pd.DataFrame(
        reduced_data,
        columns=columns
    )

    # Save transformed dataset

    output_df.to_csv("pca_output.csv", index=False)

    # Save complete pipeline

    joblib.dump(pipeline, "pca_pipeline.joblib")

    print("\nTransformed data saved as pca_output.csv")
    print("Pipeline saved as pca_pipeline.joblib")

    print("\nFinal Output:")
    print(output_df.head())


if __name__ == "__main__":
    main()
