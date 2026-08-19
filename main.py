import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib


# =========================================================
# 1. LOAD DATASET
# =========================================================

print("=" * 60)
print("CALIFORNIA HOUSING PRICE PREDICTION")
print("=" * 60)

df = pd.read_csv("data/housing.csv")

print("\nOriginal Dataset Shape:", df.shape)


# =========================================================
# 2. DATA CLEANING
# =========================================================

print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

# Missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Fill missing total_bedrooms with median
df["total_bedrooms"] = df["total_bedrooms"].fillna(
    df["total_bedrooms"].median()
)

# Remove duplicate rows
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates()

print("\nDuplicate Rows Removed:", duplicate_count)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDataset Shape After Cleaning:", df.shape)


# =========================================================
# 3. FEATURE SELECTION
# =========================================================

print("\n" + "=" * 60)
print("FEATURE SELECTION")
print("=" * 60)

# Target variable
y = df["median_house_value"]

# Input features
X = df.drop("median_house_value", axis=1)

print("\nSelected Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print(y.name)


# =========================================================
# 4. ENCODE CATEGORICAL DATA
# =========================================================

X = pd.get_dummies(
    X,
    columns=["ocean_proximity"],
    dtype=int
)

print("\nFeatures After Encoding:")
print(X.columns.tolist())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)


# =========================================================
# 5. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


# =========================================================
# 6. CREATE MACHINE LEARNING MODELS
# =========================================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}


# =========================================================
# 7. TRAIN AND EVALUATE ALL MODELS
# =========================================================

results = []

print("\n" + "=" * 60)
print("MODEL TRAINING AND EVALUATION")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"{name} trained successfully!")

    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")


# =========================================================
# 8. MODEL COMPARISON
# =========================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))


# =========================================================
# 9. SELECT BEST MODEL
# =========================================================

best_model_name = results_df.loc[
    results_df["R2 Score"].idxmax(),
    "Model"
]

best_r2 = results_df["R2 Score"].max()

best_model = models[best_model_name]

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)

print("Best Model:", best_model_name)
print("Best R² Score:", round(best_r2, 4))


# =========================================================
# 10. FEATURE IMPORTANCE
# =========================================================

if hasattr(best_model, "feature_importances_"):

    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": best_model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)

    print(feature_importance.to_string(index=False))

    # Feature importance graph
    plt.figure(figsize=(10, 6))

    plt.barh(
        feature_importance["Feature"],
        feature_importance["Importance"]
    )

    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Feature Importance")

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig("feature_importance.png")

    plt.show()

    print("\nFeature importance graph saved as:")
    print("feature_importance.png")


# =========================================================
# 11. ACTUAL VS PREDICTED
# =========================================================

best_predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title(
    f"Actual vs Predicted House Prices - {best_model_name}"
)

plt.tight_layout()

plt.savefig("actual_vs_predicted.png")

plt.show()

print("\nActual vs Predicted graph saved as:")
print("actual_vs_predicted.png")


# =========================================================
# 12. SAVE BEST MODEL
# =========================================================

joblib.dump(best_model, "housing_price_model.pkl")

print("\n" + "=" * 60)
print("MODEL SAVED")
print("=" * 60)

print("Saved as: housing_price_model.pkl")

print("\nProject completed successfully!")