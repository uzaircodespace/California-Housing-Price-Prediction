import pandas as pd
import joblib


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load("housing_price_model.pkl")


print("=" * 55)
print("CALIFORNIA HOUSE PRICE PREDICTION")
print("=" * 55)

print("\nEnter the following house details:\n")


# ==========================================
# USER INPUT
# ==========================================

longitude = float(input("Longitude: "))
latitude = float(input("Latitude: "))

housing_median_age = float(
    input("Housing Median Age: ")
)

total_rooms = float(
    input("Total Rooms: ")
)

total_bedrooms = float(
    input("Total Bedrooms: ")
)

population = float(
    input("Population: ")
)

households = float(
    input("Households: ")
)

median_income = float(
    input("Median Income: ")
)

ocean_proximity = input(
    "Ocean Proximity "
    "(<1H OCEAN / INLAND / ISLAND / NEAR BAY / NEAR OCEAN): "
).upper()


# ==========================================
# CREATE INPUT DATAFRAME
# ==========================================

input_data = pd.DataFrame({
    "longitude": [longitude],
    "latitude": [latitude],
    "housing_median_age": [housing_median_age],
    "total_rooms": [total_rooms],
    "total_bedrooms": [total_bedrooms],
    "population": [population],
    "households": [households],
    "median_income": [median_income],
    "ocean_proximity": [ocean_proximity]
})


# ==========================================
# ONE-HOT ENCODING
# ==========================================

input_data = pd.get_dummies(
    input_data,
    columns=["ocean_proximity"],
    dtype=int
)


# ==========================================
# MATCH TRAINING FEATURES
# ==========================================

training_columns = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity_<1H OCEAN",
    "ocean_proximity_INLAND",
    "ocean_proximity_ISLAND",
    "ocean_proximity_NEAR BAY",
    "ocean_proximity_NEAR OCEAN"
]


# Add missing columns
for column in training_columns:

    if column not in input_data.columns:
        input_data[column] = 0


# Keep columns in the same order
input_data = input_data[training_columns]


# ==========================================
# MAKE PREDICTION
# ==========================================

prediction = model.predict(input_data)[0]


# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n" + "=" * 55)
print("PREDICTION RESULT")
print("=" * 55)

print(
    f"Predicted House Price: ${prediction:,.2f}"
)

print("=" * 55)