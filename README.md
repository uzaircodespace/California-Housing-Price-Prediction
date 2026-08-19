# 🏠 California Housing Price Prediction

A Machine Learning project that predicts California house prices using the California Housing Prices dataset from Kaggle.

The project performs data cleaning, feature selection, categorical encoding, model training, model comparison, evaluation, feature importance analysis, and house price prediction.

---

## 📌 Project Objective

The main objective of this project is to build a Machine Learning model that can predict house prices based on features such as:

- Location
- Median income
- Number of rooms
- Number of bedrooms
- Population
- Households
- Housing median age
- Ocean proximity

---

## 📊 Dataset

The project uses the **California Housing Prices** dataset.

Dataset contains:

- **20,640 records**
- **10 original columns**
- Numerical and categorical features
- Target variable: `median_house_value`

### Main Features

| Feature | Description |
|---|---|
| longitude | Longitude of the location |
| latitude | Latitude of the location |
| housing_median_age | Median age of houses |
| total_rooms | Total number of rooms |
| total_bedrooms | Total number of bedrooms |
| population | Population of the area |
| households | Number of households |
| median_income | Median income |
| ocean_proximity | Proximity to the ocean |
| median_house_value | House price / target |

---

## 🧹 Data Cleaning

The following preprocessing steps were performed:

1. Checked missing values.
2. Found 207 missing values in `total_bedrooms`.
3. Filled missing values using the median.
4. Checked duplicate records.
5. Removed duplicate records if present.
6. Converted the categorical `ocean_proximity` feature into numerical features using One-Hot Encoding.

After cleaning:

- Rows: **20,640**
- Missing values: **0**
- Duplicate rows: **0**

---

## 🤖 Machine Learning Models

Three regression models were trained and compared:

### 1. Linear Regression

A basic regression model used as a baseline.

### 2. Random Forest Regressor

An ensemble learning model consisting of multiple decision trees.

### 3. Gradient Boosting Regressor

An ensemble model that builds trees sequentially to improve prediction performance.

---

## 📈 Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 50,670.74 | 70,060.52 | 0.6254 |
| **Random Forest** | **31,636.19** | **48,977.75** | **0.8169** |
| Gradient Boosting | 38,249.31 | 55,878.17 | 0.7617 |

---

## 🏆 Best Model

The **Random Forest Regressor** achieved the best performance.

### Best Model Performance

```text
Model: Random Forest
R² Score: 0.8169
MAE: 31,636.19
RMSE: 48,977.75