# California Housing Price Prediction

Internship Task 2: predict median house value with OLS, Ridge and Lasso regression (20,640 districts).

## Steps
1. Feature engineering: rooms per household, bedrooms per room, population per household, income x age
2. 80/20 train/test split
3. Correlation heatmap and VIF; dropped total_rooms, total_bedrooms and population to reduce multicollinearity
4. Median imputation, standardisation and one-hot encoding inside a Pipeline
5. Alpha tuning for Ridge and Lasso with 5-fold GridSearchCV
6. Predicted vs actual and residual plots

## Results
See the results table in `housing_regression.ipynb`. The three models perform almost identically (R² about 0.61). House values are capped at 500,001, which limits accuracy for expensive districts.

## Run
    pip install -r requirements.txt
    jupyter notebook housing_regression.ipynb
