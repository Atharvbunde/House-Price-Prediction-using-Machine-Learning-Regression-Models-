# main.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# STEP 1: Create Synthetic Dataset
np.random.seed(42)

data = pd.DataFrame({
    "area": np.random.randint(500, 3000, 200),
    "bedrooms": np.random.randint(1, 5, 200),
    "bathrooms": np.random.randint(1, 4, 200),
    "age": np.random.randint(0, 30, 200),
    "price": np.random.randint(50, 300, 200) * 1000
})

print(data.head())

# STEP 2: EDA
sns.pairplot(data)
plt.savefig("outputs/pairplot.png")

# STEP 3: Features & Target
X = data.drop("price", axis=1)
y = data["price"]

# STEP 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# STEP 5: Models
lr = LinearRegression()
rf = RandomForestRegressor()

# Train
lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Predictions
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# STEP 6: Evaluation
def evaluate(y_true, y_pred):
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2:", r2_score(y_true, y_pred))
    print("-----")

print("Linear Regression")
evaluate(y_test, lr_pred)

print("Random Forest")
evaluate(y_test, rf_pred)

# STEP 7: Prediction Example
sample = np.array([[1500, 3, 2, 10]])
predicted_price = rf.predict(sample)

print("Predicted Price:", predicted_price[0])

# STEP 8: Visualization
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.savefig("outputs/prediction.png")