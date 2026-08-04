import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if not os.path.exists("output"):
    os.makedirs("output")

df = pd.read_csv("car_price.csv")

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

categorical = ["Brand","Fuel_Type","Seller_Type","Transmission"]
numeric = [col for col in X.columns if col not in categorical]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric)
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model.fit(X_train,y_train)

pred = model.predict(X_test)

import joblib

joblib.dump(model, "model.pkl")
print("Model saved successfully as model.pkl")

print("\nModel Performance")
print("-------------------------")
print("MAE :", round(mae:=mean_absolute_error(y_test,pred),2))
print("MSE :", round(mse:=mean_squared_error(y_test,pred),2))
print("RMSE:", round(mse**0.5,2))
print("R2 Score:", round(r2_score(y_test,pred),3))

joblib.dump(model,"model.pkl")

plt.figure(figsize=(6,6))
plt.scatter(y_test,pred)
plt.plot([y.min(),y.max()],[y.min(),y.max()],color='red')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.savefig("output/actual_vs_predicted.png")
plt.close()

residuals = y_test-pred
plt.figure(figsize=(6,5))
plt.scatter(pred,residuals)
plt.axhline(0,color='red')
plt.xlabel("Predicted")
plt.ylabel("Residual")
plt.title("Residual Plot")
plt.savefig("output/residual_plot.png")
plt.close()

feature_names = model.named_steps["preprocessor"].get_feature_names_out()

coef = model.named_steps["regressor"].coef_

importance = pd.DataFrame({
    "Feature":feature_names,
    "Importance":coef
})

importance = importance.sort_values(
    by="Importance",
    key=abs,
    ascending=False
).head(10)

plt.figure(figsize=(8,5))
plt.barh(importance["Feature"],importance["Importance"])
plt.title("Top Feature Importance")
plt.tight_layout()
plt.savefig("output/feature_importance.png")
plt.close()

print("\nModel saved as model.pkl")

