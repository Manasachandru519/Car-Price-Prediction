import joblib
import pandas as pd

model = joblib.load("model.pkl")

sample = pd.DataFrame([{
    "Brand":"Hyundai",
    "Year":2022,
    "Present_Price":11.5,
    "Kms_Driven":8000,
    "Fuel_Type":"Petrol",
    "Seller_Type":"Dealer",
    "Transmission":"Automatic",
    "Owner":0,
    "Mileage":19,
    "Engine":1497,
    "Power":115
}])

prediction = model.predict(sample)

print("\nPredicted Selling Price")
print("-------------------------")
print(f"{prediction[0]:.2f} Lakhs")
