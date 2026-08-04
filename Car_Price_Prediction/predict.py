import joblib,pandas as pd
m=joblib.load('car_price_model.pkl')
d={
'Brand':[input('Brand: ')],
'Year':[int(input('Year: '))],
'Fuel_Type':[input('Fuel: ')],
'Transmission':[input('Transmission: ')],
'Horsepower':[int(input('Horsepower: '))],
'Mileage':[float(input('Mileage: '))],
'Kilometers_Driven':[int(input('KM Driven: '))]
}
print('Predicted Price:',m.predict(pd.DataFrame(d))[0])
