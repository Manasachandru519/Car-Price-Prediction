import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error
import joblib

df=pd.read_csv('dataset/car_price.csv')
X=df.drop('Selling_Price',axis=1)
y=df['Selling_Price']
cat=X.select_dtypes(include='object').columns
pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat)],remainder='passthrough')
model=Pipeline([('pre',pre),('rf',RandomForestRegressor(n_estimators=100,random_state=42))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
model.fit(Xtr,ytr)
pred=model.predict(Xte)
print('R2:',r2_score(yte,pred))
print('MAE:',mean_absolute_error(yte,pred))
joblib.dump(model,'car_price_model.pkl')
