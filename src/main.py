import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# CREATE OUTPUT FOLDER
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# LOAD DATA
df = pd.read_csv("data/houses.csv")

print("DATA:\n", df.head())

# ENCODE LOCATION
le = LabelEncoder()
df['location'] = le.fit_transform(df['location'])

# -----------------------
# EDA
# -----------------------
plt.figure()
sns.scatterplot(x='area', y='price', data=df)
plt.title("Area vs Price")
plt.savefig("outputs/area_price.png")
plt.close()

plt.figure()
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Matrix")
plt.savefig("outputs/correlation.png")
plt.close()

# -----------------------
# FEATURES
# -----------------------
X = df[['area','bedrooms','bathrooms','age','location']]
y = df['price']

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -----------------------
# MODEL 1 (Linear)
# -----------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

# -----------------------
# MODEL 2 (Random Forest)
# -----------------------
rf = RandomForestRegressor(n_estimators=100)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# -----------------------
# EVALUATION
# -----------------------
def evaluate(y_test, pred, name):
    print(f"\n{name} RESULTS:")
    print("MAE:", mean_absolute_error(y_test, pred))
    print("RMSE:", mean_squared_error(y_test, pred) ** 0.5)
    print("R2:", r2_score(y_test, pred))
    
    evaluate(y_test, pred_lr, "Linear Regression")
    evaluate(y_test, pred_rf, "Random Forest")
# -----------------------
# ACTUAL VS PREDICTED
# -----------------------
plt.figure()
plt.scatter(y_test, pred_rf)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.savefig("outputs/prediction.png")
plt.close()

print("\nPROJECT COMPLETED 🚀")