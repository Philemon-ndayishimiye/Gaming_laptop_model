import pandas as pd

df = pd.read_csv("gaming_laptops_2026_q1.csv")

print(df.head())
print(df.info())
print(df.describe())

print(df.isnull().sum())

df = df.dropna()
df["total_sales"] = df["price"]

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

object_cols = df.select_dtypes(include=['object']).columns


cols_to_drop = ['title', 'description', 'breadCrumbs']

for col in object_cols:
    if col in cols_to_drop:

        continue
    else:

        df[col] = le.fit_transform(df[col])
df = df.drop(columns=cols_to_drop, errors='ignore')

y = df["price"]
X = df.drop(["price", "total_sales"], axis=1)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

from sklearn.metrics import mean_squared_error

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

from sklearn.metrics import r2_score
print("R² Score:", r2_score(y_test, y_pred))


print(model.predict(X_test[:5]))

import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(data=df, x="brand")
plt.show()

sns.heatmap(df.corr(), annot=True)
plt.show()
