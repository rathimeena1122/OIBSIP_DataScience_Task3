import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("Advertising.csv")

# STEP 3: Remove unwanted column
data = data.drop(columns=["Unnamed: 0"])

# STEP 4: Show data
print("First 5 rows:\n", data.head())

# STEP 5: Check data info
print("\nInfo:\n")
print(data.info())

print("\nMissing values:\n", data.isnull().sum())

# STEP 6: Visualization
sns.pairplot(data)
plt.show()

# STEP 7: Features and target
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# STEP 8: Split data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 9: Train model
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)

# STEP 10: Prediction
y_pred = model.predict(X_test)

# STEP 11: Evaluate model
from sklearn.metrics import r2_score, mean_squared_error

print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# STEP 12: User input prediction
print("\n--- Predict Your Own Sales ---")

tv = float(input("Enter TV advertising budget: "))
radio = float(input("Enter Radio advertising budget: "))
newspaper = float(input("Enter Newspaper advertising budget: "))

# 🔥 FIXED PART (No warning now)
input_data = pd.DataFrame([[tv, radio, newspaper]],
                          columns=['TV', 'Radio', 'Newspaper'])

prediction = model.predict(input_data)

print("Predicted Sales:", prediction[0])