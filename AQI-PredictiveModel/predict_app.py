# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load data
file_path = "C:\\Projects-3M\\data.csv"  # Replace with your CSV file path
data = pd.read_csv(file_path)

# Show first few rows
print("Data Preview:")
print(data.head())

# Step 3: Split data into features and target
X = data.drop("Target", axis=1)  # Features
y = data["Target"]               # Target

# Step 4: Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train Linear Regression model
lin_model = LinearRegression()
lin_model.fit(X_train, y_train)

# Step 6: Predict on test set
y_pred = lin_model.predict(X_test)

# Step 7: Show predictions
print("\nLinear Regression Predictions:")
for i, pred in enumerate(y_pred):
    print(f"Predicted: {pred:.2f}, Actual: {y_test.iloc[i]}")

# Step 8: Visualize Linear Regression results
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()

# Step 9: Train Decision Tree Regressor
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train, y_train)

# Step 10: Plot Decision Tree
plt.figure(figsize=(12,8))
plot_tree(tree_model, feature_names=X.columns, filled=True, rounded=True)
plt.show()
