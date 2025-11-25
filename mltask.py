
# Step 1: Import necessary libraries

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report


# Step 2: Load the CSV file

data = pd.read_csv("C:\\Users\\kowsi\\Downloads\\students.csv")     # <-- use your file name

print("First five rows of dataset:")
print(data.head())


# Step 3: Create target column pass_fail

data["pass_fail"] = data["marks"].apply(lambda x: 1 if x >= 75 else 0)


# Step 4: Drop columns NOT needed for prediction


data = data.drop(["id", "name"], axis=1)


# Step 5: Encode city column (categorical → numeric)

encoder = LabelEncoder()
data["city"] = encoder.fit_transform(data["city"])

print("\nCity Encoding Completed:")
print(data.head())



X = data.drop("pass_fail", axis=1)
y = data["pass_fail"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Step 9A: Logistic Regression

log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

log_pred = log_model.predict(X_test_scaled)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, log_pred))
print("\nLogistic Regression Report:")
print(classification_report(y_test, log_pred))


# Step 9B: Decision Tree Classifier

tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)

tree_pred = tree_model.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, tree_pred))
print("\nDecision Tree Report:")
print(classification_report(y_test, tree_pred))


# Step 10: Predict for a new student

new_data = pd.DataFrame({
    "age": [19],
    "marks": [85],
    "city": [encoder.transform(["Bangalore"])[0]]
})

# Logistic Regression Prediction
new_scaled = scaler.transform(new_data)
print("\nLogistic Regression Prediction:", log_model.predict(new_scaled))

# Decision Tree Prediction
print("Decision Tree Prediction:", tree_model.predict(new_data))
