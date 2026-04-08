student_prediction.py
# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load Dataset
# Create sample dataset (you can replace with CSV later)
data = {
    'study_hours': [2, 3, 5, 7, 1, 4, 6, 8, 2.5, 3.5],
    'attendance': [60, 70, 80, 90, 50, 75, 85, 95, 65, 72],
    'previous_score': [50, 60, 65, 80, 45, 70, 75, 85, 55, 68],
    'final_score': [55, 65, 70, 85, 50, 72, 80, 90, 60, 75]
}

df = pd.DataFrame(data)

print("Dataset:\n", df)

# Step 2: Define Features and Target
X = df[['study_hours', 'attendance', 'previous_score']]
y = df['final_score']

# Step 3: Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict
y_pred = model.predict(X_test)

# Step 6: Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Step 7: Compare Actual vs Predicted
result = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})

print("\nComparison:\n", result)

# Step 8: Predict New Student Performance
print("\nEnter student details:")
study_hours = float(input("Study Hours: "))
attendance = float(input("Attendance (%): "))
previous_score = float(input("Previous Score: "))

new_data = np.array([[study_hours, attendance, previous_score]])
prediction = model.predict(new_data)

print("\nPredicted Final Score:", prediction[0])
