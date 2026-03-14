import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("dataset/ad_fraud_dataset_balanced_100.csv")

# Encode categorical variables
device_encoder = LabelEncoder()
location_encoder = LabelEncoder()

df["device_type"] = device_encoder.fit_transform(df["device_type"])
df["location"] = location_encoder.fit_transform(df["location"])

# Features
X = df[["device_type","click_count","time_between_clicks","location"]]
y = df["fraud"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# Random Forest
rf = RandomForestClassifier()

param_grid = {
    "n_estimators":[50,100,150],
    "max_depth":[None,5,10]
}

grid = GridSearchCV(rf,param_grid,cv=3)
grid.fit(X_train,y_train)

model = grid.best_estimator_

# Evaluate
pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,pred))
print(classification_report(y_test,pred))

# Save model
pickle.dump(model,open("models/model.pkl","wb"))
pickle.dump(device_encoder,open("models/device_encoder.pkl","wb"))
pickle.dump(location_encoder,open("models/location_encoder.pkl","wb"))

print("Model saved")