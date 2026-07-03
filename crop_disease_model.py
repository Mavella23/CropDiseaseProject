import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("crop_disease.csv")

print("Dataset Preview:")
print(df.head())

X = df [
         [
            "LeafColor",
            "SpotsSeverity",
            "WiltingLevel",
            "LeafMoisture",
            "Temperature",
            "Humidity",
            "InsectDamage"
         ]
   ]

y = df ["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
    )
model = RandomForestClassifier(
      n_estimators=100
)

model.fit(X_train, y_train)

print ("Model trained successfully!")

predictions = model.predict(X_test)

accuracy = accuracy_score(
      y_test,
      predictions
  )

print ("Model Accuracy:", accuracy)

new_crop = pd.DataFrame(
    [[5, 2, 1, 5, 31, 55, 1]],
    columns=[
        "LeafColor",
        "SpotsSeverity",
        "WiltingLevel",
        "LeafMoisture",
        "Temperature",
        "Humidity",
        "InsectDamage"
    ]Signing in to github.com...
)

result = model.predict(new_crop)

print("Prediction:", result[0])

cm = confusion_matrix(y_test, predictions)

print("Confusion Matrix:")
print(cm)
