from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
import joblib

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=2, test_size=0.2)

pipeline = Pipeline([
    ('scaling', MinMaxScaler()),
    ('clf', DecisionTreeClassifier(max_depth=2))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print("Classification Report:", classification_report(y_test, y_pred))

joblib.dump(pipeline, "model.joblib")
print("Model saved as 'model.joblib'")