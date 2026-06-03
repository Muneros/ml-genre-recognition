import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

def train_rf(csv_path="data/dataset.csv", model_name="model/rf_model.pkl"):
    print("Reading data...")
    df = pd.read_csv(csv_path)
    
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Random forrest training")
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    clf.fit(X_train_scaled, y_train)
    
   
    y_pred = clf.predict(X_test_scaled)
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    joblib.dump(clf, model_name)
    joblib.dump(scaler, "model/scaler.pkl")
    joblib.dump(le, "model/label_encoder.pkl")
    print("Saved")

if __name__ == "__main__":
    train_rf()