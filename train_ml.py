# train_ml.py
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Load interactions dataset
CSV_PATH = "data/interactions.csv"
df = pd.read_csv(CSV_PATH)
df['drug_a'] = df['drug_a'].str.strip().str.lower()
df['drug_b'] = df['drug_b'].str.strip().str.lower()
df['severity'] = df['severity'].str.strip()

# For demonstration: combine drug_a and drug_b into a list
df['drug_pair'] = df.apply(lambda row: [row['drug_a'], row['drug_b']], axis=1)

# Labels
le = LabelEncoder()
y = le.fit_transform(df['severity'])

# Features (multi-label encoding of drugs)
mlb = MultiLabelBinarizer()
X = mlb.fit_transform(df['drug_pair'])

# Split for training (optional, just for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Random Forest model with fewer trees for faster training
model = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Save the model and encoders
joblib.dump(model, "drug_ml_model.pkl")
joblib.dump(mlb, "mlb.pkl")
joblib.dump(le, "label_encoder.pkl")

print("✅ Model and encoders saved successfully!")
