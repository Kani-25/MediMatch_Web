# app.py
from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import re
import os
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, login_user, LoginManager, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from fuzzywuzzy import fuzz
import joblib

# Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Initialize Flask
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Database model
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(20), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# Create DB
with app.app_context():
    db.create_all()

# Load interaction dataset for fuzzy matching
CSV_PATH = "data/interactions.csv"
try:
    df = pd.read_csv(CSV_PATH)
    df['drug_a'] = df['drug_a'].str.strip().str.lower()
    df['drug_b'] = df['drug_b'].str.strip().str.lower()
except FileNotFoundError:
    print(f"Error: {CSV_PATH} not found.")
    df = pd.DataFrame(columns=['drug_a','drug_b','severity','explanation'])

# Load pre-trained ML models
model = joblib.load("drug_ml_model.pkl")
mlb = joblib.load("mlb.pkl")
le = joblib.load("label_encoder.pkl")

# Routes
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    return redirect(url_for('login'))

@app.route('/home', methods=["GET","POST"])
@login_required
def home():
    results = None
    extracted_text = ""
    found_drugs = []

    if request.method == "POST":
        drugs = []

        # Manual input
        manual_input = request.form.get("manual","").strip()
        if manual_input:
            drugs += [d.strip().lower() for d in manual_input.split(",") if d.strip()]

        # Prescription image
        file = request.files.get("file")
        if file and file.filename != "":
            img = Image.open(file).convert('L')
            img = img.filter(ImageFilter.MedianFilter())
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(2)
            custom_config = r'--oem 3 --psm 6'
            extracted_text = pytesseract.image_to_string(img, config=custom_config)
            clean_text = re.sub(r"[^A-Za-z0-9, ]+", " ", extracted_text)
            words = [w.strip().lower() for w in clean_text.split() if w.strip()]

            # Fuzzy match against dataset drugs
            all_drugs = list(set(df['drug_a'].str.lower().tolist() + df['drug_b'].str.lower().tolist()))
            for word in words:
                for drug in all_drugs:
                    if fuzz.ratio(drug, word) >= 70:
                        if drug not in drugs:
                            drugs.append(drug)

        # Remove duplicates
        drugs = list(set(drugs))
        found_drugs = drugs

        # Check interactions using dataset first
        findings = []
        for i in range(len(drugs)):
            for j in range(i+1, len(drugs)):
                a,b = sorted([drugs[i],drugs[j]])
                match = df[(df["drug_a"].str.lower()==a) & (df["drug_b"].str.lower()==b)]
                if not match.empty:
                    findings.append({
                        "drug_1": a,
                        "drug_2": b,
                        "severity": match.iloc[0]["severity"],
                        "explanation": match.iloc[0]["explanation"],
                    })
                else:
                    # If not in dataset, predict using ML model
                    pair_features = mlb.transform([[a,b]])
                    pred = model.predict(pair_features)
                    severity_pred = le.inverse_transform(pred)[0]
                    findings.append({
                        "drug_1": a,
                        "drug_2": b,
                        "severity": severity_pred,
                        "explanation": "Predicted by AI/ML model"
                    })

        results = findings

    return render_template("index.html", results=results, text=extracted_text, found_drugs=found_drugs)

# Registration
@app.route("/register", methods=["GET","POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method=="POST":
        username = request.form.get("username")
        password = request.form.get("password")
        user = User.query.filter_by(username=username).first()
        if user:
            flash("Username already exists.")
            return redirect(url_for('register'))
        new_user = User(username=username)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash("Registration successful!")
        return redirect(url_for('login'))
    return render_template("register.html")

# Login
@app.route("/login", methods=["GET","POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method=="POST":
        username = request.form.get("username")
        password = request.form.get("password")
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            flash("Logged in successfully!")
            next_page = request.args.get('next')
            return redirect(next_page or url_for('home'))
        else:
            flash("Invalid username or password.")
            return redirect(url_for('login'))
    return render_template("login.html")

# Logout
@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(debug=True)
