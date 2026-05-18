from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = float(request.form['age'])
        gender = float(request.form['gender'])
        height = float(request.form['height'])
        weight = float(request.form['weight'])
        duration = float(request.form['duration'])
        heart_rate = float(request.form['heart_rate'])
        body_temp = float(request.form['body_temp'])

        features = np.array([[age, gender, height, weight, duration, heart_rate, body_temp]])

        prediction = model.predict(features)[0]

        return render_template('index.html',
                               prediction_text=f"🔥 Calories Burned: {prediction:.2f}")

    except Exception as e:
        return render_template('index.html',
                               prediction_text="Error in input values")

if __name__ == "__main__":
    app.run(debug=True)