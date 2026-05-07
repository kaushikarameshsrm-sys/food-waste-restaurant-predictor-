from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('model/food_waste_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    week = float(request.form['week'])
    checkout_price = float(request.form['checkout_price'])
    base_price = float(request.form['base_price'])
    num_orders = float(request.form['num_orders'])

    features = np.array([[week, checkout_price, base_price, num_orders]])
    prediction = model.predict(features)

    return render_template('index.html', prediction_text=f"Predicted Food Waste: {prediction[0]:.2f}")

if __name__ == "__main__":
    app.run(debug=True)