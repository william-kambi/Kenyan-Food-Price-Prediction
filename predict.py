import pickle

import numpy as np
from flask import Flask, request, jsonify
import xgboost as xgb

with open('model.bin', 'rb') as f_in:
    dv, model = pickle.load(f_in)

app = Flask('food-price')


@app.route('/predict', methods=['POST'])
def predict():
    item = request.get_json()
    X = dv.transform([item])
    feature_names = list(dv.get_feature_names_out())
    dX = xgb.DMatrix(X, feature_names=feature_names)
    y_pred = model.predict(dX)[0]
    price = np.exp(item['log_ref'] + y_pred) * item['quantity']
    result = {
        'predicted_price_kes': round(float(price), 2)
    }
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)