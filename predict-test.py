import random
import sys

import requests


CLOUD_HOST = "food-price-env.eba-mmyurjih.eu-north-1.elasticbeanstalk.com"

# Environment check
if (len(sys.argv) > 1 and sys.argv[1] == "local") or not CLOUD_HOST:
    host = "127.0.0.1:9696"
else:
    host = CLOUD_HOST
url = f"http://{host}/predict"
print(f"Using endpoint {url}\n")

# Food price data
items = [
    {
        'commodity': 'Bananas',
        'category': 'vegetables and fruits',
        'pricetype': 'Retail',
        'base': 'piece',
        'admin1': 'Rift Valley',
        'market': 'Mogadishu (Kakuma)',
        'latitude': 3.72,
        'longitude': 34.85,
        'month': 11,
        'quantity': 1.0,
        'log_ref': 2.995732273553991,
        'market_gap': 0.0479470120752968,
        'has_history': 1
    },
    {
        'commodity': 'Bananas',
        'category': 'vegetables and fruits',
        'pricetype': 'Retail',
        'base': 'piece',
        'admin1': 'Rift Valley',
        'market': 'Mogadishu (Kakuma)',
        'latitude': 3.72,
        'longitude': 34.85,
        'month': 11,
        'quantity': 1.0,
        'log_ref': 2.995732273553991,
        'market_gap': 0.3,
        'has_history': 1
    }
]

# request prediction
try:
    selected_item = random.choice(items)
    response = requests.post(url, json=selected_item)
    response.raise_for_status()  # HTTP errors management
    print(f"Item: {selected_item}")
    print(f"Prediction: {response.json()}")
except requests.exceptions.RequestException as e:
    print(f"Request failed: {e}")