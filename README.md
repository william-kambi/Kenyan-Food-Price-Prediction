# Kenyan-Food-Price-Prediction
---
![kenyan food price prediction](./Images/Kenyan%20Food%20Price%20Prediction%20.png)
## Table of Contents
1. [Problem Description](#problem-description)
2. [Data Processing](#data-processing)
3. [Model Training](#model-training)
4. [Deployment](#deployment)
5. [Dependencies and Environment Setup](#dependencies-and-environment-setup)
6. [Containerization](#containerization)
7. [Cloud Deployment](#cloud-deployment)
8. [Reproducibility](#reproducibility)

---

## Problem Description

Food prices in Kenya differ widely between markets and change with seasons, supply shocks and inflation. This project predicts the monthly **price (KES) of a food item at a given market** and serves the model as a web service.

Households and traders can use it to plan purchases, and county planners and aid agencies can use it to budget and to spot unusual prices.

## Data Processing

The data (`kenya_food_prices.csv`) holds monthly market prices from January 2006 to November 2026, from the [WFP food prices for Kenya](https://data.humdata.org/dataset/wfp-food-prices-for-kenya) dataset.

- **Cleaning:** non-food rows removed, one market's missing location filled, units converted to a common base (kg, litre, piece) and price entry errors removed.
- **Exploratory Data Analysis (EDA)** and feature importance analysis.
- **Feature engineering**, using earlier months only:
  - `log_ref`: log of the recent national price of the item.
  - `market_gap`: how far the market has recently been above or below the national price.
- **One-hot encoding** of categorical variables with `DictVectorizer`.
- **Target:** the difference between the log unit price and `log_ref`. This is a regression problem.

## Model Training

The data is split by date: train up to 2024, validate on 2025, test on 2026. The metric is RMSE on the log price (lower is better).

| Model | Validation RMSE |
|---|---|
| Baseline: recent national price | 0.227 |
| Decision tree | 0.198 |
| Ridge regression | 0.194 |
| Random forest | 0.193 |
| **XGBoost (final)** | **0.192** |

The final model (`eta=0.1`, `max_depth=5`, `min_child_weight=1`, 192 rounds) is trained on data up to 2025 and scores **0.192** on 2026.

**Limitations:** market coverage is uneven, sudden shocks are not visible in past prices, and the model should be retrained when new data arrives.

## Deployment

The model is served with Flask through a `/predict` endpoint.

### Testing the Service

1. Clone the repository:
   ```bash
   git clone https://github.com/Bruce2Cluny191/Kenyan-Food-Price-Prediction.git
   cd Kenyan-Food-Price-Prediction
   ```
2. Install the dependencies:
   ```bash
   pip install uv
   uv sync
   ```
3. Run the service:
   ```bash
   uv run python predict.py
   ```
4. In a second terminal, send a request:
   ```bash
   uv run python predict-test.py local
   ```

The script picks one of two examples at random: a real 2026 record for bananas, and a made-up case where the same market has been more expensive than usual. Run it a few times to see both.

| Example | Predicted price |
|---|---|
| Real record (actual price KES 20) | KES 20.70 |
| Made-up, pricier market | KES 22.21 |

![Local test](./Images/local%20testing.png)

The request carries the model features:

```json
{"commodity": "Bananas", "category": "vegetables and fruits", "pricetype": "Retail",
 "base": "piece", "admin1": "Rift Valley", "market": "Mogadishu (Kakuma)",
 "latitude": 3.72, "longitude": 34.85, "month": 11, "quantity": 1.0,
 "log_ref": 2.995732273553991, "market_gap": 0.0479470120752968, "has_history": 1}
```

## Dependencies and Environment Setup

The environment is managed with `uv` and Python 3.11. Key files:

| File | Purpose |
|---|---|
| `notebook.ipynb` | Cleaning, EDA, model selection and tuning |
| `train.py` | Trains the final model and saves `model.bin` |
| `predict.py` | Flask web service |
| `predict-test.py` | Sends a sample request |
| `pyproject.toml`, `uv.lock` | Dependencies |
| `Dockerfile` | Containerization |

## Containerization

```bash
docker build -t food-price:v1 .
docker run -it --rm -p 9696:9696 food-price:v1
```

Then run `uv run python predict-test.py local` in a second terminal.

![Docker build and run](./Images/Docker-builld%20and%20run.png)

## Cloud Deployment

The service was deployed on AWS Elastic Beanstalk (Docker on Amazon Linux 2023, region `eu-north-1`) and tested at
`http://food-price-env.eba-mmyurjih.eu-north-1.elasticbeanstalk.com/predict`.

### Steps

1. Install the EB CLI (`pip install awsebcli`), then create the application and the environment:
   ```bash
   eb init -p docker food-price --region eu-north-1
   eb create food-price-env --single
   ```
   The file must be named `Dockerfile`, with a capital D, and be committed to Git. To deploy later changes, commit them and run `eb deploy`.

   ![Deployment](./Images/AWS-EB-creating-environment(e).png)

2. Check the environment and copy its CNAME into `CLOUD_HOST` in `predict-test.py`:
   ```bash
   eb status
   ```
   ![Environment status](./Images/AWS-EB-status.png)

3. Test the cloud service:
   ```bash
   uv run python predict-test.py
   ```
   ![Cloud test](./Images/AWS-EB-test.png)

4. Health and monitoring in the AWS console:

   ![Environment health](./Images/AWS-EB-monitoring2.png)

   ![Monitoring](./Images/AWS-EB-monitoring.png)

5. Terminate the environment to stop the charges:
   ```bash
   eb terminate food-price-env
   ```

   ![Environment terminated](./Images/AWS-EB-environment-termination.png)

### Options for Reproducers

The AWS environment has been terminated . Create your own with the steps above, or contact me on [LinkedIn](https://www.linkedin.com/in/chasseur2valeurs/) to relaunch it.

## Reproducibility

1. The dataset is included in the repository.
2. Explore the analysis in `food_prices_notebook.ipynb`.
3. Train the model:
   ```bash
   uv run python train.py
   ```
4. Follow the deployment steps above.