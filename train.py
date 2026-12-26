import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer

# Parameters

eta = 0.1
max_depth = 5
min_child_weight = 1
num_boost_round = 192

# Data preparation

# unit label -> (quantity, base unit)
UNITS = {
    "KG": (1, "kg"), "90 KG": (90, "kg"), "50 KG": (50, "kg"), "64 KG": (64, "kg"),
    "13 KG": (13, "kg"), "126 KG": (126, "kg"), "200 G": (0.2, "kg"), "400 G": (0.4, "kg"),
    "L": (1, "l"), "500 ML": (0.5, "l"),
    "Unit": (1, "piece"), "Head": (1, "head"), "Bunch": (1, "bunch"),
}

ITEM = ["commodity", "pricetype", "base"]
FEATURES = [
    "commodity", "category", "pricetype", "base", "admin1", "market",
    "latitude", "longitude", "month", "quantity", "log_ref", "market_gap", "has_history",
]


def drop_non_food(df):
    """Fuel rows are not food, so they are out of scope."""
    return df[df.category != "non-food"].copy()


def fill_locations(df):
    """Only Hola (Tana River) lacks location fields; fill them from its known position."""
    df = df.copy()
    hola = df.market == "Hola (Tana River)"
    values = {"admin1": "Coast", "admin2": "Tana River", "latitude": -1.50, "longitude": 40.03}
    for column, value in values.items():
        df.loc[hola & df[column].isna(), column] = value
    return df


def flag_price_errors(df, factor=3.5):
    """True where a price is over `factor` times above or below its item's yearly median."""
    keys = ["commodity", "unit", "pricetype", df.date.dt.year]
    ratio = df.price / df.groupby(keys).price.transform("median")
    return (ratio > factor) | (ratio < 1 / factor)


def normalise_units(df):
    """Express every price per kg, litre, piece, head or bunch."""
    df = df.copy()
    unknown = set(df.unit) - set(UNITS)
    if unknown:
        raise ValueError(f"Unknown units: {unknown}")
    df["quantity"] = df.unit.map(lambda u: UNITS[u][0]).astype(float)
    df["base"] = df.unit.map(lambda u: UNITS[u][1])
    df["log_price"] = np.log(df.price / df.quantity)
    df["month"] = df.date.dt.month
    df["month_id"] = df.date.dt.year * 12 + df.date.dt.month - 1
    return df


def add_history_features(df):
    """Add features that use only months strictly before each row's month.

    log_ref    : national median log unit price of the item over the last 3 months
                 (12 months if the last 3 are empty)
    market_gap : how far this market's last 3 observations (within 12 months)
                 sat above or below the national reference of their time
    """
    reference = {}
    for key, group in df.groupby(ITEM):
        months, prices = group.month_id.to_numpy(), group.log_price.to_numpy()
        for t in np.unique(months):
            for window in (3, 12):
                past = prices[(months < t) & (months >= t - window)]
                past = past[~np.isnan(past)]
                if len(past):
                    reference[(*key, t)] = np.median(past)
                    break

    df = df.copy()
    keys = zip(df.commodity, df.pricetype, df.base, df.month_id)
    df["log_ref"] = [reference.get(k, np.nan) for k in keys]
    df = df.dropna(subset=["log_ref"])

    gap = pd.Series(np.nan, index=df.index)
    for _, group in df.groupby(["market", *ITEM]):
        group = group.sort_values("month_id")
        months = group.month_id.to_numpy()
        observed = (group.log_price - group.log_ref).to_numpy()
        for index, t in zip(group.index, months):
            past = observed[(months < t) & (months >= t - 12)]
            if len(past):
                gap[index] = past[-3:].mean()

    df["has_history"] = gap.notna().astype(int)
    df["market_gap"] = gap.fillna(0.0)
    df["target"] = df.log_price - df.log_ref
    return df


def to_dicts(df):
    return df[FEATURES].to_dict(orient="records")


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


df = pd.read_csv("kenya_food_prices.csv")

# Some downloads carry a second header row of tags such as "#date"
df = df[~df['date'].astype(str).str.startswith('#')].reset_index(drop=True)
df['date'] = pd.to_datetime(df['date'])
for column in ['latitude', 'longitude', 'price', 'usdprice']:
    df[column] = pd.to_numeric(df[column])

df = drop_non_food(df)
df = fill_locations(df)
df = df[~flag_price_errors(df)].copy()
df = normalise_units(df).reset_index(drop=True)
df = add_history_features(df).reset_index(drop=True)

year = df.date.dt.year
df_full_train = df[year < 2026].reset_index(drop=True)
df_test = df[year == 2026].reset_index(drop=True)

y_full_train = df_full_train.target.values
y_test = df_test.target.values

# Train XGBoost

dv = DictVectorizer(sparse=False)
X_full_train = dv.fit_transform(to_dicts(df_full_train))
X_test = dv.transform(to_dicts(df_test))

feature_names = list(dv.get_feature_names_out())
dfulltrain = xgb.DMatrix(X_full_train, label=y_full_train,
                         feature_names=feature_names)
dtest = xgb.DMatrix(X_test, feature_names=feature_names)

xgb_params = {
    'eta': eta,
    'max_depth': max_depth,
    'min_child_weight': min_child_weight,

    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',

    'seed': 39,
    'nthread': 1,
    'verbosity': 1
}

model = xgb.train(xgb_params, dfulltrain, num_boost_round=num_boost_round)

# Evaluate the final model

y_pred = model.predict(dtest)
print(f"Test RMSE: {rmse(y_test, y_pred):.4f}")

# Saving the model to pickle
with open('model.bin', 'wb') as f_out:
    pickle.dump((dv, model), f_out)

print("Model has been saved to 'model.bin'")
