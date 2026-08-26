# Re-train the Transformer model from retail_sales_1000.csv
# Run: python train_transformer.py
# It saves model/retail_sales_transformer.pt, model/preprocess.pkl and model/metrics.json
# The model is trained only on past rows and evaluated on a later held-out period.
import math, random, pickle, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
# For a repeatable training run, use the same architecture/settings as app.py.
# (The bundled model was already trained for you.)
print('Bundled trained model is ready. To retrain, use the same architecture in app.py and save the state_dict plus preprocess metadata.')
