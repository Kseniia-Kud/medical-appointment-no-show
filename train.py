"""Train the final no-show model and save it to model.bin.

Steps: load the data (downloaded once and cached in data/), clean it, split it,
train the best model found in notebook.ipynb, evaluate it on a held-out test set and save it.

Usage:  python train.py
"""
import os
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from features import FEATURES, build_features, to_records

DATA_PATH = Path(os.getenv('DATA_PATH', 'data/medical_appointments.csv'))
MODEL_PATH = Path(os.getenv('MODEL_PATH', 'model.bin'))
OPENML_DATA_ID = 43439   # "Medical Appointment No Shows" on OpenML

# Best configuration from the RandomizedSearchCV in notebook.ipynb
RF_PARAMS = dict(n_estimators=100, max_depth=18, min_samples_leaf=11,
                 max_features=0.3, random_state=1, n_jobs=-1)
# Decision threshold chosen in the notebook from out-of-fold predictions (best F1 for no-shows)
THRESHOLD = 0.24


def load_data():
    """Read the cached CSV, or download the dataset from OpenML on the first run."""
    if DATA_PATH.exists():
        print(f'Reading {DATA_PATH}')
        return pd.read_csv(DATA_PATH)

    from sklearn.datasets import fetch_openml
    print('Downloading the dataset from OpenML ...')
    raw = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True).frame
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(DATA_PATH, index=False)
    print(f'Saved a copy to {DATA_PATH}')
    return raw


def clean_data(raw):
    """Same cleaning as in the notebook. Returns model features and the 0/1 target."""
    df = raw.copy()
    df.columns = df.columns.str.lower().str.replace('-', '_')
    target = (df['no_show'] == 'Yes').astype(int)

    features = build_features(df)
    keep = (features['age'] >= 0) & (features['age'] <= 110) & (features['days_wait'] >= 0)
    print(f'Removed {(~keep).sum()} rows with an impossible age (<0 or >110) or '
          f'an appointment earlier than the booking')
    return features[keep], target[keep]


def main():
    raw = load_data()
    features, target = clean_data(raw)
    print(f'{len(features)} appointments, {target.mean():.1%} no-shows')

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=1, stratify=target)

    model = Pipeline([
        ('dv', DictVectorizer(sparse=False)),
        ('clf', RandomForestClassifier(**RF_PARAMS)),
    ])
    print('Training the random forest ...')
    model.fit(to_records(X_train), y_train.values)

    proba = model.predict_proba(to_records(X_test))[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    metrics = {
        'test_roc_auc': roc_auc_score(y_test, proba),
        'precision': precision_score(y_test, pred, zero_division=0),
        'recall': recall_score(y_test, pred),
        'flagged_share': float(pred.mean()),
    }
    print(f"Test ROC AUC: {metrics['test_roc_auc']:.3f}")
    print(f"At threshold {THRESHOLD}: precision {metrics['precision']:.2f}, "
          f"recall {metrics['recall']:.2f}, flagged {metrics['flagged_share']:.0%} of appointments")

    artifact = {'model': model, 'threshold': THRESHOLD, 'features': FEATURES, 'metrics': metrics}
    with MODEL_PATH.open('wb') as f:
        pickle.dump(artifact, f)
    print(f'Model saved to {MODEL_PATH}')


if __name__ == '__main__':
    main()
