"""Feature engineering shared by train.py and predict.py.

Both the training script and the web service build the model input with
`build_features`, so the features can never drift apart between training and serving.
"""
import pandas as pd

NUMERICAL = ['age', 'days_wait']
CATEGORICAL = ['gender', 'neighbourhood', 'handcap', 'weekday']
BINARY = ['scholarship', 'hipertension', 'diabetes', 'alcoholism', 'sms_received']
FEATURES = NUMERICAL + CATEGORICAL + BINARY


def _to_day(series):
    """Parse timestamps (ISO strings, with or without 'Z') and keep only the calendar day."""
    return pd.to_datetime(series, utc=True).dt.tz_localize(None).dt.normalize()


def build_features(df):
    """Turn raw appointment columns into the model features.

    Expected columns: scheduledday, appointmentday, age, gender, neighbourhood, handcap,
    scholarship, hipertension, diabetes, alcoholism, sms_received.
    """
    scheduled = _to_day(df['scheduledday'])
    appointment = _to_day(df['appointmentday'])

    out = pd.DataFrame(index=df.index)
    out['age'] = df['age'].astype(int)
    out['days_wait'] = (appointment - scheduled).dt.days    # days between booking and appointment
    out['gender'] = df['gender'].astype(str)
    out['neighbourhood'] = df['neighbourhood'].astype(str)
    out['handcap'] = df['handcap'].astype(int).astype(str)   # 0-4, treated as a category
    out['weekday'] = appointment.dt.day_name()
    for col in BINARY:
        out[col] = df[col].astype(int)
    return out[FEATURES]


def to_records(features_df):
    """The model works on a list of dictionaries (DictVectorizer), one per appointment."""
    return features_df.to_dict(orient='records')
