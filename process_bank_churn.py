
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC = [
    'CreditScore', 'Age', 'Tenure', 'Balance',
    'HasCrCard', 'IsActiveMember', 'EstimatedSalary'
]

CATEGORICAL = ['Geography', 'Gender', 'NumOfProducts']


def scale_numeric(
    df: pd.DataFrame,
    scaler: StandardScaler | None
) -> pd.DataFrame:
    """Масштабування числових ознак."""

    values = df[NUMERIC].copy()

    if scaler is None:
        return values

    return pd.DataFrame(
        scaler.transform(values),
        columns=NUMERIC,
        index=df.index
    )


def encode_categories(
    df: pd.DataFrame,
    encoder: OneHotEncoder
) -> pd.DataFrame:
    """Кодування категоріальних ознак."""

    return pd.DataFrame(
        encoder.transform(df[CATEGORICAL]),
        index=df.index,
        columns=encoder.get_feature_names_out(CATEGORICAL)
    )


def preprocess_new_data(
    raw_df: pd.DataFrame,
    scaler: StandardScaler | None,
    encoder: OneHotEncoder
) -> pd.DataFrame:
    """Попередня обробка нових даних."""

    return pd.concat([
        scale_numeric(raw_df, scaler),
        encode_categories(raw_df, encoder)
    ], axis=1)


def preprocess_data(
    raw_df: pd.DataFrame,
    scaler_numeric: bool = False,
    val_size: float = 0.2,
    random_state: int = 42
) -> tuple[
    pd.DataFrame, pd.Series,
    pd.DataFrame, pd.Series,
    list[str], StandardScaler | None, OneHotEncoder
]:
    """Підготовка тренувальної та валідаційної вибірок."""

    X = raw_df[NUMERIC + CATEGORICAL]
    y = raw_df['Exited'].astype(int)

    train, val, train_targets, val_targets = train_test_split(
        X,
        y,
        test_size=val_size,
        random_state=random_state,
        stratify=y
    )

    scaler = (
        StandardScaler().fit(train[NUMERIC])
        if scaler_numeric else None
    )

    encoder = OneHotEncoder(
        drop='first',
        handle_unknown='ignore',
        sparse_output=False
    )

    encoder.fit(train[CATEGORICAL])

    X_train = preprocess_new_data(train, scaler, encoder)
    X_val = preprocess_new_data(val, scaler, encoder)

    input_cols = X_train.columns.tolist()

    return (
        X_train,
        train_targets,
        X_val,
        val_targets,
        input_cols,
        scaler,
        encoder
    )
