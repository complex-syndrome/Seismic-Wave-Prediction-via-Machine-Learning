from typing import ClassVar

import optuna
from keras import models, optimizers
from keras.layers import (
    LSTM,
    BatchNormalization,
    Convolution1D,
    Dense,
    Dropout,
    Flatten,
    Input,
)

from models.keras_nn import KerasNN


class CNNModel(KerasNN):
    # As it has LSTM layers, this is considered a CNN-LSTM model, too late to realise this, but will add it into docs
    params: ClassVar[dict] = {
        "lstm_units": 128,
        "conv_filters": 128,
        "dense_units": 64,
        "dropout": 0.0,
        "learning_rate": 0.008,
        "clf_weight": 1.0,
        "batch_size": 256,
    }

    def _suggest(self, trial: optuna.Trial) -> dict:
        return {
            "lstm_units": trial.suggest_categorical("lstm_units", [32, 64, 128, 256]),
            "conv_filters": trial.suggest_categorical("conv_filters", [32, 64, 128]),
            "dense_units": trial.suggest_categorical("dense_units", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "clf_weight": trial.suggest_float("clf_weight", 0.1, 5.0, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }

    def _make_model(self, X, params: dict | None = None):
        p = {**CNNModel.params, **(params or self.lazy_load_study().best_params)}
        f = p["conv_filters"]

        inp = Input(shape=(1, X.shape[1]))
        x = BatchNormalization()(inp)
        x = LSTM(p["lstm_units"], return_sequences=True)(x)

        for filters in (f, int(f * 0.66), f // 2):  # 128, 84, 64 by default
            x = Convolution1D(filters, 2, activation="relu", padding="same")(x)
        x = Flatten()(x)

        for units in (p["dense_units"], p["dense_units"] // 2):
            x = Dense(units, activation="relu")(x)
            if p["dropout"] > 0:
                x = Dropout(p["dropout"])(x)

        x = Dense(64, activation="relu")(x)
        x = Dense(32, activation="relu")(x)

        ttf = Dense(1, activation="relu", name="regressor")(x)
        classifier = Dense(1, activation="sigmoid", name="classifier")(x)

        model = models.Model(inputs=inp, outputs=[ttf, classifier])
        model.compile(
            optimizer=optimizers.Nadam(learning_rate=p["learning_rate"]),
            loss={"regressor": "mae", "classifier": "binary_crossentropy"},
            loss_weights={"regressor": 8, "classifier": 1},
            metrics={"regressor": "mae"},
        )
        return model
