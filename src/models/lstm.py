from typing import ClassVar

import keras
from keras.layers import LSTM, BatchNormalization, Dense, Dropout, Input
from optuna import Trial

from models.keras_nn import KerasNN


class LSTMModel(KerasNN):
    params: ClassVar[dict] = {
        "lstm_units": 128,
        "dense_units": 64,
        "dropout": 0.0,
        "learning_rate": 0.008,
        "clf_weight": 1.0,
        "batch_size": 256,
    }

    def _make_model(self, X, params: dict | None = None):
        p = {**LSTMModel.params, **(params or self.lazy_load_study().best_params)}

        inp = Input(shape=(1, X.shape[1]))
        x = BatchNormalization()(inp)
        x = LSTM(p["lstm_units"], return_sequences=True)(x)
        x = LSTM(p["lstm_units"] // 2)(x)  # 128 -> 64 by default
        for units in (p["dense_units"], p["dense_units"] // 2):
            x = Dense(units, activation="relu")(x)
            if p["dropout"] > 0:
                x = Dropout(p["dropout"])(x)

        ttf = Dense(1, activation="relu", name="regressor")(x)
        clf = Dense(1, activation="sigmoid", name="classifier")(x)

        model = keras.models.Model(inputs=inp, outputs=[ttf, clf])
        model.compile(
            optimizer=keras.optimizers.Nadam(learning_rate=p["learning_rate"]),
            loss={"regressor": "mae", "classifier": "binary_crossentropy"},
            loss_weights={"regressor": 8, "classifier": p["clf_weight"]},
            metrics={"regressor": "mae"},
        )
        return model

    def _suggest(self, trial: Trial) -> dict:
        return {
            "lstm_units": trial.suggest_categorical("lstm_units", [32, 64, 128, 256]),
            "dense_units": trial.suggest_categorical("dense_units", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "clf_weight": trial.suggest_float("clf_weight", 0.1, 5.0, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        }
