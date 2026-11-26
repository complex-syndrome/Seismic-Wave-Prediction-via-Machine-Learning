import keras
import numpy as np
from keras import models, optimizers
from keras.layers import (
    LSTM,
    BatchNormalization,
    Convolution1D,
    Dense,
    Flatten,
    Input,
)
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from models.base_model import BaseModel
from utils.config import CONFIG
from utils.consts import SEED
from utils.log import log_simple


class CNNModel(BaseModel):
    @staticmethod
    def transform_fn(x) -> np.ndarray:
        x = np.asarray(x, dtype="float32")
        return x.reshape(-1, 1, x.shape[1])  # (samples, timesteps=1, features)

    def __init__(self):
        super().__init__()
        self.transform_fn = CNNModel.transform_fn

    def tune(self):
        return super()._tune()

    def plot(self):
        return super()._plot()

    def gen_model(self, X):
        inp = Input(shape=(1, X.shape[1]))
        x = BatchNormalization()(inp)
        x = LSTM(128, return_sequences=True)(
            x
        )  # LSTM as first layer performed better than Dense.
        x = Convolution1D(128, (2), activation="relu", padding="same")(x)
        x = Convolution1D(84, (2), activation="relu", padding="same")(x)
        x = Convolution1D(64, (2), activation="relu", padding="same")(x)

        x = Flatten()(x)

        x = Dense(64, activation="relu")(x)
        x = Dense(32, activation="relu")(x)

        ttf = Dense(1, activation="relu", name="regressor")(x)
        classifier = Dense(1, activation="sigmoid", name="classifier")(x)

        model = models.Model(inputs=inp, outputs=[ttf, classifier])
        opt = optimizers.Nadam(learning_rate=0.008)
        model.compile(
            optimizer=opt,
            loss={"regressor": "mae", "classifier": "binary_crossentropy"},
            loss_weights={"regressor": 8, "classifier": 1},
            metrics={"regressor": "mae"},
        )
        return model

    def train(self):
        X, y, groups = self.__compute_features()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED
        )

        model = self.gen_model(X_train)

        y_train = np.asarray(y_train, dtype="float32")
        y_test = np.asarray(y_test, dtype="float32")

        log_simple("Training model...", always_print=True)

        X_train, X_test = self.transform_fn(X_train), self.transform_fn(X_test)
        model.fit(
            X_train,
            {"regressor": y_train, "classifier": (y_train < 0.5).astype("float32")},
            validation_data=(
                X_test,
                {"regressor": y_test, "classifier": (y_test < 0.5).astype("float32")},
            ),
            epochs=200,
            batch_size=256,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_regressor_mae",
                    mode="min",
                    patience=20,
                    restore_best_weights=True,
                ),
            ],
            verbose=CONFIG.verbose,
        )

        # Wrap so predict() returns only the TTF output, like the other models
        model = keras.Model(model.input, model.get_layer("regressor").output)

        y_pred_train = model.predict(X_train, verbose=CONFIG.verbose).ravel()
        y_pred_valid = model.predict(X_test, verbose=CONFIG.verbose).ravel()

        log_simple(f"Train MAE: {mean_absolute_error(y_train, y_pred_train):.4f}")
        log_simple(f"Valid MAE: {mean_absolute_error(y_test, y_pred_valid):.4f}")

        self.model = model

    def plot(self):
        return super()._plot()
