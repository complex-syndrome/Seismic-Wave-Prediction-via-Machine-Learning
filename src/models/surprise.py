import numpy as np

from models.base_model import BaseModel


class SurpriseModel(BaseModel):
    def features(self, data: np.ndarray) -> dict:
        return super()._features(data)

    def train(self):
        return super().train()

    def plot(self):
        return super()._plot()
