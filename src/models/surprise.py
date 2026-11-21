import numpy as np

from models.scikit_model import ScikitModel


class SurpriseModel(ScikitModel):
    def features(self, data: np.ndarray) -> dict:
        return super().features(data)

    def train(self):
        return super().train()
