"""A supervised radial basis inverse model for six stroke corrections."""

from dataclasses import dataclass

import numpy as np


@dataclass
class StrokeModel:
  mean: np.ndarray
  scale: np.ndarray
  centers: np.ndarray
  coefficients: np.ndarray
  bias: np.ndarray

  @staticmethod
  def kernel(left, right):
    distance = (left[:, None] - right[None]) ** 2
    return np.exp(-0.85 * np.mean(distance, axis=-1))

  @classmethod
  def fit(cls, features, actions):
    features, actions = np.asarray(features), np.asarray(actions)
    if features.ndim != 2 or len(features) < 2 or actions.shape != (len(features), 6):
      raise ValueError(
        "At least two observed strokes with six correction targets are required"
      )
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 0.035)
    centers = (features - mean) / scale
    kernel = cls.kernel(centers, centers)
    bias = actions.mean(axis=0)
    coefficients = np.linalg.solve(
      kernel + 0.08 * np.eye(len(features)), actions - bias
    )
    return cls(mean, scale, centers, coefficients, bias)

  def predict(self, observation):
    x = (np.asarray(observation) - self.mean) / self.scale
    return self.bias + self.kernel(x[None], self.centers)[0] @ self.coefficients

  def save(self, path):
    np.savez_compressed(path, **vars(self))

  @classmethod
  def load(cls, path):
    with np.load(path, allow_pickle=False) as data:
      return cls(**dict(data))
