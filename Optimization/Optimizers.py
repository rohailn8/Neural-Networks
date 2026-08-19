import numpy as np

class Sgd:
    # print("Hello Sgd")
    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate


    def calculate_update(self, weight_tensor: float, gradient_tensor: float) -> float:
        #Function that calculates updated weight
        updated_weight = weight_tensor - self.learning_rate * gradient_tensor
        return updated_weight