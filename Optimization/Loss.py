import numpy as np

class CrossEntropyLoss:
    def __init__(self):
        self.prediction_tensor = None
        self.labels = None

    def forward(self, prediction_tensor, label_tensor):
        #epsilon defined using built-in function 
        epsilon = np.finfo(prediction_tensor.dtype).eps
        #clip function is used to replace the value of 0 which will produce instability when log is taken. 
        #this function basically assigns value of epsilon if the value of prediction_tensor is less than 
        #epsilon and gives it a vlaue of (1-epsilon) if value is greater than (1-epsilon)
        self.prediction_tensor = np.clip(prediction_tensor, epsilon, 1 - epsilon)
        self.label_tensor = label_tensor

        # Compute cross entropy loss using the formula
        cross_entropy = -np.sum(np.sum(label_tensor * np.log(self.prediction_tensor),axis=1))
        # Outputs loss = 0.0 if the prediction_tensor and label_tensor are equal
        if np.array_equal(prediction_tensor, label_tensor):
            loss = 0.0
        else:
            # Divides the value by the number of values according to the formula
            loss = np.mean(cross_entropy)  # Average over batch
        return loss
    

    def backward(self, label_tensor):
        # Compute gradient of cross entropy loss with respect to prediction_tensor
        epsilon = np.finfo(self.prediction_tensor.dtype).eps
        #according to the formula, calculation is done using the built-in function for epsilon
        return -1*(label_tensor) / (self.prediction_tensor + epsilon)