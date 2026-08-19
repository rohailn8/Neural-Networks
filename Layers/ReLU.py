import numpy as np
from Layers.Base import BaseLayer
class ReLU(BaseLayer): #Rectified Linear Unit

    def __init__(self):
        super.__init__
        self.trainable = False  # ReLU does not have trainable parameters

    #forward function is implemented that takes input_tensor as input and returns the maximum value within the input_tensor
    #according to formula -> f(x) = max(0,x) 
    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        output_tensor = np.maximum(0, input_tensor)
        return output_tensor
    
    #backward function is implemented that takes the error_tensor as input and input_tensor from the above method 
    #checks when the input_tensor value is greater than 0 and multiplies it with the error_tensor to get the gradient
    def backward(self, error_tensor):
        gradient_tensor = error_tensor * (self.input_tensor > 0)
        return gradient_tensor

    