import numpy as np
from Layers.Base import BaseLayer
class SoftMax(BaseLayer):

    def __init__(self):
        super.__init__
        self._last_input = None     #this is initialized to get the value of the last input tensor
        self.trainable = False


    def forward(self, input_tensor):
        #shift is implemented in order to remove instability caused by large exponents 
        shift = input_tensor - np.max(input_tensor, axis=1, keepdims=True)
        #exponent values are calculated 
        exps = np.exp(shift)
        #according to the formula, the above calculated values are then divided by the row-wise sum 
        #having formula -> e^(z)/(row-wise sum of e^z)
        self._last_input = exps / np.sum(exps, axis=1, keepdims=True)
        return self._last_input
    
    def backward(self, error_tensor):
        #according to the formula, the above stored array values are multiplied by difference of 
        #error_Tensor with the row-wise sum
        #having formula -> forward value * (error - row-wise sum(error * forward value))
        return self._last_input * (error_tensor - np.sum(error_tensor * self._last_input, axis=1, keepdims=True))


    