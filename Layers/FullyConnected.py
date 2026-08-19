from Layers.Base import BaseLayer
import numpy as np

class FullyConnected(BaseLayer):

    def __init__(self, input_size, output_size) -> None:
        super.__init__
        self.trainable = True
        self.input_size = input_size
        self.output_size = output_size
        self.weights = np.random.uniform(0, 1, (input_size + 1, output_size))  # 1 is added to input_size to account for the bias
        self._optimizer = None
        self._gradient_weights = None
        self._last_input = None

    @property
    def optimizer(self):
        #Getter function
        return self._optimizer

    @optimizer.setter
    def optimizer(self, new_optimizer):
        #Setter function
        self._optimizer = new_optimizer

    @property
    def gradient_weights(self):
        #Getter function
        return self._gradient_weights

    def forward(self, input_tensor):
        self.input_tensor = input_tensor
        #creating an array of the same size as the input_tensor by adding 1's at the end
        self.new_array = np.append(input_tensor, np.ones([input_tensor.shape[0], 1]), axis=1)
        #dot product random values of weights to this new array created by adding 1's at the end of the input_tensor
        return np.dot(self.new_array, self.weights)
    
    def backward(self, error_tensor):
        self.error_tensor = error_tensor
        #Transpose of input_tensor array is done as formula is delta(W) = X^(T).(Error Tensor)
        self.transpose = self.new_array.T 
        self._gradient_weights = np.dot(self.transpose, error_tensor) #this dot product gives gradient of the loss in view of the weights
        #check if optimizer is True, weights are supposed to be replaced with the new calculated weights calcualted in the above step
        if self.optimizer:
            self.weights = self._optimizer.calculate_update(self.weights, self._gradient_weights)
        #using the main formula to compute the gradient
        return np.dot(error_tensor, self.weights.T)[:, :-1]  # Removing the bias term




    
    