import copy

class NeuralNetwork:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.labels = None
        self.loss = []
        self.layers = []
        self.data_layer = None
        self.loss_layer = None

    #method takes input_tensor and label_tensor from the next function, 
    #then loops over the respective layer, and implements the forward method of that specific layer
    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        self.labels = label_tensor
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        return self.loss_layer.forward(input_tensor, label_tensor)

    #method takes error_tensor from the backward function by passing it the label_tensor from above called forward function, 
    #then loops over the respective layer, and implements the backward method of that specific layer
    def backward(self):
        error_tensor = self.loss_layer.backward(self.labels)

        # Backpropagate the error through the layers
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)
        

    #method called to append the layers, if layer is trainable, optimizer is updated
    def append_layer(self, layer):
        if layer.trainable:
            layer.optimizer = copy.deepcopy(self.optimizer) #this means that each layer will have the same but an independent 
                                                            #value for optimizer
        self.layers.append(layer)

    #method called to train the layers based on the number of iterations
    def train(self, iterations):
        for _ in range(iterations):
            loss = self.forward()
            self.loss.append(loss)
            self.backward()

    #method called to test the forward method of the layers by providing the input_tensor
    def test(self, input_tensor):
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        return input_tensor

