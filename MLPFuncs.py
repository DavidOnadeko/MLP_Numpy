import numpy as np
import matplotlib.pyplot as plt



np.seterr(all=None, divide=None, over=None, under=None, invalid='raise')


class DenseLayer:
    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim)
        self.b = np.random.randn(1, output_dim)
        self.grad = 0
        self.lr = 0.1
        self.MaxGradMag = 1
    def forward(self, input):
        output = input @ self.W + self.b
        # self.grad = input.mean(axis = 0, keepdims = True)
        self.grad = input
        return output
    def backward(self, input_grad):
        derr_W = self.grad.T @ input_grad
        derr_b = input_grad.mean(axis = 0, keepdims = True)
        derr_x = input_grad @ self.W.T
        if self.MaxGradMag != None:
            if np.linalg.norm(derr_W) >  self.MaxGradMag:
                derr_W =  self.MaxGradMag * derr_W/np.linalg.norm(derr_W)
            if np.linalg.norm(derr_b) >  self.MaxGradMag:
                derr_b =  self.MaxGradMag * derr_b/np.linalg.norm(derr_b)
        self.W -= derr_W * self.lr
        self.b -= derr_b * self.lr
        return derr_x

class ReLU:
    def __init__(self):
        self.grad = 0
    def forward(self, input):
        output = np.maximum(np.zeros(input.shape), input)
        # self.grad = (input > np.zeros(input.shape)).mean(axis = 0, keepdims = True)
        self.grad = (input > np.zeros(input.shape))
        return output
    def backward(self, input_grad):
        derr_x = input_grad * self.grad
        return derr_x

class DropOut:
    def __init__(self, rate):
        self.rate = rate
        self.testing = False
    def forward(self, input):
        # print(input)
        if self.testing:
            return input

        samples = np.random.choice(len(input[0]), int(len(input[0])*self.rate), replace = False)
        # print(samples)
        output = input
        output[:, samples] = 0

        # print(output)
        return output
    def backward(self, input_grad):
        return input_grad


class CrossEntropySoftmax:
    def __init__(self):
        self.grad = 0
    def forward(self, input):
        try:
            input = input - np.max(input, axis = 1, keepdims = True)
            output = np.exp(input)/(np.exp(input).sum(axis = 1, keepdims = True))
        except Exception as e:
            print (input)
            print(e)
            print(np.exp(input).sum(axis = 1, keepdims = True))
        return output
    def loss(self, y_hat, y):
        # print(len(y))
        loss = -(np.log(y_hat + 1e-8) * y).sum(axis = 1, keepdims = True).sum(axis = 0, keepdims = True).item()
        # print("y_hat: ", y_hat[0])
        # print("y: ", y[0])
        # self.grad = (y_hat - y).mean(axis = 0, keepdims = True)
        self.grad = (y_hat - y)
        return loss

class Model:
    def __init__(self, layers):
        self.layers = layers
        self.loss = np.inf
        self.y_hat = np.array([])
        self.choices = np.array([])

    def forward(self, input):
        x = input
        for layer in self.layers:
            x = layer.forward(x)
        self.y_hat = x
        vals = np.argmax(x, axis = 1)
        self.choices = np.eye(len(x[0]))[vals]

    def backwards(self, y):
        loss_layer = self.layers[-1]
        assert type(loss_layer) == CrossEntropySoftmax, 'No Loss Layer'
        self.loss = loss_layer.loss(self.y_hat, y)
        grad = loss_layer.grad

        for layer in reversed(self.layers[:-1]):
            grad = layer.backward(grad)

    def zero_grad(self):
        for layer in self.layers:
            layer.grad = 0


    # def train(self, TRAIN, num_epochs = 20, batch_size = 32):
    def train(self, X, y, lr = 0.1, num_epochs = 20, batch_size = 32, stochastic = True, onehot = True, plot = True, verbose = False , scheduler = lambda lr,epoch: lr,**kwargs):
        """
            kwargs: MaxGradMag, used for gradient clipping, set to None if you dont want any clipping. The default
            is a magnitude of 1.

        """
        LOSS = []

        ## Passing training parametes to MLP
        for layer in self.layers:
            if type(layer == DenseLayer):
                layer.lr = lr
                if 'MaxGradMag' in kwargs.keys():
                    layer.MaxGradMag = kwargs['MaxGradMag']

            if type(layer == DropOut):
                layer.testing = False


        for epoch in range(num_epochs):

            for layer in self.layers:
                if type(layer == DenseLayer):
                    new_lr = scheduler(layer.lr, epoch)
                    layer.lr = new_lr
            # print("learning_rate: ",new_lr)

            total_loss = 0
            assert len(X) == len(y), "Input and output must have the same number of elements"
            # Boolean Check
            if y.dtype == bool:
                y = y.astype(int)
            if stochastic:
                shuffled_indicies = np.random.permutation(len(X))
                X_train = X[shuffled_indicies]
                y_train = y[shuffled_indicies]
            else:
                X_train = X
                y_train = y
            if onehot:
                y_train.reshape((len(y_train), 1))
                item = y_train.transpose()[0]
                y_train = np.eye(np.max(y_train)+1)[item]

            start_index = 0
            for batch in range(int(np.ceil(len(X_train)/batch_size))):
                if (start_index + batch_size > len(X_train)):
                    X_batch = X_train[start_index:]
                    y_batch = y_train[start_index:]
                else:
                    X_batch = X_train[start_index:start_index+batch_size]
                    y_batch = y_train[start_index:start_index+batch_size]
                self.forward(X_batch)
                self.backwards(y_batch)
                total_loss += float(self.loss)
                self.zero_grad()
            avg_loss = total_loss/len(X_train)
            if verbose:
                print (f"Epoch {epoch} Risk: {avg_loss}")
            LOSS.append(avg_loss)
        if plot:
            fig = plt.figure()
            plt.plot(range(len(LOSS)), LOSS)
            return fig

    def test(self, X, y, onehot = True, num_classes=2):
        for layer in self.layers:
            if type(layer == DropOut):
                layer.testing = True

        if y.dtype == bool:
            y = y.astype(int)
        if onehot:
            y.reshape((len(y), 1))
            item = y.transpose()[0]
            y = np.eye(num_classes)[item]
        correct = 0
        self.forward(X)
        for i in range(len(y)):
            if np.all(y[i] == self.choices[i]):
                correct += 1
        return correct/len(y)
