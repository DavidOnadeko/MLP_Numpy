import numpy as np
TRAIN = np.loadtxt("mnist_train.csv", delimiter = ',')
TEST = np.loadtxt("mnist_train.csv", delimiter = ',')

# print("NAN?:", sum(np.isnan(TRAIN)))
# print("NAN?:", sum(np.isnan(TEST)))

X_test = TEST[:,1:] / 255.
item = (TEST[:,0:1].transpose()).tolist()[0]
item = [int(i) for i in item]
Y_test = np.eye(10)[item]

'''
y.T = x.TW + b
y = Wx + b

we'll use transpose notation because its a bit easier to work with conceptually in numpy. a
ll vectors are transposed so x is a row vector always, ie y = xW + b
'''

class DenseLayer:
    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim)
        self.b = np.random.randn(1, output_dim)
        self.grad = 0
        self.learning_rate = .1
    def forward(self, input):
        print('''DENSE



        ''')
        print(input)
        output = input @ self.W + self.b
        self.grad = input.mean(axis = 0, keepdims = True)
        print(output)
        return output
    def backward(self, input_grad):
        # print(f"""
        # input_grad: {input_grad.shape}
        # self.grad: {self.grad.shape}
        # self.W: {self.W.shape}
        # """)

        derr_W = self.grad.T @ input_grad.mean(axis = 0, keepdims=True)
        derr_b = input_grad
        derr_input = input_grad @ self.W.T

        # print(f"""
        # derr_W: {derr_W.shape}
        # derr_b: {derr_b.shape}
        # derr_input: {derr_input.shape}
        # """)
        self.W -= derr_W * self.learning_rate
        self.b -= derr_b.mean(axis = 0, keepdims=True) * self.learning_rate
        return derr_input

class ReLU:
    def __init__(self):
        self.grad = 0
    def forward(self, input):
        print('RELU')
        print(input)
        output = np.maximum(np.zeros(input.shape), input)
        self.grad = input > np.zeros(input.shape)
        self.grad = self.grad.mean(axis = 0, keepdims = True)
        print(output)
        return output
    def backward(self, input_grad):
        # print(f"""
        # input_grad: {input_grad.shape}
        # self.grad: {self.grad.shape}
        # """)
        derr_input = input_grad * self.grad
        return derr_input

class Softmax:
    def __init__(self):
        self.grad = 0
    def forward(self, input):
        inputmax = max(input.max(), abs(input.min()))

        print("Softmax Max Input: ", input)

        # input = input/inputmax
        output = np.exp(input)/np.exp(input).sum(axis = 1, keepdims = True)
        print('sof output', output)
        self.grad = np.diag(output) - (output.T @ output)
        return output
    def backward(self,input_grad):
        derr_input = input_grad @ self.grad
        return derr_input

class Model:
    def __init__(self, layers):
        self.layers = layers
        self.loss = np.inf
        self.y_hat = np.array([])
    def forward(self, input):
        x = input
        for layer in self.layers:
            x = layer.forward(x)
        self.y_hat = x
        # print(self.y_hat)
    def backwards(self, y):
        self.loss = np.linalg.norm(y - self.y_hat)
        grad = 2 * (y - self.y_hat)
        for layer in reversed(self.layers):
            # print(type(layer))
            grad = layer.backward(grad)
    def train(self, TRAIN, num_epochs = 20, lr = .1, batch_size = 32):
        for epoch in range(num_epochs):
            np.random.shuffle(TRAIN)
            start_index = 0
            for batch in range(int(np.ceil(len(TRAIN)/batch_size))):
                print(batch)
                if (start_index + batch_size > len(TRAIN)):
                    # X_train = TRAIN[start_index:,1:] / 255.
                    X_train = TRAIN[start_index:,1:]
                    item = (TRAIN[start_index:,0:1].transpose()).tolist()[0]
                    item = [int(i) for i in item]
                    Y_train = np.eye(10)[item]
                else:
                    X_train = TRAIN[start_index:start_index+batch_size,1:] / 255.
                    # X_train = TRAIN[start_index:start_index+batch_size,1:]
                    item = (TRAIN[start_index:start_index+batch_size,0:1].transpose()).tolist()[0]
                    item = [int(i) for i in item]
                    Y_train = np.eye(10)[item]
                self.forward(X_train)
                self.backwards(Y_train)
                # if batch == 0:
                #     return
            print ('Loss: ', self.loss)
                # break

layers = [
    DenseLayer(len(X_test[0]), 3),
    ReLU(),
    DenseLayer(3, 3),
    ReLU(),
    DenseLayer(3, 5),
    ReLU(),
    DenseLayer(5, 10),
    ReLU(),
    DenseLayer(10, 10),
    Softmax()
]

model = Model(layers)

model.train(TRAIN)
