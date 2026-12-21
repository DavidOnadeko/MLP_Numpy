import numpy as np
import matplotlib.pyplot as plt

TRAIN = np.loadtxt("mnist_train.csv", delimiter = ',')
TEST = np.loadtxt("mnist_train.csv", delimiter = ',')


np.seterr(all=None, divide=None, over=None, under=None, invalid='raise')
# print("NAN?:", sum(np.isnan(TRAIN)))
# print("NAN?:", sum(np.isnan(TEST)))

X_test = TEST[:,1:] > TEST[:,1:].mean()
item = (TEST[:,0:1].transpose()).tolist()[0]
item = [int(i) for i in item]
Y_test = np.eye(10)[item]

LEARNING_RATE = 0.1
NUM_EPOCHS = 50
BATCH_SIZE = 300
MAX_MAG = 1
'''
y.T = x.TW + b
y = Wx + b

we'll use transpose notation because its a bit easier to work with conceptually in numpy. a
ll vectors are transposed so x is a row vector always, ie y = xW + b
'''

class DenseLayer:
    def __init__(self, input_dim, output_dim):
        self.W = (np.random.rand(input_dim, output_dim) - .5) * 2
        self.b = (np.random.rand(1, output_dim) - .5) * 2
        self.grad = 0
        self.learning_rate = LEARNING_RATE
    def forward(self, input):
        # print('''DENSE''')
        # print(input)
        # inputmax = max(input.max(), abs(input.min()))

        # # print("DenseLayer Max Input: ", inputmax)

        # input = input/inputmax

        output = input @ self.W + self.b
        self.grad = input.mean(axis = 0, keepdims = True)
        # print(output)
        return output
    def backward(self, input_grad):
        # print(f"""
        # input_grad: {input_grad.shape}
        # self.grad: {self.grad.shape}
        # self.W: {self.W.shape}
        # """)

        derr_W = self.grad.T @ input_grad
        derr_b = input_grad
        derr_x = input_grad @ self.W.T

        if np.linalg.norm(derr_W) > MAX_MAG:
            derr_W = MAX_MAG * derr_W/np.linalg.norm(derr_W)
        if np.linalg.norm(derr_b) > MAX_MAG:
            derr_b = MAX_MAG * derr_b/np.linalg.norm(derr_b)

        # print(f"""
        # derr_W: {derr_W.shape}
        # derr_b: {derr_b.shape}
        # derr_input: {derr_x.shape}
        # # """)
        self.W -= derr_W * self.learning_rate
        self.b -= derr_b * self.learning_rate
        return derr_x

class ReLU:
    def __init__(self):
        self.grad = 0
    def forward(self, input):
        # print('RELU')
        # print(input)
        # inputmax = max(input.max(), abs(input.min()))

        # print("DenseLayer Max Input: ", inputmax)

        # input = input/inputmax
        output = np.maximum(np.zeros(input.shape), input)
        self.grad = (input > np.zeros(input.shape)).mean(axis = 0, keepdims = True)
        # print(output)
        return output
    def backward(self, input_grad):
        # print(f"""
        # input_grad: {input_grad.shape}
        # self.grad: {self.grad.shape}
        # """)
        derr_x = input_grad * self.grad
        return derr_x

class Softmax:
    def __init__(self):
        self.grad = 0
    def forward(self, input):
        # print('''SOFTMAX''')
        # inputmax = max(input.max(), abs(input.min()))

        # print("Softmax Max Input: ", inputmax)ß

        # input = input/inputmax
        try:
            output = np.exp(input)/(np.exp(input).sum(axis = 1, keepdims = True))
        except:
            print (input)
        # print('sof output', output)


        # print(f"""
        #         np.exp(input).sum(axis = 1, keepdims = True): {np.exp(input).sum(axis = 1, keepdims = True).shape}
        #         np.ones((1, input.shape[1])): {np.ones((1, input.shape[1]))}
        #         self.grad: {self.grad.shape}
        #         """)
        self.grad = 1
        return output
    def backward(self,input_grad):
        # print(f"""
        # input_grad: {input_grad.shape}
        # self.grad: {self.grad.shape}
        # """)
        derr_input = input_grad * self.grad
        return derr_input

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

        # print(x)
        vals = np.argmax(x, axis = 1)
        # print(vals)

        self.choices = np.eye(10)[vals]
        # print(self.y_hat)
    def backwards(self, y):
        # print(self.y_hat)
        self.loss = -(np.log(self.y_hat + 1e-8) * y).sum(axis = 1, keepdims = True).mean(axis = 0, keepdims = True).item()
        grad = (self.y_hat - y).mean(axis = 0, keepdims = True)
        for layer in reversed(self.layers):
            # print(type(layer))
            grad = layer.backward(grad)
    def train(self, TRAIN, num_epochs = NUM_EPOCHS, lr = .1, batch_size = BATCH_SIZE):
        LOSS = []
        for epoch in range(num_epochs):
            np.random.shuffle(TRAIN)
            start_index = 0
            for batch in range(int(np.ceil(len(TRAIN)/batch_size))):
                # print(batch)
                if (start_index + batch_size > len(TRAIN)):
                    # X_train = TRAIN[start_index:,1:] / 255.
                    # X_train = TRAIN[start_index:,1:] / 255.
                    X_train = TRAIN[start_index:,1:] > TRAIN[start_index:,1:].mean()
                    item = (TRAIN[start_index:,0:1].transpose()).tolist()[0]
                    item = [int(i) for i in item]
                    Y_train = np.eye(10)[item]
                else:
                    # X_train = TRAIN[start_index:start_index+batch_size,1:] / 255.
                    # X_train = TRAIN[start_index:,1:] > TRAIN[start_index:,1:].mean()
                    X_train = TRAIN[start_index:start_index+batch_size,1:] > TRAIN[start_index:start_index+batch_size,1:].mean()
                    # X_train = TRAIN[start_index:start_index+batch_size,1:]
                    item = (TRAIN[start_index:start_index+batch_size,0:1].transpose()).tolist()[0]
                    item = [int(i) for i in item]
                    Y_train = np.eye(10)[item]
                self.forward(X_train)
                self.backwards(Y_train)
                # if batch == 10:
                #     return
            print ('Loss: ', self.loss)
            LOSS.append(float(self.loss))
        plt.plot(range(len(LOSS)), LOSS)
        plt.show()
                # break
    def test(self, X, Y):
        correct = 0
        self.forward(X)
        for i in range(len(Y)):
            if np.all(Y[i] == self.choices[i]):
                correct += 1
        return correct/len(Y)



layers = [
    DenseLayer(len(X_test[0]), 10),
    ReLU(),
    DenseLayer(10, 10),
    ReLU(),
    DenseLayer(10, 10),
    ReLU(),
    DenseLayer(10, 10),
    ReLU(),
    DenseLayer(10, 10),
    Softmax()
]

model = Model(layers)

model.train(TRAIN)

# print(model.test(X_test, Y_test))

X_train = TRAIN[:,1:] > TRAIN[:,1:].mean()
item = (TRAIN[:,0:1].transpose()).tolist()[0]
item = [int(i) for i in item]
Y_train = np.eye(10)[item]

print(model.test(X_train, Y_train))
