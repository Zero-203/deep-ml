from tinygrad import Tensor
from tinygrad.nn.optim import Optimizer

class MyOptimizer(Optimizer):
    """
    Design your own tinygrad optimizer.
    - You can base it on SGD, RMSProp, Adam, or invent something new.
    - Must subclass tinygrad.nn.optim.Optimizer.
    - Implement schedule_step() returning the list of Tensors to realize.
    """
    def __init__(self, params, lr= 1e-3):
        super().__init__(params, lr)
        self.rm = []
        for i in range(len(params)):
            self.rm.append(Tensor.zeros_like(params[i]))
        self.sigma = 1e-7

    def schedule_step(self):
        for i in range(len(self.params)):
            self.rm[i].assign(self.rm[i] + self.params[i].grad ** 2)
            self.params[i].assign(self.params[i] - self.lr * self.params[i].grad / (Tensor.sqrt(self.rm[i]) + self.sigma))
        return self.params
