import numpy as np

def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    dis = np.sqrt(np.sum((np.array(a)-np.array(b))**2))
    return dis
