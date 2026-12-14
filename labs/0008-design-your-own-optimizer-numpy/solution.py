import numpy as np

def optimizer_step(param, grad, state, lr):
    '''
    Update a parameter using its gradient.
    
    Args:
        param: numpy array - current parameter values (any shape)
        grad: numpy array - gradient of loss w.r.t. param (same shape)
        state: dict - persists between calls, use to store any needed values
                      Example: state = {'step': 5, 'momentum': np.array([...])}
                      First call: state = {} (empty dict)
        lr: float - learning rate
    
    Returns:
        new_param: numpy array - updated parameter (must be same shape as param)
        state: dict - updated state dictionary
    '''

    if state.get('momentum') is None:
        state['momentum'] = np.zeros_like(grad)
    if state.get('gama') is None:
        state['gama'] = 0.9
    if state.get('vt') is None:
        state['vt'] = np.zeros_like(grad)
    if state.get('yita') is None:
        state['yita'] = 0.98
    if state.get('eps') is None:
        state['eps'] = 1e-6
    
    state["momentum"] = state['gama'] * state["momentum"] + (1.0 - state['gama']) * grad
    state['vt'] = state['vt'] * state['yita'] + (1.0 - state['yita']) * grad ** 2
    new_param = param - lr / (np.sqrt(state['vt']) + state['eps']) * state["momentum"] 

    return new_param, state
