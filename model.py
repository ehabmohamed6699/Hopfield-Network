import numpy as np
import warnings

class StatesNotFoundException(Exception):
    pass
class StatesSizeMismatchException(Exception):
    pass

class Hopfield:
    def __init__(self, weights=None):
        self.__weights = weights
    def get_weights(self):
        return self.__weights
    def set_weights(self, weights=None):
        self.__weights = weights
        return
    def fit(self, states=[]):
        size = None
        try:
            size = len(states[0])
        except:
            raise StatesNotFoundException('At least one state must be passed to fit the model')
        total_weights = np.zeros(shape=(size, size),dtype=np.float64)
        for state in states:
            if(len(state) != size):
                raise StatesSizeMismatchException('All states must have the same size')
            state = np.where(np.sign(state) == 0, 1, np.sign(state))
            state_weight = np.dot(np.expand_dims(state, axis=1),np.expand_dims(state, axis=0))
            total_weights += state_weight
        if len(states) > 0.14*size:
            warnings.warn('WARNING: number of states used to fit the model is relatively large and can result in spurious states and bad results!')
        total_weights -= np.diag(np.diag(total_weights))
        self.set_weights(total_weights / size)
        print('Model fitted successfully!')
        return
    def __generate_random_state__(self):
        return np.array([1 if np.random.randint(0,2) % 2 == 0 else -1 for i in range(self.get_weights().shape[0])])
    def predict_single(self, state=None):
        if not state:
            state = self.__generate_random_state__()
        state = np.where(np.sign(state) == 0, 1, np.sign(state))
        for i in range(len(state)):
            condition = np.dot(state, self.get_weights()[i])
            if condition > 0:
                state[i] = int(np.abs(state[i]))
            elif condition < 0:
                state[i] = -int(np.abs(state[i]))
        return state
    def predict(self, states=None):
        if not states:
            return self.predict_single()
        results = []
        for state in states:
            state = np.where(np.sign(state) == 0, 1, np.sign(state))
            for i in range(len(state)):
                condition = np.dot(state, self.get_weights()[i])
                if condition > 0:
                    state[i] = int(np.abs(state[i]))
                elif condition < 0:
                    state[i] = -int(np.abs(state[i]))
            results.append(state)
        return np.array(results)
    