from .cut import Cut
import numpy as np
from datetime import datetime

class TrueCut(Cut):
    def __init__(self, params={}, paramfile=""):
        super().__init__()
        self.name = "TrueCut"
        self.fieldname = "cut_true"
        self.desc = "A cut that returns all True"
        self.version = "0.1.0"
        # self.reset()
        # self.set(paramfile)
        # self.update(params)
    
    def _get(self, d, l, p):
        out = np.ones(l, bool)
        return out
    
class FalseCut(Cut):
    def __init__(self, params={}, paramfile=""):
        super().__init__()
        self.name = "FalseCut"
        self.fieldname = "cut_false"
        self.desc = "A cut that returns all False"
        self.version = "0.1.0"
        # self.reset()
        # self.set(paramfile)
        # self.update(params)
    
    def _get(self, d, l, p):
        out = np.zeros(l, bool)
        return out
    
class RandomCut(Cut):
    def __init__(self, params={}, paramfile=""):
        super().__init__()
        self.name = "RandomCut"
        self.fieldname = "cut_random"
        self.desc = "A cut that returns random True/False"
        self.version = "0.1.0"

        self.needed_params = ['seed', 'true_fraction']
        self.default_params = {
            'seed': datetime.now().microsecond,
            'true_fraction': 0.5
        }
        self.reset()
        self.set(paramfile)
        self.update(params)
    
    def _get(self, d, l, p):
        rng = np.random.default_rng(p['seed'])
        ivs = rng.random(l)
        frac = p['true_fraction']
        out = (ivs < frac)
        return out

class RangeCut(Cut):
    def __init__(self, params={}, paramfile=""):
        super().__init__()
        self.name = "RangeCut"
        self.fieldname = "cut_range"
        self.desc = "A cut that returns True for values in a range"
        self.version = "0.1.0"

        self.needed_params = ['field', 
                              'range_min', 
                              'range_max', 
                              'range_min_inclusive', 
                              'range_max_inclusive']
        self.default_params = {
            'range_min': 0,
            'range_max': 1,
            'range_min_inclusive': True,
            'range_max_inclusive': False
            # Same as range(), or numpy.digitize() default
        }
        self.reset()
        self.set(paramfile)
        self.update(params)
    
    def _get(self, d, l, p):
        d = self.data[p['field']]
        out = (d > p['range_min'])
        out &= (d < p['range_max'])
        if p['range_min_inclusive']:
            out |= (d == p['range_min'])
        if p['range_max_inclusive']:
            out |= (d == p['range_max'])
        return out
    