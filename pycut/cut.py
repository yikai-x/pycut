# the Cut class

import numpy as np
# import inspect
import json
# import os

class Cut:
    """
    The Class for Common Cuts
    """

    def __init__(self):
        # super().__init__()
        self.name = "_cut"
        self.fieldname = "cut_"
        self.desc = "Prototype of any cut, should not be used directly"
        self.version = "0.0.0"

        self.needed_params = []
        self.default_params = {}
        self.paramfile = ""
        self.params = {}
        self.maps = None  # mapping dict
        self.data = {}
        self.length = 0

        pass

    def reset(self):
        """
        **Reset parameters to default values**
        """
        self.params = self.default_params.copy()
        pass
    
    def set(self, paramfile=""):
        """
        **Read from json file and set parameters**
          Pass nothing or empty string to reset parameters to default/previous values
        """
        if paramfile != "":
            self.paramfile = paramfile
        if self.paramfile != "":
            with open(self.paramfile, 'r') as f:
                params = json.load(f)
            self.update(params)
        pass
    
    def update(self, params={}):
        """
        **Read from dict and update parameters**
        """
        for key, value in params.items():
            self.params[key] = value
        pass
    
    def take(self, maps=None):
        """
        **Read the mapping dict:** \\
        Behavior: \\
            - when `Cut.take()` is called with a mapping dict: \\
              it sets `self.maps` to the given mapping dict \\
            - when `Cut.take()` is called without arguments, 
              not called at all, or called with `None`: \\
              `self.maps` remains `None`, i.e. all fields will be taken

        Mapping dict format:
        - **key**:
          - the field name in `self.data`
            - i.e. use `self.data[key]` to access the data
            - should be unique, otherwise the last one will be used
          - can be `None` to ignore the field
        - **value**:
          - if tuple, takes the field recursively in the input data to be loaded
            - e.g. \\
                `('event', 'energy')` takes `data['event']['energy']` \\
                `('waveform', 1)` takes `data['waveform'][1]`
          - if not a tuple, take as a single field
            - e.g. \\
                `'time'` takes `data['time']`
        """
        if maps is None:
            return
        else:        
            if self.maps is None:
                self.maps = {}
            for key, value in maps.items():
                if key is None:
                    continue
                if isinstance(value, tuple):
                    self.maps[key] = value
                elif isinstance(value, list):
                    self.maps[key] = tuple(value)
                    print("Warning: list type in maps is converted to tuple")
                else:
                    self.maps[key] = (value,)
                    if not (isinstance(value, str) or isinstance(value, int)):
                        print("Warning: value in maps is neither tuple nor str/int")
        pass
        
    def load(self, data):
        """
        **Read the data to be cut**:
          Only takes the necessary fields as specified in `self.maps`, 
          stores them in `self.data`

        Refer to `Cut.take()` for the format of `self.maps`
        """
        if self.maps is None:
            # Take all fields
            self.data = data
            self.length = len(data)
            return
        else:        
            self.data = {}
            for key, value in self.maps.items():
                for i, field in enumerate(value):
                    if i == 0:
                        temp = data[field]
                        # To avoid reading the whole data at once
                    else:
                        temp = temp[field]
                self.data[key] = temp
        self.length = len(data)
        pass

    def _get(self, d, l, p):
        """
        **The main function to calculate the cut**
        """
        raise NotImplementedError("_get() is not implemented")

    def _warn_params(self):
        missing = []
        for p in self.needed_params:
            if p not in self.params.keys():
                if p not in self.default_params.keys():
                    missing.append(p)
        if len(missing) > 0:
            raise ValueError(f"Missing compulsory parameters: {missing}")

    def get(self, fmt="dict", full=False):
        """
        **Get the data after cut**
        """
        assert fmt in ["structured", "dict", "plain", "index"], "Unknown format"
        self._warn_params()

        d = self.data
        l = self.length
        p = self.params
        out = self._get(d, l, p)
        if fmt == "structured":
            out = out.view(dtype=[(self.fieldname, bool),])
        elif fmt == "dict":
            out = {self.fieldname: out}
        elif fmt == "plain":
            pass
        elif fmt == "index":
            out = np.argwhere(out).flatten().tolist()
        return out

    def calc(self, data, *args, **kwargs):
        """
        **Calculate the cut on the data**:
          - load the data
          - get the cut result
        """
        self.load(data)
        out = self.get(*args, **kwargs)
        return out
    
    pass

class MultiCuts(Cut):
    """
    The Class for Multiple Cuts
    """
    def __init__(self):
        super().__init__()
        self.name = "_cuts"
        self.fieldname = "cuts_"
        self.fieldnames = []  # list of field names for each cut
        self.desc = "Prototype of any multi-cuts, should not be used directly"
        self.version = "0.0.0"
        pass

    def get(self, fmt="dict", full=True):
        """
        **Get the data after cut**
        """
        assert fmt in ["structured", "dict", "plain", "index"], "Unknown format"
        self.warn_params()

        d = self.data
        l = self.length
        p = self.params
        res = self._get(d, l, p)
        combined = np.all(res, axis=1)
        res = np.concatenate([res, combined[:, np.newaxis]], axis=1)
        self.fieldnames = self.fieldnames + [self.fieldname]

        if fmt == "structured":
            if full:
                dt = []
                for fname in self.fieldnames:
                    dt.append((fname, bool))
                out = res.view(dtype=dt)
            else:
                out = combined.view(dtype=[(self.fieldname, bool),])
        elif fmt == "dict":
            out = {}
            if full:
                for i, fname in enumerate(self.fieldnames):
                    out[fname] = res[:, i]
            else:
                out[self.fieldname] = combined
        elif fmt == "plain":
            out = res if full else combined
            pass
        elif fmt == "index":
            if full:
                out = []
                for i in range(len(self.fieldnames)):
                    out.append(np.argwhere(res[:, i]).flatten().tolist())
            else:
                out = np.argwhere(combined).flatten().tolist()
        
        return out
    pass