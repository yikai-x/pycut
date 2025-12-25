import numpy as np
import numpy.lib.recfunctions as rfn
from .cut import Cut, MultiCuts

class Cutlist():
    """
    The Class for Cutlist / Multicut
    """

    def __init__(self, cuts=[]):
        assert isinstance(cuts, list)
        self.name = "_cutlist"
        self.fieldname = "cutlist_"
        self.desc = "A list of cuts / multicuts, prototype, should not be used directly"
        self.version = "0.0.0"

        self.cuts = cuts  # list of Cut objects
        for cut in self.cuts:
            assert isinstance(cut, (Cut, MultiCuts)) 
    
        for method in ['reset', 'set', 'update', 'take', 'load']:
            def _func(self, *args, method=method, **kwargs):
                for cut in self.cuts:
                    getattr(cut, method)(*args, **kwargs)
            setattr(self, method, _func) # Add method to the instance
        pass

    def get(self, fmt="plain", full=True, expand=False):
        """
        **Get the cutlist / multicuts result**
        """
        assert fmt in ["structured", "dict", "plain", "index"], "Unknown format"

        out = []
        for cut in self.cuts:
            # if full is None:
            #     res = cut.get(fmt=fmt)
            # else:
            res = cut.get(fmt=fmt, full=expand)
            out.append(res)
        if fmt == "plain":
            out = np.column_stack(out)
            combined = np.all(out, axis=1)
            if full:
                final = np.concatenate([out, combined[:, np.newaxis]], axis=1)
            else:
                final = combined
        elif fmt == "structured":
            out = np.column_stack(out)
            combined = np.all(out, axis=1)
            if full:
                final = rfn.append_fields(out, self.fieldname, combined, usemask=False)
            else:
                final = combined
        elif fmt == "dict":
            final = {}
            ar = []
            for di in out:
                final.update(di)
                ar.append(list(di.values())[-1]) # Multi-cuts store the combined at the end
            combined = np.all(np.column_stack(ar), axis=1)
            if full:
                final[self.fieldname] = combined
            else:
                final = {self.fieldname: combined}
        elif fmt == "index":
            reduced = []
            for i0 in out:
                if isinstance(i0[-1], list):
                    reduced.append(i0[-1])  # Multi-cuts store the combined at the end
                else:
                    reduced.append(i0)
            combined = set(reduced[0]).intersection(*reduced[1:])
            if full:
                final = out
                final.append(list(combined))
            else:
                final = list(combined)
        
        return final
    
    def calc(self, data, *args, **kwargs):
        """
        **Calculate the cutlist / multicuts on the data**:
          - load the data
          - get the cutlist / multicuts result
        """
        self.load(data)
        out = self.get(*args, **kwargs)
        return out
