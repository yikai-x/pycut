import numpy as np
import base64

def bool2bin(bool_array, ba=False):
    """
    **Convert boolean array to binary (0/1) sequence**
    Compresses the data to 1/8 of the original size.
    """
    assert isinstance(bool_array, np.ndarray)
    assert bool_array.ndim == 1
    in_a = bool_array.astype(np.uint8)
    length = len(in_a)
    len_app = (8 - (length % 8)) 
    # Append a whole byte if length % 8 == 0
    app = np.zeros(len_app, dtype=np.uint8)
    app[0] = 1 # As the sentinel
    in_a = np.concatenate([in_a, app])
    out_a = np.packbits(in_a)

    if ba:
        return bytearray(out_a)
    else:
        return out_a
    
