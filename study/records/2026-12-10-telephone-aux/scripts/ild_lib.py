import struct, numpy as np
def readwav(p):
    b = open(p, 'rb').read(); i = 12; fmt = None
    while i < len(b):
        cid, sz = b[i:i+4], struct.unpack('<I', b[i+4:i+8])[0]
        if cid == b'fmt ': fmt = struct.unpack('<HHIIHH', b[i+8:i+24])
        if cid == b'data':
            tag, ch, sr, _, _, bits = fmt
            dt = {(3,32): '<f4', (1,16): '<i2', (1,32): '<i4', (3,64): '<f8'}[(tag, bits)]
            return np.frombuffer(b[i+8:i+8+sz], dtype=dt).astype(np.float64).reshape(-1, ch), sr
        i += 8 + sz + (sz & 1)
