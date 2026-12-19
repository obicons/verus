"""Runtime: index precomputed action tables. No Taylor prediction or solver."""
import ctypes as C
import json
import math
from pathlib import Path
from .common import HERE,REPO,build_native,sha

class NoPrediction(RuntimeError):pass
_manifest=None
_library=None

def verify(force=False):
    global _manifest,_library
    if _manifest is None or force:
        m=json.loads((HERE/'manifest.json').read_text())
        if m['schema']!='clarity.first-order-action-lookups.v3':raise ValueError('wrong lookup schema')
        # The table data (payload/ and inputs/) must be the data the tables were built from.
        for rel,digest in m['files'].items():
            if sha(HERE/rel)!=digest:raise ValueError('lookup table data changed: '+rel)
        build_native()   # this machine's build of lookup.cpp (not recorded)
        lib=C.CDLL(str(HERE/'liblookup.so'))
        lib.lookup_create.argtypes=[C.c_char_p];lib.lookup_create.restype=C.c_void_p
        lib.lookup_interval.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.POINTER(C.c_double),C.POINTER(C.c_double)];lib.lookup_interval.restype=C.c_int
        lib.motor_lookup_select.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.POINTER(C.c_double)];lib.motor_lookup_select.restype=C.c_int
        _manifest=m;_library=lib
    return _manifest,_library

class LookupTable:
    def __init__(self,name,directory=None):
        self.manifest,self.lib=verify();self.name=name;self.directory=HERE/'payload'
        if directory is not None and Path(directory).resolve()!=self.directory.resolve():raise ValueError('unbound lookup path')
        self.spec=self.manifest['models'][name];self.n=self.spec['dimension'];self.calls=0
        self.handle=self.lib.lookup_create(str(self.directory/(name+'.bin')).encode())
        if not self.handle:raise ValueError('lookup table load failed')
        self.digest=sha(HERE/'manifest.json');self.source_hash=self.spec['source_sha256']
        self._point=C.c_double*self.n;self._box=C.c_double*(2*self.n);self._out=C.c_double*2
        self._cache=None
        self.report=dict(method='offline first-order admissible-action table',nominal_time_order=1,
            higher_order_fallback=False,online_taylor_predictions=0,online_taylor_solvers=0,
            table_sha256=self.spec['sha256'],prepared_sha256=self.digest,
            runtime='native state-indexed lookup and prepared control-bound evaluation')
    def interval(self,state,*,state_box=None,allowed=None,limits=None):
        values=tuple(map(float,state))
        if len(values)!=self.n or not all(map(math.isfinite,values)):raise ValueError('invalid physical state')
        box=tuple(map(float,state_box)) if state_box is not None else None
        if box is not None and (len(box)!=2*self.n or not all(map(math.isfinite,box))):raise ValueError('invalid activation box')
        key=(values,box)
        if self._cache is not None and key==self._cache[0]:lo,hi=self._cache[1]
        else:
            out=self._out();rc=self.lib.lookup_interval(self.handle,self._point(*values),self._box(*box) if box is not None else None,out);self.calls+=1
            if rc:raise NoPrediction('no prepared first-order action at this state' if rc==1 else 'outside prepared lookup domain')
            lo,hi=out[0],out[1];self._cache=(key,(lo,hi))
        if allowed is not None:lo,hi=max(lo,float(allowed[0])),min(hi,float(allowed[1]))
        if limits is not None:raise ValueError('runtime constraint replacement requires offline table preparation')
        if lo>hi:raise NoPrediction('empty lookup/allowed-control intersection')
        return lo,hi
    def accepts(self,state,u,*,state_box=None):
        if not math.isfinite(float(u)):return False
        try:lo,hi=self.interval(state,state_box=state_box)
        except (ValueError,NoPrediction):return False
        return lo<=float(u)<=hi
