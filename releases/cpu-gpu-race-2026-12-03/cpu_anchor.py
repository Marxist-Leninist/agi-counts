"""Exact CPU retrieval adapter. Compile cpu_anchor.c with cc -O3 -shared -fPIC."""
import ctypes as ct
import pathlib
from collections import Counter
lib=ct.PyDLL(str(pathlib.Path(__file__).with_name("libcounts_cpu_anchor.so")))
fn=lib.counts_anchor
fn.argtypes=(ct.c_void_p,ct.c_size_t,ct.POINTER(ct.c_uint64))
fn.restype=ct.c_size_t
Bytes=ct.pythonapi.PyBytes_AsString
Bytes.argtypes=(ct.py_object,)
Bytes.restype=ct.c_void_p
Mutable=ct.pythonapi.PyByteArray_AsString
Mutable.argtypes=(ct.py_object,)
Mutable.restype=ct.c_void_p
Output=ct.c_uint64*256

def anchor(prefix):
    if len(prefix)<10:return Counter(),0
    # Keep prefix alive throughout the native read. Keep the GIL held so Python threads cannot mutate its storage.
    if isinstance(prefix,bytes): ptr=Bytes(prefix)
    elif isinstance(prefix,bytearray): ptr=Mutable(prefix)
    else:
        prefix=bytes(prefix);ptr=Bytes(prefix)
    freq=Output()
    length=fn(ptr,len(prefix),freq)
    if length==0:return Counter(),0
    return Counter({i:c for i,c in enumerate(freq) if c}),length
