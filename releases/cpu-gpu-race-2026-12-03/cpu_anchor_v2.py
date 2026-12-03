"""CPU anchor v2, compile with optional -mavx2 only on a supported CPU."""
import ctypes as ct
from pathlib import Path
from collections import Counter
lib=ct.PyDLL(str(Path(__file__).with_name('libcounts_cpu_anchor_v2.so')))
f=lib.counts_anchor_sparse; f.restype=ct.c_size_t
f.argtypes=[ct.c_void_p,ct.c_size_t,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint8),ct.POINTER(ct.c_size_t)]
B=ct.pythonapi.PyBytes_AsString; B.restype=ct.c_void_p; B.argtypes=[ct.py_object]
M=ct.pythonapi.PyByteArray_AsString; M.restype=ct.c_void_p; M.argtypes=[ct.py_object]
def anchor(p):
 if len(p)<10:return Counter(),0
 if isinstance(p,bytearray):ptr=M(p)
 else:
  if not isinstance(p,bytes):p=bytes(p)
  ptr=B(p)
 freq=(ct.c_uint64*256)(); values=(ct.c_uint8*256)(); k=ct.c_size_t()
 length=f(ptr,len(p),freq,values,ct.byref(k))
 return Counter({i:freq[i] for i in values[:k.value]}),length
