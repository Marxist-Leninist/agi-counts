import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from counts import (ALPHA, BETA, Counts, DEFAULT_MODE, MODES, anti_temperature,
                    fit_corpus, generate, retrieval_followers)
from benchmark_markov import fixed_markov


def slow_reference(tables, pfx):
    p = [1/256] * 256
    k = 0
    for d in range(min(8, len(pfx)) + 1):
        if d:
            k |= pfx[-d] << (8*(d-1))
        z = tables[d].get(k)
        if z is not None:
            n, rows = z
            a = ALPHA[d] + BETA*len(rows)
            c = dict(rows)
            p = [(a*v+c.get(i,0))/(n+a) for i,v in enumerate(p)]
    return p


class CountsTest(unittest.TestCase):
    def test_reference_over_known_and_missing_contexts(self):
        m = fit_corpus(b"abracadabra! "*11+b"xx0")
        for prefix in (b"", b"a", b"abracadabra!", b"abcxyzzu", b"unix\x00windows"):
            p,_ = m.native(prefix)
            ref = slow_reference(m.tables, prefix)
            self.assertLess(max(abs(a-b) for a,b in zip(p,ref)), 1e-15)

    def test_binary_roundtrip_and_strict_read(self):
        m = fit_corpus(b"banana\x00banana\xff!+" * 8)
        with TemporaryDirectory() as d:
            q = Path(d)/"base.cnt1"
            m.save(q)
            self.assertEqual(q.read_bytes()[:4], b"CNT1")
            self.assertEqual(Counts.load(q).tables, m.tables)
            with self.assertRaises(FileExistsError):
                m.save(q)
            q.write_bytes(q.read_bytes()+b"bad")
            with self.assertRaises(ValueError):
                Counts.load(q)

    def test_retrieval_causal(self):
        c,d = retrieval_followers(b"ABCDEFGHIJ"+"x".encode()+b"ABCDEFGHIJ")
        self.assertEqual((c,d), ({ord("x"):1},10))
        self.assertEqual(retrieval_followers(b"ABCDEFGHIJ"), ({},0))
        m = fit_corpus(b"ABCDEFG"+"x".encode())
        history=b"ABCDEFGHIJxABCDEFGHIJ"
        baseline=m.predict(history,"native")
        r=m.predict(history,"retrieval")
        for i in range(256):
            self.assertAlmostEqual(r[i],.875*baseline[i]+.125*(i==ord("x")),places=14)

    def test_gating_and_default(self):
        m = fit_corpus(b"abcdefgh?"*12)
        seen=b"abcdefgh"
        self.assertEqual(m.predict(seen),m.predict(seen,"retrieval"))
        rare=b"ABCDEFGHIJxABCDEFGHIJ"
        self.assertEqual(m.predict(rare),anti_temperature(m.predict(rare,"retrieval"),0.65))
        self.assertEqual(DEFAULT_MODE,"retrieval-temperature")
        self.assertEqual(m.predict(seen,"temperature"),m.predict(seen,"native"))

    def test_sibling_contrast_and_gated_naive(self):
        m=fit_corpus(b"|ABCx|BBCd|BBCd|CBCA|BC|DBCD|"*2)
        p=m.predict(b"ABC","native"); q,_=m.native(b"ABC",1)
        parent=m.tables[2][int.from_bytes(b"BC","big")]
        child=m.tables[3][int.from_bytes(b"ABC","big")]
        np,pr=parent;nc,cr=child; ns=np-nc
        self.assertGreater(ns,0)
        pr,cr=dict(pr),dict(cr)
        vals=[]
        lam=.5*nc/(nc+3)*ns/(ns+16)
        for i,v in enumerate(p):
            sib=(pr.get(i,0)-cr.get(i,0)+16*q[i])/(ns+16)
            vals.append(v*math.exp(lam*min(math.log(4),max(-math.log(4),math.log(q[i]/sib)))))
        expected=[v/sum(vals) for v in vals]
        actual=m.predict(b"ABC","gated-anti")
        self.assertGreater(max(abs(u-v) for u,v in zip(p,actual)), 1e-5)
        self.assertLess(max(abs(u-v) for u,v in zip(expected,actual)), 1e-14)
        self.assertEqual(m.predict(b"?$!","gated-anti"),m.predict(b"?$!","native"))
        self.assertNotEqual(m.predict(b"ABC","naive-anti"),p)

    def test_modes_and_markov_sum_to_one(self):
        m=fit_corpus(b"banana-banana\n"*32)
        for mode in MODES:
            d=m.predict(b"bananaxbanana-",mode)
            self.assertAlmostEqual(sum(d),1,places=13)
            self.assertGreater(min(d),0)
        self.assertAlmostEqual(sum(fixed_markov(m,b"banana",4)),1)
        a=generate(m,b"ban",30,DEFAULT_MODE,15)
        self.assertEqual(len(a),30)
        self.assertEqual(a,generate(m,b"ban",30,DEFAULT_MODE,15))
