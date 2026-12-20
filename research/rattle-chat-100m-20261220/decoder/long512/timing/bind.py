"""Generate closed Rattle terms from the measured integer nanoseconds, exactly."""
import json
import hashlib
from decimal import Decimal
from pathlib import Path

def source():
    raw = (Path(__file__).resolve().parent.parent/'paired.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'c0bfa28591778896184fe627398e1d9c05653cbcf759da647dff41bac481880f':
        raise ValueError('unexpected paired run')
    rows = json.loads(raw, parse_float=Decimal)['cases']
    if len(rows)!=13 or sum(r['n'] for r in rows)!=3273:
        raise ValueError('wrong workload')
    def term(name):
        ns=[r['ms'][name]*1000000 for r in rows]
        if not all(x>0 and x==int(x) for x in ns):
            raise ValueError('expected positive integer nanoseconds')
        return '('+' + '.join(str(int(x)) for x in ns)+')'
    old,new=term('previous'),term('block128')
    return f"""// Same 3,273 output IDs. Inputs are timings reported by the harness.
// The throughput ratio at equal output counts is old duration / new duration.
#[total]
pub fn measured_ratio() -> u64
    ensures {{
        result ≡ {new} ×
        result ≡ 3679927312 ×
        44654270999 ≡ {old} ×
        0 < result ×
        12130 * result ≤ 1000 * {old} ×
        1000 * {old} < 12135 * result
    }}
{{
    3679927312
}}
"""
if __name__=='__main__':
    print(source(),end='')
