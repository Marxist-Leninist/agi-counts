#!/usr/bin/env python3
"""Check that the candidate calls the exact proved helpers with only the reviewed substitutions."""
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


here = Path(__file__).resolve().parent
root = here.parents[1]
original = (root / 'peer_block_decoder.rt').read_bytes()
candidate = (root / 'checked_block_decoder.rt').read_bytes()
helpers = (here / 'fence_helpers.rt').read_bytes()
expected_original = 'c9ed5b03f3f6d5886353b2c6e99eb35961da24e267f711910a53a527ebec1294'
expected_helpers = '09e57723cf5e83a8ff449e629d72e614c2d42ee508a8c22ab369b3b2aef337e4'
if sha(original) != expected_original or sha(helpers) != expected_helpers:
    raise SystemExit('Source identity differs from the reviewed/proved source')
replacements = [
    ('use std::{env,fs,io};',
     'use std::{env,fs,io};\nuse counts_fence::{guarded_window,record_byte_offset,window_admitted};'),
    ('  let off=(28+12*at) as usize;',
     '  let off=record_byte_offset(at,buf.len());'),
    ('    let count=if end-at>128{128usize}else{(end-at) as usize};\n'
     '    let stop=12*(count+guard);\n'
     '    self.fill(at-guard as u64,&mut buf[..stop])?;\n'
     '    if guard!=0&&le64(&buf,0)>=first{return Err(bad());}\n'
     '    if le64(&buf,stop-12)<first{return Err(bad());}',
     '    let (start,count,stop)=guarded_window(at,end,guard);\n'
     '    self.fill(start,&mut buf[..stop])?;\n'
     '    if !window_admitted(guard,le64(&buf,0),le64(&buf,stop-12),first){return Err(bad());}'),
]
text = original.decode()
for before, after in replacements:
    if text.count(before) != 1:
        raise SystemExit('Reviewed substitution no longer matches exactly once')
    text = text.replace(before, after)
if candidate != text.encode():
    raise SystemExit('Candidate contains changes outside the reviewed substitutions')
print(json.dumps({'status': 'passed', 'scope': 'exact_source_integration_binding',
                  'whole_decoder_proved': False,
                  'original_sha256': sha(original),
                  'candidate_sha256': sha(candidate),
                  'helpers_sha256': sha(helpers),
                  'reviewed_substitutions': len(replacements)}, indent=2))
