"""Scores bench output: corpus word error rate, sentences with no error, speed."""
import json, re, statistics, sys

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

norm = EnglishTextNormalizer()
refs, hyps, rtf, ms15, size = [], [], [], [], 0
for line in open(sys.argv[1], encoding="utf-8"):
    path, sec, ms, size, ref, hyp = line.rstrip("\n").split("\t")
    refs.append(norm(ref)); hyps.append(norm(hyp))
    rtf.append(float(ms) / 1000 / float(sec))
    if float(sec) > 12: ms15.append(float(ms) / float(sec) * 15)
exact = sum(r == h for r, h in zip(refs, hyps)) / len(refs)
print(json.dumps(dict(run=sys.argv[2], n=len(refs), wer=round(100 * jiwer.wer(refs, hyps), 2), exact=round(100 * exact, 1),
      empty=sum(not h for h in hyps), rtf=round(statistics.median(rtf), 3), ms_per_15s=round(statistics.median(ms15)) if ms15 else None, frame_bytes=int(size))))
