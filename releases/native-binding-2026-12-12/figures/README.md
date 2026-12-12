# Training and development curves

`training-development-curves.svg` and `.png` show the six saved learning curves:
pointer-alone and hybrid, each for seeds 11, 22 and 33. Both the training probe
and development set contain 256 cases. A diamond and vertical line mark the
checkpoint chosen by development combined index among checkpoints with at least
95% training-probe accuracy. The selected point need not maximize development
accuracy alone. Test scores are deliberately absent from this figure.

`curve-data.json` contains all 192 saved observations, the six selection points,
the original six curve-file hashes, dataset manifest identity and separate timing
metadata. No model inference or training was rerun to make this plot. Regenerate
it with `python plot_curves.py` using Matplotlib.

All six models completed 4,096 updates. Some seed workers ran concurrently, so
adding their fitting wall durations does not produce elapsed wall time. The
aggregate receipt records 1,454.20 seconds from the original launch through final
evaluation, including 17.44 seconds of final evaluation. Recorded component fit
wall durations sum to 2,586.01 seconds because they overlap. The original worker's
CPU measurement was unavailable; aggregate CPU seconds remain unknown. These
timings describe the saved experiment and are not native deployment throughput.
