# Additional fixed diagnostic control

After the primary study finishes, replace the frozen hybrid's native Counts
distribution with a uniform distribution over its declared 201,000-token native
vocabulary. Preserve its trained pointer weights and per-prompt learned mixture
gate. No fitting, checkpoint selection or gate tuning occurs in this control.

Purpose: distinguish a benefit from the contents of the count table from the
generic effect of assigning a small positive score to otherwise unlikely tokens.
The primary matrix and all training settings remain unchanged. Report this as an
additional diagnostic control, not a separately trained model.

This control was designed locally while the last training workers were finishing.
A readiness check at 23:59:08 UTC found that held-out evaluation had not started;
by the time its files were staged at 23:59:45 UTC, evaluation was running. The
primary results had not been read when the control was specified. It is outside
the original primary matrix and does not alter that matrix's selection policy.

For gate g, p_uniform_mix(y)=(1-g)*p_pointer(y)+g/201000. When g<1, its argmax is
exactly the pointer argmax, because the same constant is added to every token.
When g=1, choose token zero under the same smallest-ID tie rule. Gold loss is
computed stably from the saved memory-off gold log likelihood and the saved
hybrid gate; no test target is added to the output candidate set.
