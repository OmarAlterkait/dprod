"""Stand-in for JAXTPC run_batch.py in local tests.

Mimics the format-3 output layout: the events of all inputs (edep-sim step
files), in input order, in one file set
<outdir>/{sensor,hits,step_deposit}/<dataset>_<role>_<NAME>.h5 (NAME = --merge-output),
with a `config` group (attr format_version 3, dataset source_files) and one
entry_NNNNNN group per event carrying source_index, source_event_idx and the
job_id / job_event / event_id copied from the input's /dprod/events.
Optionally loads the GPU. Fails once per task if <fail_dir>/fail_<first_job> exists (then removes it).
Skips the last event of its first input, as JAXTPC does with an event it cannot
simulate (and still exits 0), if <fail_dir>/skip_<first_job> exists (then removes it).
"""
import argparse
import os
import sys

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--dataset", default="sim")
ap.add_argument("--merge-output", required=True)
ap.add_argument("--fail-dir")
ap.add_argument("--first-job", type=int)
ap.add_argument("--gpu-seconds", type=float, default=0,
                help="keep the GPU busy this long (JAX matmuls), to test monitoring")
a = ap.parse_args()

if a.gpu_seconds > 0:
    import time
    import jax
    import jax.numpy as jnp
    print("devices:", jax.devices())
    x = jnp.ones((8192, 8192), dtype=jnp.float32)
    t0 = time.time()
    while time.time() - t0 < a.gpu_seconds:
        jnp.dot(x, x).block_until_ready()
    print("GPU load done: %.1f s" % (time.time() - t0))

if a.fail_dir:
    marker = os.path.join(a.fail_dir, "fail_%d" % a.first_job)
    if os.path.exists(marker):
        os.remove(marker)
        print("injected failure for task starting at job %d" % a.first_job)
        sys.exit(3)

skip = None
if a.fail_dir:
    marker = os.path.join(a.fail_dir, "skip_%d" % a.first_job)
    if os.path.exists(marker):
        os.remove(marker)
        skip = a.data[0]

entries = []            # (source_index, source_event_idx, job_id, job_event, event_id)
for k, src in enumerate(a.data):
    with h5py.File(src, "r") as f:
        ids = [f["dprod/events"][c][:] for c in ("job_id", "job_event", "event_id")]
    n = len(ids[0])
    if src == skip:
        print("RuntimeError: too many segments in event %d, skipping it" % (n - 1))
        n -= 1
    entries += [(k, i, int(ids[0][i]), int(ids[1][i]), int(ids[2][i])) for i in range(n)]
    print("processed %s (%d events)" % (src, n))

for role in ("sensor", "hits", "step_deposit"):
    d = os.path.join(a.outdir, role)
    os.makedirs(d, exist_ok=True)
    with h5py.File(os.path.join(d, "%s_%s_%s.h5" % (a.dataset, role, a.merge_output)), "w") as out:
        c = out.create_group("config")
        c.attrs["format_version"] = 3
        c.attrs["role"] = role
        c.create_dataset("source_files", data=np.array(
            [os.path.abspath(p) for p in a.data], dtype=h5py.string_dtype()))
        for e, (k, i, job, jev, eid) in enumerate(entries):
            out.create_group("entry_%06d" % e).attrs.update(dict(
                source_index=k, source_event_idx=i, job_id=job, job_event=jev, event_id=eid))
