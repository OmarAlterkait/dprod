"""Stand-in for doraemon_prod.stages.supera in tests: one output per edep-sim
mctruth file (step files are ignored), with events/job_id, job_event and
event_id copied from its /dprod/events, as pysupera 4.1 does."""
import argparse
import os

import h5py

ap = argparse.ArgumentParser()
ap.add_argument("--edepsim", nargs="+", required=True)
ap.add_argument("--outdir", required=True)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
for src in a.edepsim:
    if not src.endswith("_mctruth.h5"):
        continue
    with h5py.File(src, "r") as f:
        ids = {c: f["dprod/events"][c][:] for c in ("job_id", "job_event", "event_id")}
    job = int(ids["job_id"][0])
    with h5py.File(os.path.join(a.outdir, "supera_wire_j%06d-%06d.h5" % (job, job)), "w") as f:
        f["n_events"] = len(ids["job_id"])
        for c, v in ids.items():
            f["events/" + c] = v
    print("job", job, len(ids["job_id"]), "events")
