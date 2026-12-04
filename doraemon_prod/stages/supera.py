"""Stage 3 driver: run pysupera on a task's inputs, and check the event ids.

    python3 -m doraemon_prod.stages.supera --readout wire \\
        --edepsim <edep-sim step + mctruth files> --jaxtpc <JAXTPC task dirs> \\
        --outdir <dir> [-- extra run_pysupera overrides, e.g. distance_threshold=5.0]

One run_pysupera for all the task's jobs, one output supera_<readout>_jFIRST-LAST.h5:

    run_pysupera reader=jaxtpc_<readout> io.layout=label
        io.input_path=[<mctruth files>] reader.jaxtpc_seg_path=[<step files>]
        reader.jaxtpc_inst_path=<hits> reader.jaxtpc_step_deposit_path=<step_deposit>
        [reader.jaxtpc_sensor_path=<sensor>]  (pixel)  [extra]

pysupera copies each event's identity (events/job_id, job_event, event_id) from
the edep-sim files' /dprod/events; the driver checks it against the inputs. An
event JAXTPC skipped (no hits entry) is left out by pysupera and recorded in
its issues/ group (NO_JAXTPC_ENTRY), so the check expects the events that have
a JAXTPC entry.
JAXTPC files are paired with jobs through their entries' ids (see
idreaders.read_jaxtpc).
"""

import argparse
import glob
import os
import shlex
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

from ..idreaders import IdReadError, read_jaxtpc
from ..layout import JOB_DIGITS, parse_job_range


def log(msg):
    print("[supera %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def index_jaxtpc(dirs, roles):
    """{role: {job_id: path}} for the JAXTPC files under the given task dirs.
    A dprod task dir (name ..._jFIRST-LAST) holds one file per role, the file of
    every job of its range, also of a job JAXTPC skipped wholly (no entries);
    for other dirs, the jobs of a file are those its entries name."""
    out = {r: {} for r in roles}
    for d in dirs:
        rng = parse_job_range(os.path.basename(os.path.normpath(d)))
        for role in roles:
            paths = sorted(glob.glob(os.path.join(d, role, "**", "*.h5"), recursive=True))
            if rng is not None and len(paths) > 1:
                raise IdReadError("%s: %d %s files, expected one" % (d, len(paths), role))
            for p in paths:
                jobs = (range(rng[0], rng[1] + 1) if rng is not None else
                        sorted({j for j, _ in read_jaxtpc(p, os.path.relpath(p, d), {})}))
                for job in jobs:
                    if job in out[role]:
                        raise IdReadError("job %d has two %s files: %s, %s" % (
                            job, role, out[role][job], p))
                    out[role][job] = p
    return out


def edepsim_events(path):
    """[(job_id, job_event)] of an edep-sim file, in its event order."""
    with h5py.File(path, "r") as f:
        t = f["event/geant4"][:]
    return [(int(j), int(e)) for j, e in zip(t["run_id"], t["event_id"])]


def check_ids(path, events):
    """Check the ids pysupera copied into `path` against the inputs'.
    events: [(job_id, job_event)] of the inputs, in input order."""
    with h5py.File(path, "r") as f:
        n = int(f["n_events"][()])
        if n != len(events):
            raise RuntimeError("%s: pysupera wrote %d events, its inputs have %d" % (
                path, n, len(events)))
        if "events/job_event" not in f:
            raise RuntimeError("%s: no events/job_id + job_event (pysupera before 4.1, or"
                               " inputs without /dprod)" % path)
        got = np.stack([f["events/job_id"][:], f["events/job_event"][:]], axis=1)
    want = np.array(events, dtype=np.int64).reshape(-1, 2)
    if not np.array_equal(got, want):
        bad = int(np.argmax(np.any(got != want, axis=1)))
        raise RuntimeError("%s: event %d is (job %d, event %d), its input says (%d, %d)"
                           % (path, bad, got[bad][0], got[bad][1], want[bad][0], want[bad][1]))


def hydra_list(paths):
    """A Hydra override value listing paths: ['a','b']."""
    return "[" + ",".join("'%s'" % p.replace("\\", "\\\\").replace("'", "\\'") for p in paths) + "]"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readout", choices=("wire", "pixel"), required=True)
    ap.add_argument("--edepsim", nargs="+", required=True, help="edep-sim files")
    ap.add_argument("--jaxtpc", nargs="+", required=True, help="JAXTPC task output dirs")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--exe", default=None,
                    help="pysupera command (default: run_pysupera if on PATH, "
                         "else 'python3 -m pysupera._run')")
    a = ap.parse_args(argv)

    os.makedirs(a.outdir, exist_ok=True)
    if a.exe:
        exe = shlex.split(a.exe)
    elif shutil.which("run_pysupera"):
        exe = ["run_pysupera"]
    else:
        exe = [sys.executable, "-m", "pysupera._run"]
    split = {r: [p for p in a.edepsim if p.endswith("_%s.h5" % r)] for r in ("step", "mctruth")}
    if sum(map(len, split.values())) != len(a.edepsim):
        raise IdReadError("--edepsim takes step and mctruth files (*_step.h5, *_mctruth.h5) only")
    return run(a, exe, split, extra)


def run(a, exe, split, extra):
    """Step and mctruth files of all the jobs, with the task's sensor, hits and
    step_deposit files: one run, one label file."""
    by_job = {}
    for role, paths in split.items():
        for p in paths:
            events = edepsim_events(p)
            jobs = {j for j, _ in events}
            if len(jobs) != 1:
                raise IdReadError("%s holds %d jobs; expected one" % (p, len(jobs)))
            by_job.setdefault(jobs.pop(), {})[role] = (p, events)
    for job, d in by_job.items():
        if set(d) != {"step", "mctruth"} or d["step"][1] != d["mctruth"][1]:
            raise IdReadError("job %d: step and mctruth files do not match" % job)
    jobs = sorted(by_job)
    roles = ("hits", "step_deposit", "sensor")
    files = index_jaxtpc(a.jaxtpc, roles)
    out = os.path.join(a.outdir, "supera_%s_j%0*d-%0*d.h5" % (
        a.readout, JOB_DIGITS, jobs[0], JOB_DIGITS, jobs[-1]))
    cmd = exe + ["reader=jaxtpc_%s" % a.readout,
                 "io.input_path=%s" % hydra_list([by_job[j]["mctruth"][0] for j in jobs]),
                 "reader.jaxtpc_seg_path=%s" % hydra_list([by_job[j]["step"][0] for j in jobs]),
                 "io.output_path=%s" % out, "io.layout=label"]
    key = {"hits": "reader.jaxtpc_inst_path", "step_deposit": "reader.jaxtpc_step_deposit_path",
           "sensor": "reader.jaxtpc_sensor_path"}
    for r in roles:
        if r == "sensor" and a.readout == "wire":
            continue
        paths = [files[r].get(j) for j in jobs]
        if not all(paths):
            raise IdReadError("JAXTPC %s file missing for a job of %s" % (r, jobs))
        cmd.append("%s=%s" % (key[r], paths[0] if len(set(paths)) == 1 else hydra_list(paths)))
    cmd += extra
    log("jobs %d-%d: %s" % (jobs[0], jobs[-1], " ".join(shlex.quote(c) for c in cmd)))
    t0 = time.time()
    rc = subprocess.call(cmd)
    if rc != 0:
        log("run_pysupera failed (exit code %d)" % rc)
        return rc
    # an event JAXTPC skipped has no entry: pysupera leaves it out (an issue in
    # its output), so the output holds the input events that have a hits entry
    kept = {e for p in set(files["hits"].values()) for e in read_jaxtpc(p, p, {})}
    events = [e for j in jobs for e in by_job[j]["step"][1]]
    left_out = [e for e in events if e not in kept]
    if left_out:
        log("%d event(s) without a JAXTPC entry left out, e.g. (job %d, event %d)"
            % ((len(left_out),) + left_out[0]))
    check_ids(out, [e for e in events if e in kept])
    log("done in %.1f s -> %s (ids checked)" % (time.time() - t0, os.path.basename(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
