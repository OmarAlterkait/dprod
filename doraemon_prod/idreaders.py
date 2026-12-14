"""Extract (job_id, job_event) pairs from output files (worker side, needs h5py).

Each reader takes (path, rel_path, options) and returns [(job_id, job_event)] in
the file's event order: row k is the file's k-th event (its k-th entry_NNNNNN by
entry number, or row k of its event table). /dprod/events is written in that
order. read_ids() gives {job_id: [job_event, ...]}. A reader must raise
IdReadError if the ids cannot be determined unambiguously: a file whose events
cannot be traced back to (job id, job event) is a failed output.

Register new formats in READERS.
"""


class IdReadError(Exception):
    pass


def _h5():
    import h5py  # imported lazily so the controller never needs h5py
    return h5py


def collect(pairs):
    """{job_id: [job_event, ...] sorted} of (job_id, job_event) pairs."""
    out = {}
    for j, e in pairs:
        out.setdefault(int(j), []).append(int(e))
    for j in out:
        ev = out[j]
        if len(set(ev)) != len(ev):
            raise IdReadError("duplicate event ids for job %d" % j)
        ev.sort()
    return out


def read_event_table(path, rel_path, options):
    """A compound dataset with run(job)/event id fields, e.g. edep-sim event/geant4.

    options: dataset (default event/geant4), job_field (run_id), event_field (event_id)
    """
    ds = options.get("dataset", "event/geant4")
    jf = options.get("job_field", "run_id")
    ef = options.get("event_field", "event_id")
    with _h5().File(path, "r") as f:
        if ds not in f:
            raise IdReadError("%s: no dataset %s" % (rel_path, ds))
        table = f[ds][:]
    return [(int(j), int(e)) for j, e in zip(table[jf], table[ef])]


def read_jaxtpc(path, rel_path, options):
    """JAXTPC sensor/hits/step_deposit/corr files (format 4, JAXTPC's production/entries.py).

    One entry_NNNNNN group per event, each naming its event with the job_id and
    job_event JAXTPC copied from the edep-sim step file's /dprod. One file may
    hold several jobs (--merge-output).
    """
    with _h5().File(path, "r") as f:
        cfg = f.get("config")
        fmt = cfg.attrs.get("format_version") if cfg is not None else None
        if fmt is None or int(fmt) != 4:
            raise IdReadError("%s: JAXTPC format_version %s, expected 4" % (rel_path, fmt))
        pairs = []
        # entry number order (a skipped event leaves a gap, not a renumbering)
        for k in sorted((k for k in f.keys() if k.startswith("entry_")),
                        key=lambda k: int(k[len("entry_"):])):
            a = f[k].attrs
            if "job_id" not in a or "job_event" not in a:
                raise IdReadError("%s: %s has no job_id/job_event (input without /dprod?)"
                                  % (rel_path, k))
            pairs.append((int(a["job_id"]), int(a["job_event"])))
    return pairs


def read_pysupera(path, rel_path, options):
    """pysupera output: events/job_id + events/job_event, copied by pysupera (4.1+)
    with the campaign-unique events/event_id from the dprod input."""
    with _h5().File(path, "r") as f:
        if "events/job_id" not in f or "events/job_event" not in f:
            raise IdReadError("%s: no events/job_id + events/job_event" % rel_path)
        n = int(f["n_events"][()]) if "n_events" in f else None
        jobs = f["events/job_id"][:]
        evs = f["events/job_event"][:]
    if n is not None and not len(jobs) == len(evs) == n:
        raise IdReadError("%s: id arrays do not match n_events=%d" % (rel_path, n))
    return [(int(j), int(e)) for j, e in zip(jobs, evs)]


def read_issues(path, n_first=3):
    """What a stage recorded in the output's issues/ group (pysupera 4.x and later).

    None when the file has no such group. Otherwise {"total": n, "by_code":
    {name: n}, "first": [up to n_first "event E: message" lines]}. An empty group
    (total 0) means the stage ran its checks and found nothing.
    """
    with _h5().File(path, "r") as f:
        if "issues" not in f:
            return None
        g = f["issues"]
        codes, events = g["code"][()], g["event"][()]
        dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)
        names = {int(c): dec(n) for c, n in zip(g["codes/code"][()], g["codes/name"][()])}
        msgs = [dec(m) for m in g["message"][:n_first]]
    by_code = {}
    for c in codes:
        name = names.get(int(c), "code_%d" % int(c))
        by_code[name] = by_code.get(name, 0) + 1
    first = [("file" if e < 0 else "event %d" % e) + ": " + m
             for e, m in zip(events[:n_first], msgs)]
    return {"total": int(len(codes)), "by_code": by_code, "first": first}


def read_skipped(path):
    """The events a stage deliberately left out of an output: its skipped/ group.

    None when the file has no such group (the stage records no skips: any
    missing event is then unexplained). Otherwise [(job_id, job_event, reason,
    detail)] from the equal-length datasets job_id, job_event, reason, detail
    (an empty group: nothing skipped). A malformed group raises IdReadError.
    """
    with _h5().File(path, "r") as f:
        if "skipped" not in f:
            return None
        g = f["skipped"]
        try:
            cols = [g[c][()] for c in ("job_id", "job_event", "reason", "detail")]
        except KeyError as e:
            raise IdReadError("%s: skipped/ lacks %s" % (path, e))
    if len({len(c) for c in cols}) != 1:
        raise IdReadError("%s: skipped/ datasets differ in length" % path)
    dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)
    return [(int(j), int(e), dec(r), dec(d)) for j, e, r, d in zip(*cols)]


def describe_issues(rel_path, issues):
    """One warning line for a file's issues, or None when it has none."""
    if not issues or not issues["total"]:
        return None
    counts = ", ".join("%s=%d" % kv for kv in sorted(issues["by_code"].items()))
    return "%s: %d issue(s): %s; first: %s" % (
        rel_path, issues["total"], counts, " | ".join(issues["first"]))


READERS = {
    "edepsim": read_event_table,
    "event_table": read_event_table,   # a stage writing its own event/geant4-style table (GOOP)
    "jaxtpc": read_jaxtpc,
    "pysupera": read_pysupera,
}


def read_ids(reader, path, rel_path, options=None):
    """{job_id: [job_event, ...]} of a file (see read_pairs)."""
    return collect(read_pairs(reader, path, rel_path, options))


def read_pairs(reader, path, rel_path, options=None):
    """[(job_id, job_event)] of a file, in its event order."""
    if reader not in READERS:
        raise IdReadError("unknown id_reader %r (known: %s)" % (reader, ", ".join(READERS)))
    try:
        return list(READERS[reader](path, rel_path, options or {}))
    except IdReadError:
        raise
    except Exception as e:  # unreadable/corrupt file
        raise IdReadError("%s: %s: %s" % (rel_path, type(e).__name__, e))
