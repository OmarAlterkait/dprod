"""Test the worker's event validation: every input event of a task, in every
output role, is either written or in that file's skipped/ table with a reason. A
stage that skips some is done with a warning naming the reasons (`dprod tasks
--missing [--reason R]` lists it); an event lost without a record, a reason the
stage does not allow (allow_skip) or too many skips (max_skip_fraction) fail it.

  apptainer exec -B /home/kazu,/tmp <larcv2 image> python3 tests/test_events.py <scratch dir>
"""
import contextlib
import io
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from doraemon_prod import config as C, db as D, layout as L  # noqa: E402
from doraemon_prod import cli  # noqa: E402
from doraemon_prod.campaign import Campaign  # noqa: E402
from doraemon_prod.worker import TaskFailure, check_events  # noqa: E402

ROOT = os.path.abspath(sys.argv[1])
if os.path.exists(ROOT):
    shutil.rmtree(ROOT)
FAIL = os.path.join(ROOT, "fail")
os.makedirs(FAIL)
os.environ["DPROD_LOCAL_ROOT"] = ROOT
os.environ["DPROD_STATE"] = ""
os.environ["DPROD_BATCH"] = "1"

# 1. the expected-event sets and the check itself
pairs = [(4, e) for e in range(200)] + [(5, e) for e in range(200) if e != 7]
packed = L.pack_events(pairs)
assert packed == {"4": [[0, 199]], "5": [[0, 6], [8, 199]]}, packed
assert L.unpack_events(packed) == set(pairs)
task = {"expected": L.pack_events([(1, 0), (1, 1), (1, 2), (2, 0)])}
full = {(1, 0), (1, 1), (1, 2), (2, 0)}


def fails(per_role, skipped, text, **kw):
    try:
        check_events(per_role, skipped, task, **kw)
    except TaskFailure as e:
        assert text in str(e), e
        return
    raise AssertionError("accepted: %s" % text)


assert check_events({"sensor": full, "hits": set(full)}, {}, task) == []
fails({"sensor": full | {(3, 0)}}, {}, "not among the task's inputs: (job 3, event 0)")
fails({"sensor": full, "hits": full - {(1, 2)}}, {},
      "role hits is missing 1 input event(s) with no skip record: (job 1, event 2)")
sk = {"hits": {(1, 2): "maxg_overflow"}}
w = check_events({"sensor": full, "hits": full - {(1, 2)}}, sk, task)
assert w == ["role hits skipped 1 of 4 input event(s) (maxg_overflow=1): (job 1, event 2)"], w
fails({"hits": full - {(1, 2)}}, sk, "does not allow: maxg_overflow", allow_skip=["total_pad_overflow"])
assert check_events({"hits": full - {(1, 2)}}, sk, task, allow_skip=["maxg_overflow"])
fails({"hits": full - {(1, 2)}}, sk, "more than max_skip_fraction 0.2", max_skip_fraction=0.2)
fails({"hits": full}, sk, "both written and skipped: (job 1, event 2)")
fails({"hits": full - {(1, 2)}}, {"hits": {(1, 2): "x", (7, 0): "x"}},
      "skipped 1 event(s) that are not among the task's inputs: (job 7, event 0)")
fails({"sensor": full, "hits": set()}, {}, "role hits has none of the 4 input event(s)")
# manifests from before the event sets: counts only
assert check_events({"s": full}, {}, {"expected_events": 4}) == []
try:
    check_events({"s": {(1, 0)}}, {}, {"expected_events": 4})
    raise AssertionError
except TaskFailure as e:
    assert "missing 3 input event(s) with no skip record" in str(e), e
print("OK: check_events")

# 2. a real (fake) stage 2 that drops an event
site = os.path.join(ROOT, "site.yaml")
text = open(os.path.join(HERE, "..", "configs", "sites", "local.yaml")).read()
open(site, "w").write(text.replace("vars:", "vars:\n  test_dir: %s\n  fail_dir: %s" % (HERE, FAIL), 1))
base = open(os.path.join(HERE, "campaign_local_test.yaml")).read()
base = base.replace(" --gpu-seconds 8", "").replace("monitor_gpu: true", "monitor_gpu: false")
base = base.replace("n_jobs: 6", "n_jobs: 2")


def write_cfg(tag, extra=""):
    p = os.path.join(ROOT, tag + ".yaml")
    t = base.replace("campaign: localtest_doraemon_v0.0", "campaign: " + tag)
    if extra:
        t = t.replace("    id_reader: jaxtpc\n  supera_wire:", "    id_reader: jaxtpc\n" + extra + "  supera_wire:")
    open(p, "w").write(t)
    return p


def d(tag, *args, rc=0):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = cli.main(["--site", site, "--campaign", tag] + list(args))
    print("+ dprod %s\n%s" % (" ".join(args), buf.getvalue()), end="")
    assert got == rc, (got, rc)
    return buf.getvalue()


def camp(tag):
    c = Campaign(C.load_site(site), tag)
    c.sync()
    return c


# an event lost without a skip record: the task fails; the retry passes
assert cli.main(["--site", site, "init", write_cfg("evlose")]) == 0
d("evlose", "submit", "1")
open(os.path.join(FAIL, "lose_0"), "w").close()
d("evlose", "submit", "2A")
c = camp("evlose")
(t,) = D.tasks(c.con, "jaxtpc_wire")
assert t["status"] == D.FAILED, dict(t)
out = d("evlose", "failures", "2A", "-v")
assert "role sensor is missing 1 input event(s) with no skip record: (job 0, event 2)" in out, out
assert not D.task_files(c.con, "jaxtpc_wire", 0)            # nothing registered
d("evlose", "recover", "2A")                                # the marker is gone: all events
assert D.tasks(camp("evlose").con, "jaxtpc_wire")[0]["status"] == D.DONE
print("OK: an event lost without a skip record fails the task; the retry passes")

# a recorded skip with a reason the stage does not allow: the task fails
assert cli.main(["--site", site, "init", write_cfg("evstrict", "    allow_skip: []\n")]) == 0
d("evstrict", "submit", "1")
open(os.path.join(FAIL, "skip_0"), "w").close()
d("evstrict", "submit", "2A")
c = camp("evstrict")
(t,) = D.tasks(c.con, "jaxtpc_wire")
assert t["status"] == D.FAILED, dict(t)
out = d("evstrict", "failures", "2A", "-v")
assert "skipped events for reason(s) the stage does not allow: maxg_overflow" in out, out
print("OK: with allow_skip: [] a recorded skip fails the task")

cfg = write_cfg("evallow", "    max_skip_fraction: 0.5\n")   # 1 of 6 is above the default 5%
assert cli.main(["--site", site, "init", cfg]) == 0
d("evallow", "submit", "1")
open(os.path.join(FAIL, "skip_0"), "w").close()
d("evallow", "submit", "2A")
c = camp("evallow")
(t,) = D.tasks(c.con, "jaxtpc_wire")
assert t["status"] == D.DONE and t["n_events"] == 5, dict(t)
ids = sorted((r["job_id"], r["event_id"]) for r in c.con.execute(
    "SELECT DISTINCT e.job_id, e.event_id FROM events e JOIN files f ON f.id = e.file_id"
    " WHERE f.stage = 'jaxtpc_wire'"))
assert ids == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)], ids
sk = sorted(set(tuple(r) for r in c.con.execute(
    "SELECT s.job_id, s.event_id, s.reason FROM skipped s JOIN files f ON f.id = s.file_id"
    " WHERE f.stage = 'jaxtpc_wire'")))
assert sk == [(0, 2, "maxg_overflow")], sk
assert t["note"].startswith("role "), t["note"]
assert "skipped 1 of 6 input event(s) (maxg_overflow=1): (job 0, event 2)" in t["note"], t["note"]
out = d("evallow", "tasks", "2A", "--missing")
assert "1 task(s) skipped 1 input event(s) in total (maxg_overflow=1)" in out, out
assert "reset-stage 2A --tasks 0" in out, out
out = d("evallow", "tasks", "2A", "--missing", "--reason", "total_pad_overflow")
assert "0 task(s) skipped 0 input event(s)" in out, out
print("OK: a recorded skip is a warning; tasks --missing [--reason] lists it")
print("EVENTS TEST OK")
