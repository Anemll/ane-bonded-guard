"""Unit tests for the guard's decision logic (no ANE needed): python3 -m unittest discover -s tests"""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ane_bonded_guard as g  # noqa: E402

CLEAN = {"log_ok": True, "using_bonded_nid_count": 0, "dual_ane_completion_count": 0, "livelock_error_count": 0,
         "anes_reported_first": [], "sample_using_bonded": None, "sample_dual_complete": None, "sample_livelock": None}
BID = "11111111-2222-3333-4444-555555555555"


class Judge(unittest.TestCase):
    def test_fast_clean_probe_passes(self):
        self.assertTrue(g.judge(True, [699.0, 11.0], CLEAN, 5000, 2)[0])

    def test_failed_probe(self):
        self.assertFalse(g.judge(False, [], CLEAN, 5000, 2)[0])

    def test_missing_runs(self):
        self.assertFalse(g.judge(True, [9.0], CLEAN, 5000, 2)[0])

    def test_slow_run_fails(self):
        ok, why = g.judge(True, [12000.0, 9.0], CLEAN, 5000, 2)
        self.assertFalse(ok)
        self.assertIn("12000", why)

    def test_retry_errors_fail_even_when_fast(self):
        self.assertFalse(g.judge(True, [9.0, 9.0], {**CLEAN, "livelock_error_count": 3}, 5000, 2)[0])

    def test_unreadable_log_is_not_read_as_clean(self):
        ok, why = g.judge(True, [9.0, 9.0], {**CLEAN, "log_ok": False, "livelock_error_count": 0}, 5000, 2)
        self.assertTrue(ok)
        self.assertIn("unavailable", why)


class Marker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = mock.patch.object(g, "MARKER_PREFIX", self.tmp.name + "/m_")
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_roundtrip_same_boot(self):
        g.write_marker(BID, {"boot_id": BID, "mode2_probe_ok": True})
        self.assertIsNotNone(g.read_valid_marker(BID))

    def test_other_boot_or_failed_probe_is_invalid(self):
        g.write_marker(BID, {"boot_id": "OTHER", "mode2_probe_ok": True})
        self.assertIsNone(g.read_valid_marker(BID))
        g.write_marker(BID, {"boot_id": BID, "mode2_probe_ok": False})
        self.assertIsNone(g.read_valid_marker(BID))

    def test_garbage_is_invalid(self):
        g.marker_path(BID).write_text("{not json")
        self.assertIsNone(g.read_valid_marker(BID))


class BootId(unittest.TestCase):
    def test_session_uuid(self):
        with mock.patch.object(g, "_run_out", return_value=BID.lower() + "\n"):
            self.assertEqual(g.boot_id(), BID)

    def test_fallback_to_boot_time(self):
        def fake(cmd, timeout=10.0):
            return "" if "kern.bootsessionuuid" in cmd else "{ sec = 1796347658, usec = 1 } Thu Dec  3"
        with mock.patch.object(g, "_run_out", side_effect=fake):
            self.assertEqual(g.boot_id(), "boottime-1796347658")


class Lock(unittest.TestCase):
    def test_second_guard_waits_then_times_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = d + "/lock"
            with g.GuardLock(path, timeout_s=5):
                t0 = time.monotonic()
                with self.assertRaises(TimeoutError), redirect_stdout(io.StringIO()):
                    with g.GuardLock(path, timeout_s=0.6):
                        pass
                self.assertGreaterEqual(time.monotonic() - t0, 0.5)
            with g.GuardLock(path, timeout_s=0.6):  # released
                pass

    def test_waiter_gets_lock_when_released(self):
        with tempfile.TemporaryDirectory() as d:
            path, got = d + "/lock", []
            first = g.GuardLock(path, timeout_s=5).__enter__()

            def waiter():
                with redirect_stdout(io.StringIO()), g.GuardLock(path, timeout_s=5):
                    got.append(time.monotonic())
            th = threading.Thread(target=waiter)
            th.start()
            time.sleep(0.7)
            released = time.monotonic()
            first.__exit__(None, None, None)
            th.join(5)
            self.assertTrue(got and got[0] >= released)


class Flow(unittest.TestCase):
    """main() with the ANE, log and binaries replaced by fakes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            mock.patch.object(g, "MARKER_PREFIX", self.tmp.name + "/m_"),
            mock.patch.object(g, "LOCK_PATH", self.tmp.name + "/lock"),
            mock.patch.object(g, "detect_soc_generation", return_value=(18, "test")),
            mock.patch.object(g, "boot_id", return_value=BID),
            mock.patch.object(g, "boot_time_sec", return_value=1),
            mock.patch.object(g, "macos_build", return_value="TEST"),
            mock.patch.object(g, "ensure_binaries", return_value=(Path("w"), Path("p"))),
            mock.patch.object(g, "ensure_models", return_value=(Path("wm"), Path("pm"))),
            mock.patch.object(g.time, "sleep"),
            mock.patch.dict(os.environ, {"ANE_BONDED_WARMUP": ""}),
        ]
        for p in self.patches:
            p.start()
        # the lock's default path was bound at definition time; point it at the temp dir
        orig_init = g.GuardLock.__init__
        self.p_lock = mock.patch.object(
            g.GuardLock, "__init__", lambda s, path=None, timeout_s=1800.0: orig_init(s, self.tmp.name + "/lock", timeout_s))
        self.p_lock.start()
        self.warmups = 0

    def tearDown(self):
        self.p_lock.stop()
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def run_main(self, probes, retry_counts=(0,), argv=()):
        """probes: list of (ok, runs_ms, log dict) returned in order; retry_counts: kernel_retry_count results."""
        probes, retries = list(probes), list(retry_counts)

        def warm(*a, **k):
            self.warmups += 1
            return True

        def probe(*a, **k):
            ok, ms, _ = probes.pop(0)
            return ok, ms, ""
        logs = [p[2] for p in probes]
        with mock.patch.object(g, "run_warmup", side_effect=warm), \
                mock.patch.object(g, "run_mode2_probe", side_effect=probe), \
                mock.patch.object(g, "inspect_dual_ane_kernel_log", side_effect=lambda s: logs.pop(0)), \
                mock.patch.object(g, "kernel_retry_count", side_effect=lambda s=3: retries.pop(0) if retries else 0), \
                mock.patch.object(sys, "argv", ["guard", *argv]), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return g.main()

    def marker(self):
        return g.read_valid_marker(BID)

    def test_pass_writes_marker(self):
        self.assertEqual(self.run_main([(True, [700.0, 10.0], CLEAN)]), 0)
        self.assertEqual(self.warmups, 1)
        m = self.marker()
        self.assertEqual((m["boot_id"], m["recovered"], m["runs_ms"]), (BID, False, [700.0, 10.0]))

    def test_marker_present_skips_everything(self):
        g.write_marker(BID, {"boot_id": BID, "mode2_probe_ok": True})
        self.assertEqual(self.run_main([]), 0)
        self.assertEqual(self.warmups, 0)

    def test_retry_errors_then_recovery(self):
        bad = {**CLEAN, "livelock_error_count": 40}
        rc = self.run_main([(True, [9.0, 9.0], bad), (True, [9.0, 9.0], CLEAN)], retry_counts=[0])
        self.assertEqual(rc, 0)
        self.assertEqual(self.warmups, 2)
        self.assertTrue(self.marker()["recovered"])

    def test_stuck_after_second_warmup_means_reboot(self):
        rc = self.run_main([(False, [], CLEAN)], retry_counts=[180])
        self.assertEqual(rc, g.EXIT_REBOOT)
        self.assertIsNone(self.marker())

    def test_unreadable_log_after_failure_means_reboot(self):
        rc = self.run_main([(False, [], CLEAN)], retry_counts=[None])
        self.assertEqual(rc, g.EXIT_REBOOT)

    def test_second_probe_fails_without_retry_loop(self):
        rc = self.run_main([(False, [], CLEAN), (False, [], CLEAN)], retry_counts=[0, 0])
        self.assertEqual(rc, g.EXIT_FAIL)
        self.assertIsNone(self.marker())

    def test_no_recover(self):
        self.assertEqual(self.run_main([(False, [], CLEAN)], retry_counts=[0], argv=["--no-recover"]), g.EXIT_FAIL)
        self.assertEqual(self.warmups, 1)
        self.assertEqual(self.run_main([(False, [], CLEAN)], retry_counts=[50], argv=["--no-recover"]), g.EXIT_REBOOT)

    def test_check_only_writes_no_marker(self):
        self.assertEqual(self.run_main([(True, [9.0, 9.0], CLEAN)], argv=["--check-only"]), 0)
        self.assertEqual(self.warmups, 0)
        self.assertIsNone(self.marker())

    def test_failed_warmup(self):
        with mock.patch.object(g, "run_warmup", return_value=False), \
                mock.patch.object(sys, "argv", ["guard"]), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(g.main(), g.EXIT_FAIL)
        self.assertIsNone(self.marker())

    def test_old_cpu_skips(self):
        with mock.patch.object(g, "detect_soc_generation", return_value=(17, "m5")):
            self.assertEqual(self.run_main([]), 0)
        self.assertEqual(self.warmups, 0)


class Probe(unittest.TestCase):
    def test_wall_clock_limit_kills_a_stuck_probe(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "probe"
            fake.write_text("#!/bin/sh\nsleep 30\n")
            fake.chmod(0o755)
            with mock.patch.object(g, "LOAD_BUDGET_S", 0), redirect_stdout(io.StringIO()):
                t0 = time.monotonic()
                ok, ms, out = g.run_mode2_probe(fake, Path(d), timeout_s=1, runs=1)
            self.assertFalse(ok)
            self.assertLess(time.monotonic() - t0, 10)
            self.assertIn("killed", out)


if __name__ == "__main__":
    unittest.main()
