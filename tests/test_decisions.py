"""Regression cases for repeated trials, noise, joint search and CPU priorities."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import autotune as a


def plan(**kwargs):
    p = a.template()
    p.update(budget=4, space={k:dict(focus="compute", values=[False, True])
                             for k in ("kernel", "packing")})
    p.update(kwargs)
    return p


def reply(req, series, unsafe=False, bases=None):
    pairs = []
    for i, rate in enumerate(series):
        base = dict(tok_s=bases[i] if bases else 100, count=12, correct=10, failures=0,
                    workload_sha256="1"*64, output_sha256="2"*64)
        candidate = dict(base, tok_s=rate, correct=9 if unsafe else 10)
        pairs.append(dict(order=req["order"][i], base=base, candidate=candidate))
    return dict(hint=None, reply=dict(ticket=req["ticket"], restored=True, state_ok=True, pairs=pairs))


def replay(p, *series):
    events = []
    for values in series:
        req = a.replay(p, events)[0]["next_trial"]
        events.append(reply(req, values))
    return a.replay(p, events)[0]


class Evidence(unittest.TestCase):
    def test_first_round_cannot_be_discarded(self):
        p = plan()
        result = replay(p, [55,65,101], [101,102,103])
        first, last = result["history"]
        self.assertEqual(first["decision"], "retry")
        self.assertEqual(last["decision"], "rollback")
        self.assertEqual(last["evidence"]["pairs"], 6)
        self.assertAlmostEqual(last["evidence"]["mean_pct"], -12.1666666667)
        self.assertEqual(last["evidence"]["wins"], 4)
        self.assertEqual(result["retained"], a.starting(p))
        self.assertFalse(result["release_authorized"])

    def test_recoverable_noise_vs_order_and_tail(self):
        improved = replay(plan(), [109,99,110], [109,108,111])
        self.assertEqual(improved["history"][-1]["decision"], "keep")
        self.assertEqual(improved["history"][-1]["evidence"]["wins"], 5)
        for first, second, reason in [
            ([120,99,120], [99,120,99], "order_effect"),
            ([110,50,110], [110,110,110], "severe_loss"),
            ([98,99,106], [112,111,112], "round_reversal"),
        ]:
            with self.subTest(reason=reason):
                h = replay(plan(), first, second)["history"][-1]
                self.assertEqual(h["decision"], "rollback")
                self.assertIn(reason, h["reasons"])

    def test_retry_cannot_override_correctness(self):
        p = plan()
        first = reply(a.replay(p, [])[0]["next_trial"], [102,99,104])
        req = a.replay(p, [first])[0]["next_trial"]
        retry = reply(req, [140]*3, unsafe=True)
        res = a.replay(p, [first, retry])[0]
        self.assertEqual(res["history"][-1]["decision"], "rollback")
        self.assertIn("quality_or_output_changed",res["history"][-1]["reasons"])
        self.assertEqual(res["retained"], a.starting(p))

    def test_slow_round_dominates_total_elapsed_time(self):
        p = plan()
        first = reply(a.replay(p, [])[0]["next_trial"], [120,120,6.1], bases=[100,100,10])
        req = a.replay(p, [first])[0]["next_trial"]
        retry = reply(req, [120]*3)
        last = a.replay(p, [first, retry])[0]["history"][-1]
        self.assertEqual(last["decision"], "rollback")
        self.assertGreater(last["evidence"]["mean_pct"], 0)
        self.assertLess(last["evidence"]["aggregate_pct"], -27)
        self.assertIn("aggregate_loss", last["reasons"])

    def test_measure_noise_not_target_rate(self):
        result = replay(plan(noise_pct=1), [100.5]*3, [100.6]*3)
        self.assertEqual([r["decision"] for r in result["history"]], ["retry", "rollback"])
        self.assertIn("within_noise", result["history"][-1]["reasons"])
        self.assertEqual(replay(plan(budget=1), [100.01]*3)["history"][0]["decision"], "rollback")
        result = replay(plan(), [100.4]*3, [100.5]*3)
        self.assertEqual(result["history"][-1]["decision"], "keep")
        p = plan()
        q = a.replay(p, [])[0]["next_trial"]
        jitter = reply(q, [92,102,112], bases=[90,100,110])
        h = a.replay(p, [jitter])[0]["history"][0]
        self.assertEqual(h["decision"], "retry")
        self.assertAlmostEqual(h["evidence"]["noise_pct"], 10)

    def test_no_same_order_bias_in_retries(self):
        res = replay(plan(), [101,99,103])
        self.assertEqual(res["next_trial"]["order"], ["BA","AB","BA"])
        self.assertEqual(res["next_trial"]["base"], res["history"][0]["base"])
        self.assertEqual(res["next_trial"]["candidate"], res["history"][0]["candidate"])

    def test_reject_unversioned_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = plan()
            path = Path(tmp)/"old.json"
            old = dict(schema="autotune-v1", plan_sha256=a.sha(p), events=[], runner=None)
            a.save(path, old)
            with self.assertRaisesRegex(ValueError, "fresh state"):
                a.read_state(path, p)


class Interactions(unittest.TestCase):
    def test_joint_only_gain_and_replay(self):
        for allowed in ("auto", [["packing","kernel"]]):
            p = plan(interactions=allowed)
            res = replay(p, [97]*3, [95]*3)
            joint = res["next_trial"]
            self.assertEqual(joint["changed"], "kernel+packing")
            self.assertEqual(joint["candidate"], dict(kernel=True, packing=True))
            self.assertEqual(joint["base"], a.starting(p))
            res = replay(p, [97]*3, [95]*3, [125]*3)
            self.assertEqual(res["history"][-1]["decision"], "keep")
            self.assertEqual(res["retained"], joint["candidate"])
            self.assertIsNone(res["next_trial"])
            self.assertFalse(res["release_authorized"])

    def test_no_unapproved_or_unsafe_combination(self):
        self.assertIsNone(replay(plan(), [97]*3, [95]*3)["next_trial"])
        p = plan(interactions="auto")
        req = a.replay(p, [])[0]["next_trial"]
        bad = reply(req, [120]*3, unsafe=True)
        req2 = a.replay(p, [bad])[0]["next_trial"]
        res = a.replay(p, [bad, reply(req2, [97]*3)])[0]
        self.assertIsNone(res["next_trial"])
        self.assertIsNone(replay(plan(budget=2, interactions="auto"),[97]*3,[95]*3)["next_trial"])

    def test_joint_obeys_retry_and_uses_both_singles(self):
        p = plan(interactions="auto")
        res = replay(p, [97]*3, [95]*3, [90,110,110], [90,110,110])
        self.assertEqual(res["history"][-1]["changed"], "kernel+packing")
        self.assertEqual(res["history"][-1]["decision"], "rollback")
        self.assertEqual(res["retained"], a.starting(p))
        self.assertIsNone(res["next_trial"])

    def test_failed_pair_cannot_return_after_a_different_joint_win(self):
        p = plan(interactions="auto", budget=7, space={
            k:dict(focus="compute", values=[False,True]) for k in ("a","b","c")})
        events = []
        for score in [98,97,96]:
            events.append(reply(a.replay(p, events)[0]["next_trial"], [score]*3))
        req = a.replay(p,events)[0]["next_trial"]
        self.assertEqual(req["changed"],"a+b")
        bad = reply(req, [])
        bad["reply"]["state_ok"] = False
        events.append(bad)
        req = a.replay(p,events)[0]["next_trial"]
        self.assertEqual(req["changed"],"a+c")
        events.append(reply(req,[109]*3))
        report = a.replay(p,events)[0]
        self.assertEqual(report["retained"],dict(a=True,b=False,c=True))
        self.assertIsNone(report["next_trial"])

    def test_legacy_and_invalid_plans(self):
        legacy = plan()
        legacy.pop("interactions",None)
        legacy.pop("noise_pct",None)
        a.validate(legacy)
        for invalid in [True, "all", [["kernel"]], [["kernel","kernel"]], [["other","kernel"]],
                        [["kernel","packing"],["packing","kernel"]]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                a.validate(plan(interactions=invalid))
        for value in (True,-1,float("nan")):
            with self.assertRaises(ValueError):
                a.validate(plan(noise_pct=value))


class Focus(unittest.TestCase):
    def test_cpu_hint_requires_cpu_target(self):
        p = plan()
        p["space"]["packing"]["operation"] = "matmul"
        data = dict(schema="profile-trace-v1", synthetic=False, bottleneck="host",
                    cpu=dict(focus="compute", operations=[dict(operation="matmul")]))
        for target, expected in [("cpu-t1","packing"), ("ascend-4","kernel")]:
            p["context"]["hardware"] = target
            t = a.replay(p, [], a.profile_hint(data, p))[0]["next_trial"]
            self.assertEqual(t["changed"], expected)
        p["context"]["hardware"] = "cpu"
        data["cpu"]["focus"] = "unknown"
        self.assertNotIn("operation", a.profile_hint(data,p))
        p["space"]["packing"]["operation"] = "path/to/user/source"
        with self.assertRaises(ValueError):
            a.validate(p)


if __name__ == "__main__":
    unittest.main()
