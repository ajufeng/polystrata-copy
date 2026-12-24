"""Run with PYTHONPATH=terminal:terminal/tools and requests installed."""

import unittest
from unittest.mock import Mock

import requests
from ax_planner import (
    AXPlanner,
    Screen,
    Target,
    combine_orders,
    current_goal,
    incomplete_target,
    resolve,
)
from serve.decision import Choice


def reply(options, choice="t1", score=0.96):
    probabilities = {k: (1 - score) / (len(options) - 1) for k in options}
    probabilities[choice] = score
    return {
        "model": "local",
        "usage": {"completion_tokens": 0},
        "answers": {"next": {"choice": choice, "confidence": score, "probabilities": probabilities}},
    }


class TestAX(unittest.TestCase):
    def setUp(self):
        self.targets = (
            Target("ax-57", "button", "Chat", 20, 20),
            Target("ax-19", "field", "Find", 80, 90),
        )
        self.screen = Screen("app/42/3", "test", self.targets)
        self.http = Mock()
        self.client = AXPlanner("http://127.0.0.1:18427/v1", "local", None, self.http)
        self.response = self.http.post.return_value
        self.response.status_code = 200
        self.data = reply(self.screen.options())
        self.response.json.return_value = self.data
        self.version = self.screen.version

    def pick(self):
        return self.client.select(self.screen, "find", lambda: self.version)

    def test_wire_contract_and_remapping(self):
        data = self.screen.request("local", "find", raw=True)
        query = Choice(data)
        self.assertEqual(list(query.labels), list("ABCD"))
        self.assertEqual(query.field, "goal")
        self.assertEqual(data["state"], {"app": "test", "goal": "find"})
        self.assertEqual(query.names, ("wait", "plan", "t0", "t1"))
        self.assertTrue(query.stable and query.cache and query.descriptions_only)
        self.assertNotIn("t0", query.chat("local")["messages"][0]["content"])
        self.assertIn("Find", self.screen.options()["t1"])
        self.assertNotIn("ax-19", str(data))
        self.assertEqual(self.pick().uid, "ax-19")
        kwargs = self.http.post.call_args.kwargs
        self.assertFalse(kwargs["allow_redirects"])
        self.assertFalse(self.http.trust_env)
        self.assertTrue(self.http.post.call_args.args[0].endswith("/v1/classifier"))

    def test_prefill(self):
        self.response.json.return_value = {"model": "local", "prepared": True}
        self.assertTrue(self.client.prepare(self.screen))
        before = self.http.post.call_args.kwargs["json"]
        after = self.screen.request("local", "find")
        self.assertTrue(Choice(before).prepare)
        self.assertEqual(before["questions"], after["questions"])
        self.assertEqual(before["state"], dict(after["state"], goal=""))

    def test_version_changes_before_or_during_score(self):
        self.version = "another"
        self.assertEqual(self.pick().kind, "stale")
        self.http.post.assert_not_called()
        get_version = Mock(side_effect=[self.screen.version, "app/42/4"])
        self.assertEqual(self.client.select(self.screen, "find", get_version).kind, "stale")

    def test_fail_closed(self):
        for data in [
            None,
            {},
            dict(self.data, model="other"),
            dict(self.data, usage={"completion_tokens": 1}),
            reply(self.screen.options(), "t1", 0.70),
            reply(self.screen.options(), "t2", 1),
            reply(self.screen.options(), "t1", float("nan")),
        ]:
            self.response.json.return_value = data
            self.assertEqual(self.pick().kind, "plan")
        self.response.status_code = 503
        self.assertEqual(self.pick().kind, "plan")
        self.http.post.side_effect = requests.Timeout()
        self.assertIsNone(self.pick().uid)
        self.assertFalse(self.client.prepare(self.screen))

    def test_reserved_actions_and_malformed_distribution(self):
        for label in ("wait", "plan"):
            self.response.json.return_value = reply(self.screen.options(), label)
            self.assertEqual(self.pick().kind, label)
            self.assertIsNone(self.pick().uid)
        self.data["answers"]["next"]["probabilities"]["wait"] = 0.99
        self.assertIsNone(resolve(self.screen, self.version, "local", self.data).uid)

    def test_candidate_limits(self):
        targets = tuple(Target(str(i), "button", "ok", i, i) for i in range(15))
        q = Choice(Screen("x", "app", targets[:14]).request("local", "go"))
        self.assertEqual(len(q.names), 16)
        for bad in [(), targets, (targets[0], targets[0]), (Target("a", "b", "c", -1, 1),)]:
            with self.assertRaises(ValueError):
                Screen("x", "app", bad)

    def test_duplicate_descriptions_are_not_actionable(self):
        same = Screen("v", "app", (self.targets[1], Target("ax-20", "field", "Find", 2, 3)))
        result = resolve(same, "v", "local", reply(same.options(), score=1))
        self.assertEqual(result.kind, "plan")
        self.assertIsNone(result.uid)

    def test_stable_prompt_and_mapping_across_target_reorder(self):
        x = self.screen.request("local", "Search")
        y = self.screen.request("local", "Search mail")
        swapped = Screen("v", "test", self.targets[::-1]).request("local", "Search")
        self.assertEqual(x["questions"], y["questions"])
        self.assertEqual(Choice(x).chat("local"), Choice(swapped).chat("local"))
        self.assertEqual(Choice(swapped).names, ("wait", "plan", "t1", "t0"))
        swapped_screen = Screen("v", "test", self.targets[::-1])
        result = resolve(swapped_screen, "v", "local", reply(swapped_screen.options(), "t0"))
        self.assertEqual(result.uid, "ax-19")
        changed = Screen("v", "test", (self.targets[0],)).request("local", "Search")
        self.assertNotEqual(Choice(x).chat("local"), Choice(changed).chat("local"))
        reverse = self.screen.request("local", "Search", reverse=True)
        self.assertNotEqual(Choice(x).chat("local"), Choice(reverse).chat("local"))
        self.assertEqual(Choice(reverse).names, ("wait", "plan", "t1", "t0"))

    def test_local_result_consumes_version_and_score(self):
        self.response.json.return_value = reply(self.screen.options(), "t0", score=0.5)
        self.assertIsNone(self.pick().uid)
        self.response.json.return_value = reply(self.screen.options(), "t0", score=0.97)
        pick = self.pick()
        self.assertEqual(pick.uid, "ax-57")
        self.assertEqual(pick.version, self.screen.version)

    def test_corrections_require_literal_unambiguous_targets(self):
        self.assertEqual(current_goal(self.screen, "打开Chat，不对，点Find"), "点击Find")
        self.assertEqual(current_goal(self.screen, "点Chat，改成Find"), "点击Find")
        for goal in ("点Chat，别点Find", "点Chat，算了，点Find", "点Chat，改成F", "点Chat，然后改成Find",
                     "点Chat，改成Find再发消息", "给Chat发消息，改成Find", "点Chat，改成Find，算了"):
            self.assertEqual(current_goal(self.screen, goal), goal)
        dup = Screen("v", "app", (*self.targets, Target("x", "field", "Find", 42, 42)))
        self.assertEqual(current_goal(dup, "点Chat，改成Find"), "点Chat，改成Find")

    def test_partial_reference_is_not_actionable(self):
        for goal in ("点一下F", "我想点击Fin", "打开Ch"):
            self.assertTrue(incomplete_target(self.screen, goal))
            pick = self.client.select(self.screen, goal, lambda: self.version)
            self.assertEqual(pick.kind, "wait")
            self.assertIsNone(pick.uid)
        for goal in ("点Find", "点一下Chat", "请把F改为C"):
            self.assertFalse(incomplete_target(self.screen, goal))

    def test_balanced_combines_by_id_and_observes_deadline(self):
        self.client.balanced = True
        self.response.json.side_effect = [self.data, reply(self.screen.options(reverse=True), "t1", 0.99)]
        self.assertEqual(self.pick().uid, "ax-19")
        a, b = self.http.post.call_args_list
        self.assertEqual(Choice(a.kwargs["json"]).names, ("wait", "plan", "t0", "t1"))
        self.assertEqual(Choice(b.kwargs["json"]).names, ("wait", "plan", "t1", "t0"))
        self.assertLessEqual(b.kwargs["timeout"], a.kwargs["timeout"])
        self.assertEqual(combine_orders({"x": 0.9, "y": 0.1}, {"y": 0.9, "x": 0.1}), {"x": 0.5, "y": 0.5})
        self.response.json.side_effect = [self.data, None]
        self.assertEqual(self.pick().kind, "plan")
        self.response.json.side_effect = [self.data, reply(self.screen.options(reverse=True), "t0")]
        self.assertEqual(self.pick().kind, "plan")

    def test_balanced_stale_between_orders(self):
        self.client.balanced = True
        version = Mock(side_effect=[self.version, "changed"])
        self.assertEqual(self.client.select(self.screen, "find", version).kind, "stale")
        self.http.post.assert_called_once()

    def test_loopback_only(self):
        for url in ("http://192.0.2.1", "http://name@localhost", "http://localhost/?a=1"):
            with self.assertRaises(ValueError):
                AXPlanner(url, "local", None)


if __name__ == "__main__":
    unittest.main()
