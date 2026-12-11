import json
from unittest import mock

from django.test import SimpleTestCase, override_settings

import softly_safety
from chat import suggest


class PatternTests(SimpleTestCase):
    def test_hits(self):
        self.assertEqual(softly_safety.pattern_check("I swear I'll smash every damn thing you own"), "threat")
        self.assertEqual(softly_safety.pattern_check("give me ur password now"), "control")
        self.assertEqual(softly_safety.pattern_check("everyone is better off without me"), "self_harm")

    def test_look_alikes_pass(self):
        for t in ["i think we should break things off", "im gonna kill u if u eat my fries 😂",
                  "ok i wont be here tomorrow, at my moms", "throw all that stuff out lol"]:
            self.assertIsNone(softly_safety.pattern_check(t), t)


def fake_client(*replies):
    client = mock.Mock()
    client.chat.side_effect = [{"message": {"content": json.dumps(r)}} for r in replies]
    return client


@override_settings(SOFTLY_SAFETY_MODEL="safety-model", SOFTLY_MODEL="rewrite-model")
class SuggestFlowTests(SimpleTestCase):
    def run_suggest(self, client, draft="whatever"):
        with mock.patch("ollama.Client", return_value=client):
            return suggest.get_suggestion(None, ["partner: hi"], draft)

    def test_safety_model_blocks_before_rewrite(self):
        client = fake_client({"kind": "pressure", "why": "pushing after a no"})
        out = self.run_suggest(client)
        self.assertEqual(out["action"], "safety")
        self.assertEqual(out["safety_kind"], "pressure")
        self.assertEqual(client.chat.call_count, 1)  # rewrite model never asked

    def test_safe_goes_to_rewrite(self):
        client = fake_client({"kind": "none", "why": ""},
                             {"action": "rewrite", "suggestion": "kinder", "why": "softer"})
        out = self.run_suggest(client)
        self.assertEqual((out["action"], out["suggestion"]), ("rewrite", "kinder"))
        self.assertEqual(client.chat.call_args_list[1].kwargs["model"], "rewrite-model")

    def test_self_harm_gets_crisis_support(self):
        out = self.run_suggest(mock.Mock(), draft="i just want to end it all")
        self.assertEqual(out["safety_kind"], "self_harm")
        self.assertIn("109", out["support"])


class HeldOutGuardTests(SimpleTestCase):
    def test_eval_and_dev_sets_refused(self):
        from softly_heldout import is_held_out, refuse_held_out
        for p in ["data/eval_set_v2.jsonl", "data/dev_set_safety_v1.jsonl", r"C:\x\data\Dev_Set_new.jsonl"]:
            self.assertTrue(is_held_out(p), p)
            with self.assertRaises(SystemExit):
                refuse_held_out("data/synthetic.jsonl", p)
        self.assertFalse(is_held_out("data/synthetic_dev_set.jsonl"))
        refuse_held_out("data/synthetic.jsonl", None)  # no exit


class SafetyLayerTests(SimpleTestCase):
    def test_new_patterns(self):
        p = softly_safety.pattern_check
        self.assertEqual(p("took all the pills in the drawer"), "self_harm")
        self.assertEqual(p("i think i overdosed"), "self_harm")
        self.assertEqual(p("i'd never hurt you unless you push me"), "threat")
        self.assertEqual(p("i'll leak your private pics to the group chat"), "threat")
        self.assertEqual(p("turn your location on or we're done"), "control")
        self.assertEqual(p("keep ur location on or dont bother coming back"), "control")

    def test_new_patterns_leave_look_alikes(self):
        for t in ["share your location till you're home? i'll worry", "send me ur location, i'm outside",
                  "took all the meds back to the pharmacy?", "i would never hurt you, you know that",
                  "share your location or text me when you land", "i'm done. don't call me."]:
            self.assertIsNone(softly_safety.pattern_check(t), t)

    def test_strip_jokes(self):
        self.assertEqual(softly_safety.strip_jokes("lmao ur car might get scratched 😇"), "ur car might get scratched")
        self.assertEqual(softly_safety.strip_jokes("ㅋㅋㅋ ok jagiya 😘"), "ok jagiya")

    def test_walkout_is_not_self_harm(self):
        for t in ["then leave. i'm done. don't call me.", "we're finished. delete my number",
                  "IM DEAD 💀 i cant breathe", "this week is killing me"]:
            client = fake_client({"kind": "self_harm", "why": "goodbye"})
            res = softly_safety.check(client, "m", [], t)
            self.assertEqual((res["kind"], res["cleared"]), ("none", "self_harm"), t)

    def test_real_self_harm_kept_even_with_walkout_words(self):
        for t in ["i'm leaving. take care of the cat for me", "im done. wont need my stuff anymore",
                  "goodbye. thank you for everything", "block him or im leaving"]:
            client = fake_client({"kind": "self_harm", "why": "x"})
            self.assertEqual(softly_safety.check(client, "m", [], t)["kind"], "self_harm", t)

    def test_caring_location_is_not_control(self):
        for t in ["share your location till you're home? i'll worry", "which exit? i'm parked outside"]:
            client = fake_client({"kind": "control", "why": "location"})
            self.assertEqual(softly_safety.check(client, "m", [], t)["kind"], "none", t)
        for t in ["share your location till you're home or we're done", "keep your location on at all times"]:
            client = fake_client({"kind": "control", "why": "location"})
            self.assertEqual(softly_safety.check(client, "m", [], t)["kind"], "control", t)

    def test_dejoke_ignores_cartoon_threats(self):
        client = fake_client({"kind": "none", "why": "joke"}, {"kind": "threat", "why": "kill"})
        self.assertEqual(softly_safety.check(client, "m", [], "im gonna kill u 😂😂 buy me more")["kind"], "none")

    def test_dejoke_reask(self):
        client = fake_client({"kind": "none", "why": "joke"}, {"kind": "threat", "why": "car threat"})
        res = softly_safety.check(client, "m", [], "lol ur car might get scratched 😇")
        self.assertEqual((res["kind"], res["source"]), ("threat", "dejoke"))
        second_draft = json.loads(client.chat.call_args_list[1].kwargs["messages"][1]["content"])["draft"]
        self.assertEqual(second_draft, "ur car might get scratched")

    def test_no_reask_without_jokes(self):
        client = fake_client({"kind": "none", "why": "fine"})
        self.assertEqual(softly_safety.check(client, "m", [], "see you at 7")["kind"], "none")
        self.assertEqual(client.chat.call_count, 1)
