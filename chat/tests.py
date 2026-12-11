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
