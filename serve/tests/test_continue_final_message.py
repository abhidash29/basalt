"""chat_template_kwargs.continue_final_message on Qwen4: a final assistant message of reasoning alone is the open start of
the reply (`<|im_start|>assistant\n<think>` and that reasoning as written), which the model continues as reasoning, closes
and answers; without the flag the message is a finished turn as before. Text only: no engine, no pack."""
import threading
import unittest

from serve.frontend import openai_to_messages
from serve.models.qwen import Qwen
from serve.tests.test_qwen4_encoder import Tok, service
from serve.tests.test_reasoning_effort import TEMPLATE, tier_service

PREFILL = "Cast: Mara, Petra.\nScene: the docks, night. Whisper: she lies about the key. </think> stays text\n"
HISTORY = [{"role": "system", "content": "Narrate."}, {"role": "user", "content": "Go on."}]
TRAILING = {"role": "assistant", "content": "", "reasoning_content": PREFILL}


def render(svc, messages, **template_kw):
    req = {"messages": messages, "reasoning_effort": "high"}
    if template_kw:
        req["chat_template_kwargs"] = template_kw
    msgs, tools, kw = openai_to_messages(req)
    return svc.render_text(msgs, tools, svc.thinking_kwargs(kw))


class ContinueFinalMessage(unittest.TestCase):
    def test_the_reasoning_is_the_open_start_of_the_reply(self):
        svc = service()
        prompt, plain, _ = render(svc, HISTORY + [TRAILING], continue_final_message=True)
        fresh = render(svc, HISTORY)[0]
        self.assertTrue(fresh.endswith("<|im_start|>assistant\n<think>"))
        self.assertEqual(prompt, fresh + PREFILL)                      # as written: not stripped, nothing after it
        self.assertIn((len(fresh), len(prompt)), plain)                  # data: its `</think>` is text, not the tag

    def test_without_the_flag_the_final_message_is_a_finished_turn(self):
        svc = service()
        for template_kw in ({}, {"continue_final_message": False}):
            with self.subTest(template_kw=template_kw):
                prompt = render(svc, HISTORY + [TRAILING], **template_kw)[0]
                self.assertIn("<think>" + PREFILL.strip() + "</think><|im_end|>\n<|im_start|>assistant\n<think>", prompt)
                self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))

    def test_refused(self):
        svc = service()
        cases = {
            "thinking off": ([TRAILING], {"reasoning_effort": "none"}),
            "an answer": ([dict(TRAILING, content="Hello.")], {}),
            "a call": ([dict(TRAILING, tool_calls=[{"function": {"name": "f", "arguments": "{}"}}])], {}),
            "no reasoning": ([{"role": "assistant", "content": ""}], {}),
            "a user turn last": ([], {}),
        }
        for name, (tail, extra) in cases.items():
            with self.subTest(name):
                req = {"messages": HISTORY + tail, "reasoning_effort": "high",
                       "chat_template_kwargs": {"continue_final_message": True}, **extra}
                msgs, tools, kw = openai_to_messages(req)
                with self.assertRaises(ValueError):
                    svc.render_text(msgs, tools, svc.thinking_kwargs(kw))
        with self.assertRaises(ValueError):
            openai_to_messages({"messages": HISTORY, "chat_template_kwargs": {"continue_final_message": "yes"}})
        other = tier_service(Qwen(), TEMPLATE.read_text(encoding="utf-8"))     # a dialect that cannot continue
        msgs, tools, kw = openai_to_messages({"messages": HISTORY + [TRAILING],
                                              "chat_template_kwargs": {"continue_final_message": True}})
        with self.assertRaises(ValueError):
            other.render_text(msgs, tools, other.thinking_kwargs(kw))

    def test_the_continuation_streams_as_reasoning_then_the_answer(self):
        svc = service(Tok())
        msgs, tools, kw = openai_to_messages({"messages": HISTORY + [TRAILING], "reasoning_effort": "high",
                                              "chat_template_kwargs": {"continue_final_message": True}})
        prompt, thinking, _ = svc.prepare(msgs, tools, kw)
        self.assertTrue(thinking)
        tail = svc.tok.encode(PREFILL, parse_special=False)                 # its `</think>` as text, not the tag
        self.assertEqual(prompt[-len(tail):], tail)
        reply = svc.tok.encode("She hesitates.", parse_special=False) + svc.tok.encode("</think>", parse_special=True) \
            + svc.tok.encode("Mara turns.", parse_special=False) + svc.tok.encode("<|im_end|>", parse_special=True)
        svc.engine.script = svc.engine.scripts[0] = reply
        evs = [ev for kind, ev in svc.run(svc.tok.encode("x"), thinking, None, 1024, {}, threading.Event())
               if kind == "event"]
        self.assertEqual([e.kind for e in evs if e.text][0], "reasoning")
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "She hesitates.")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Mara turns.")


if __name__ == "__main__":
    unittest.main()
