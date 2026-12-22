"""Tests for gemma4_mxfp8.py: the checks before a download, the checksums, and a conversion of a tiny synthetic checkpoint.

    python3 -m unittest discover -s tools/convert -p 'test_gemma4_mxfp8.py'"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gemma4_mxfp8 as M  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

H, FF, MOE_FF, EXPERTS, VOCAB, HD, LAYERS = 128, 128, 64, 2, 261, 64, 2
SHARD = "model-00001-of-00001.safetensors"


def write_checkpoint(d: Path, **text) -> None:
    rng = np.random.default_rng(3)
    tens = {}

    def add(name, *shape):
        x = np.abs(rng.standard_normal(shape).astype(np.float32)) + np.float32(0.1)
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    T = "model.language_model."
    add(T + "embed_tokens.weight", VOCAB, H)
    add(T + "norm.weight", H)
    for l in range(LAYERS):
        L = f"{T}layers.{l}."
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                  "post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"):
            add(L + n + ".weight", H)
        for n in ("q_proj", "k_proj", "v_proj"):
            add(L + f"self_attn.{n}.weight", 2 * HD, H)
        add(L + "self_attn.o_proj.weight", H, 2 * HD)
        add(L + "self_attn.q_norm.weight", HD)
        add(L + "self_attn.k_norm.weight", HD)
        add(L + "mlp.gate_proj.weight", FF, H)
        add(L + "mlp.up_proj.weight", FF, H)
        add(L + "mlp.down_proj.weight", H, FF)
        add(L + "layer_scalar", 1)
        add(L + "experts.gate_up_proj", EXPERTS, 2 * MOE_FF, H)
        add(L + "experts.down_proj", EXPERTS, H, MOE_FF)
        add(L + "router.per_expert_scale", EXPERTS)
        add(L + "router.proj.weight", EXPERTS, H)
        add(L + "router.scale", H)
    d.mkdir(parents=True, exist_ok=True)
    write_safetensors(d / SHARD, tens)
    (d / M.INDEX).write_text(json.dumps({"weight_map": {k: SHARD for k in tens}}))
    tc = {"model_type": "gemma4_text", "enable_moe_block": True, "num_hidden_layers": LAYERS, "hidden_size": H,
          "intermediate_size": FF, "moe_intermediate_size": MOE_FF, "num_experts": EXPERTS, "top_k_experts": 1,
          "vocab_size": VOCAB, "layer_types": ["sliding_attention", "full_attention"], "num_attention_heads": 2,
          "num_key_value_heads": 2, "num_global_key_value_heads": 2, "head_dim": HD, "global_head_dim": HD,
          "hidden_activation": "gelu_pytorch_tanh", "max_position_embeddings": 64, "rms_norm_eps": 1e-6,
          "sliding_window": 16, "final_logit_softcapping": 30.0,
          "rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6},
                              "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}
    tc.update(text)
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "image_token_id": 7, "text_config": tc}))
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "byte_fallback": True, "merges": [["a", "b"]],
                  "vocab": {"a": 0, "b": 1, "ab": 2, "▁": 3} | {f"<0x{b:02X}>": 5 + b for b in range(256)}},
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "added_tokens": [{"id": 4, "content": "<eos>", "special": True}]}))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
    (d / M.TEMPLATE).write_text("the checkpoint's template")


def hub_record(d: Path) -> dict:
    files = {}
    for p in d.iterdir():
        data = p.read_bytes()
        lfs = p.suffix == ".safetensors"
        files[p.name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest() if lfs else None,
                         "blob": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}
    return {"sha": "c" * 40, "dtypes": ["BF16"], "files": files}


class Gemma4Mxfp8(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.ck, self.out = self.d / "tiny-model", self.d / "packs" / "tiny.basalt"
        write_checkpoint(self.ck)

    def main(self, *args) -> tuple[int, str]:
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            code = M.main([str(a) for a in args])
        return code, text.getvalue()

    def refuses(self, reason: str, *args, model=None):
        code, text = self.main(model or self.ck, "--no-drafter", "--out", self.out, *args)
        self.assertEqual(code, 1, text)
        self.assertRegex(text, reason)

    def hub(self, corrupt: str | None = None, info: dict | None = None):
        """The hub as the checkpoint directory; returns the names each download asked for."""
        asked = []

        def download(src, names):
            asked.append(names)
            src.dir.mkdir(parents=True, exist_ok=True)
            for n in names:
                data = (self.ck / n).read_bytes()
                (src.dir / n).write_bytes(data[:-1] + bytes([data[-1] ^ 1]) if n == corrupt else data)

        for name, fake in (("hub_info", lambda *_: info or hub_record(self.ck)), ("hub_download", download)):
            p = mock.patch.object(M, name, fake)
            p.start()
            self.addCleanup(p.stop)
        return asked

    def test_a_hub_repo_converts_with_the_given_template_and_every_expert_in_mxfp8(self):
        self.hub()
        template = self.d / "mine.jinja"
        template.write_text("my template")
        code, text = self.main("someone/tiny-model", "--no-drafter", "--out", self.out, "--chat-template", template,
                               "--workers", 1)
        self.assertEqual(code, 0, text)
        pack = ModelFile(str(self.out))
        meta = json.loads(pack.read("meta"))
        self.assertEqual(meta["gguf_kv"]["tokenizer.chat_template"], "my template")
        self.assertEqual((meta["name"], meta["checkpoint"]["dir"]), ("tiny model", "tiny-model-cccccccccccc"))
        rows = [r.split() for r in pack.read("experts.layout").decode().splitlines() if not r.startswith("#")]
        self.assertEqual([r[:3] for r in rows], [[str(l), "46", "46"] for l in range(LAYERS)])
        record = self.out.with_suffix(".source.txt").read_text()
        for want in ("c" * 40, M.sha256(self.ck / SHARD), M.sha256(template), M.sha256(self.out)):
            self.assertIn(want, record)
        kept = self.out.parent / "downloads" / "tiny-model-cccccccccccc"
        self.assertEqual((kept / M.TEMPLATE).read_text(), "the checkpoint's template")

    def test_a_dry_run_downloads_no_weights(self):
        asked = self.hub()
        code, text = self.main("someone/tiny-model", "--no-drafter", "--out", self.out, "--dry-run")
        self.assertEqual(code, 0, text)
        self.assertEqual(len(asked), 1)
        self.assertNotIn(SHARD, asked[0])
        self.assertFalse(self.out.exists())

    def test_a_file_that_differs_from_the_hub_is_refused(self):
        for name in (SHARD, "config.json"):
            with self.subTest(name):
                self.hub(corrupt=name)
                self.refuses("does not match the hub's checksum", model="someone/tiny-model")
                self.assertFalse(self.out.exists())

    def test_weights_without_bf16_are_refused_before_their_download(self):
        asked = self.hub(info=dict(hub_record(self.ck), dtypes=["F16"]))
        self.refuses("reads BF16", model="someone/tiny-model")
        self.assertEqual(len(asked), 1)

    def test_a_model_without_routed_experts_is_refused(self):
        write_checkpoint(self.ck, enable_moe_block=False)
        self.refuses("routed experts")

    def test_experts_under_other_names_are_refused(self):
        p = self.ck / M.INDEX
        p.write_text(p.read_text().replace("layers.1.experts.down_proj", "layers.1.experts.0.down_proj"))
        self.refuses("no model.language_model.layers.1.experts.down_proj")

    def test_a_checkpoint_without_a_template_needs_one(self):
        (self.ck / M.TEMPLATE).unlink()
        self.refuses("pass --chat-template")

    def test_a_full_disk_is_refused(self):
        with mock.patch.object(M.shutil, "disk_usage", return_value=mock.Mock(free=1000)):
            self.refuses("not enough space")

    def test_an_existing_pack_needs_force(self):
        self.out.parent.mkdir()
        self.out.write_bytes(b"pack")
        self.refuses("use --force")
        self.assertEqual(self.out.read_bytes(), b"pack")


if __name__ == "__main__":
    unittest.main()
