"""--splice PACK --ngram-file FILE --out NEW on a tiny synthetic qwen4exp pack: the table moves to FILE (a GGUF holding it
alone), NEW names it as the external section `ngram`, every other byte stays; a second pack shares an existing FILE, and a
FILE of another table is refused.

    python3 -m unittest discover -s tools/convert -p 'test_ngram_file.py'"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, ModelWriter  # noqa: E402

TABLE = "per_layer_token_embd.weight"
ROWS = 48


def table_bytes(seed: int) -> bytes:
    return bytes((i * 31 + seed) % 251 for i in range(ROWS * 170))


def write_pack(path: Path, table: bytes, embd: bytes) -> None:
    gguf = embd + b"\0" * (TENSOR_ALIGN - len(embd)) + table
    meta = {"format": "basalt", "version": 2, "gguf_kv": {"general.architecture": "qwen4exp"},
            "tensors": {"token_embd.weight": {"type": "F32", "type_id": 0, "shape": [len(embd) // 4], "bytes": len(embd),
                                              "offset": 0},
                        TABLE: {"type": "Q8_0", "type_id": 8, "shape": [160, ROWS], "bytes": len(table),
                                "offset": TENSOR_ALIGN}}}
    w = ModelWriter(str(path))
    w.add_bytes("dense", b"dense bytes")
    w.add_bytes("gguf", gguf)
    w.add_bytes("hc8", b"hc8 bytes")
    w.add_bytes("meta", json.dumps(meta).encode())
    w.close()


def run(*args):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args)], capture_output=True, text=True)


class NgramFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.table = table_bytes(1)
        self.a, self.b = self.d / "a.basalt", self.d / "b.basalt"
        write_pack(self.a, self.table, b"\1\2\3\4" * 8)
        write_pack(self.b, self.table, b"\5\6\7\0" * 8)
        (self.d / "out").mkdir()
        self.nf = self.d / "shared" / "table.gguf"
        self.nf.parent.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def splice(self, src, out):
        r = run("--splice", src, "--ngram-file", self.nf, "--out", out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_table_moves_to_a_shared_file(self):
        out = self.d / "out" / "a.basalt"
        self.splice(self.a, out)
        g = GGUFFile(self.nf)
        self.assertEqual([(t.name, t.shape, t.type_id) for t in g.tensors], [(TABLE, [160, ROWS], 8)])
        self.assertEqual(g.data_start % 4096, 0)
        self.assertEqual(self.nf.read_bytes()[g.data_start:], self.table)

        old, new = ModelFile(str(self.a)), ModelFile(str(out))
        for name in ("dense", "hc8"):
            self.assertEqual(old.read(name), new.read(name))
        meta = json.loads(new.read("meta"))
        ext = meta["external"]["ngram"]
        self.assertEqual(ext, {"file": "../shared/table.gguf", "offset": g.data_start, "bytes": len(self.table),
                               "sha256": hashlib.sha256(self.table).hexdigest()})
        self.assertEqual(meta["tensors"][TABLE]["section"], "ngram")
        self.assertEqual(meta["tensors"][TABLE]["offset"], 0)
        self.assertEqual(new.read("gguf")[:32], b"\1\2\3\4" * 8)
        self.assertLess(new.section("gguf")[1], TENSOR_ALIGN + 1)

    def test_a_second_pack_shares_the_file(self):
        self.splice(self.a, self.d / "out" / "a.basalt")
        before = os.stat(self.nf)
        self.splice(self.b, self.d / "out" / "b.basalt")
        after = os.stat(self.nf)
        self.assertEqual((before.st_ino, before.st_mtime_ns), (after.st_ino, after.st_mtime_ns))
        meta = json.loads(ModelFile(str(self.d / "out" / "b.basalt")).read("meta"))
        self.assertEqual(meta["external"]["ngram"]["file"], "../shared/table.gguf")

    def test_a_file_of_another_table_is_refused(self):
        self.splice(self.a, self.d / "out" / "a.basalt")
        c = self.d / "c.basalt"
        write_pack(c, table_bytes(2), b"\1\2\3\4" * 8)
        r = run("--splice", c, "--ngram-file", self.nf, "--out", self.d / "out" / "c.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("another table", r.stdout + r.stderr)
        self.assertFalse((self.d / "out" / "c.basalt").exists())

    def test_a_spliced_pack_is_not_spliced_again(self):
        out = self.d / "out" / "a.basalt"
        self.splice(self.a, out)
        r = run("--splice", out, "--ngram-file", self.nf, "--out", self.d / "out" / "again.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("external sections already", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
