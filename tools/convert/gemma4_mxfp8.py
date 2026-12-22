#!/usr/bin/env python3
"""An all-MXFP8 pack from a Gemma 4 26B-A4B checkpoint or a fine-tune of it, download included.

Usage, from the root of the Basalt checkout:

    python3 tools/convert/gemma4_mxfp8.py MODEL --out PACK.basalt [--chat-template FILE] [--name NAME] [--dry-run]

Example, a fine-tune with a custom chat template. Run it with --dry-run first: that checks the repo and the disk space
without downloading the weights. Then run it again without:

    python3 tools/convert/gemma4_mxfp8.py ReadyArt/Melody1437-26B-A4B-v2.0 \\
        --name "Melody1437 26B A4B v2.0" \\
        --chat-template ~/workdir/crystal/config/llama-swap/chat-templates/gemma4-26B-template.jinja \\
        --out ~/models/model-store/basalt/melody1437-26b-rebuild/pack/Melody1437-26B-A4B-v2.0-MXFP8.basalt \\
        --dry-run

--out names a new pack: an existing one is refused without --force. --revision pins the model to a commit, --no-drafter
leaves speculative drafting out, and --downloads moves the hub files from downloads/ beside the pack to another disk.

MODEL and --drafter are each a Hugging Face repo or a local checkpoint directory. In order:

  1. resolve each repo's revision to a commit, fetch its small files and refuse a checkpoint convert.py cannot take,
     before any weights are downloaded (--dry-run stops here)
  2. download the weights with `uvx hf` (a rerun resumes) and check every file against the hub's checksums
  3. run convert.py with every expert layer in MXFP8 and, with --chat-template, that template in place of the
     checkpoint's: the pack holds its template, so another one needs another conversion
  4. write PACK.source.txt: revisions, checksums, the template's hash, the command and the pack's own checksum

The downloads are kept; the last lines say where they are. Needs numpy, and uvx for a hub repo.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import importlib.util
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
DRAFTER = "google/gemma-4-26B-A4B-it-assistant"
REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")
SHARD = re.compile(r"model-\d+-of-\d+\.safetensors")
SMALL = re.compile(r"[^/]+\.(json|jinja)|README\.md|LICENSE[^/]*")
INDEX, WHOLE, TEMPLATE = "model.safetensors.index.json", "model.safetensors", "chat_template.jinja"
LAYER = "model.language_model.layers."
PACK_SHARE = 0.6            # upper bound on the pack's size as a share of the BF16 weights
SPARE_BYTES = 1 << 30
# Runs in huggingface_hub's own environment, so a gated or private repo resolves with the `hf auth login` token
HUB_INFO = """
import json, sys
from huggingface_hub import HfApi
i = HfApi().model_info(sys.argv[1], revision=sys.argv[2], files_metadata=True)
print(json.dumps({"sha": i.sha, "dtypes": list((i.safetensors.parameters if i.safetensors else None) or {}),
                  "files": {s.rfilename: {"size": s.size, "sha256": s.lfs.sha256 if s.lfs else None, "blob": s.blob_id}
                            for s in i.siblings}}))
"""


class Refused(Exception):
    pass


@dataclasses.dataclass
class Source:
    """A checkpoint directory; for a hub repo also its commit and the hub's record of each file."""
    dir: pathlib.Path
    repo: str | None = None
    revision: str | None = None
    dtypes: tuple = ()
    files: dict = dataclasses.field(default_factory=dict)


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    try:
        return subprocess.run([str(c) for c in cmd], check=True, **kw)
    except FileNotFoundError:
        raise Refused(f"{cmd[0]} not found")
    except subprocess.CalledProcessError as e:
        raise Refused(f"{cmd[0]} failed with exit code {e.returncode}")


def hub_info(repo: str, revision: str) -> dict:
    p = run(["uvx", "--from", "huggingface_hub", "python", "-I", "-c", HUB_INFO, repo, revision],
            stdout=subprocess.PIPE, text=True)
    return json.loads(p.stdout)


def hub_download(src: Source, names: list[str]) -> None:
    run(["uvx", "hf", "download", src.repo, *names, "--revision", src.revision, "--local-dir", src.dir,
         "--max-workers", "1"])


def resolve(what: str, revision: str | None, downloads: pathlib.Path) -> Source:
    if pathlib.Path(what).is_dir():
        if revision:
            raise Refused(f"{what} is a local directory: a revision goes with a hub repo")
        return Source(pathlib.Path(what).resolve())
    if not REPO.fullmatch(what):
        raise Refused(f"{what} is neither a directory nor an OWNER/MODEL repo")
    info = hub_info(what, revision or "main")
    # The commit in the name keeps two revisions' files apart
    d = downloads / f"{what.split('/')[1]}-{info['sha'][:12]}"
    return Source(d, what, info["sha"], tuple(info["dtypes"]), info["files"])


def fetch_small(src: Source) -> None:
    if src.repo:
        names = sorted(n for n in src.files if SMALL.fullmatch(n))
        if not names:
            raise Refused(f"{src.repo} has no config.json")
        hub_download(src, names)
        verify(src, names)


def read_json(src: Source, name: str) -> dict:
    p = src.dir / name
    if not p.is_file():
        raise Refused(f"{src.repo or src.dir}: no {name}")
    return json.loads(p.read_text(encoding="utf-8"))


def weight_files(src: Source) -> list[str]:
    """The files the converter reads the weights from."""
    have = set(src.files) if src.repo else {p.name for p in src.dir.iterdir()}
    if WHOLE in have:
        return [WHOLE]
    if INDEX not in have:
        raise Refused(f"{src.repo or src.dir}: neither {WHOLE} nor {INDEX}")
    names = sorted(set(read_json(src, INDEX)["weight_map"].values()))
    for n in names:
        if not SHARD.fullmatch(n):
            raise Refused(f"{INDEX} names {n}, not a model-NNNNN-of-NNNNN.safetensors shard")
        if n not in have:
            raise Refused(f"{src.repo or src.dir}: {INDEX} names {n}, which is missing")
    return names


def check_model(src: Source, template: pathlib.Path | None) -> int:
    """Refuses what convert.py would, from the small files alone; returns the layer count."""
    cfg = read_json(src, "config.json")
    text = cfg.get("text_config") or {}
    if cfg.get("model_type") != "gemma4" or not text.get("enable_moe_block"):
        raise Refused(f"config.json: model_type {cfg.get('model_type')!r} with enable_moe_block "
                      f"{text.get('enable_moe_block')!r}; this takes a gemma4 with routed experts (the 26B-A4B)")
    layers = int(text["num_hidden_layers"])
    if src.dtypes and "BF16" not in src.dtypes:
        raise Refused(f"the weights are {', '.join(src.dtypes)}; convert.py reads BF16")
    read_json(src, "tokenizer.json")
    own = (src.dir / TEMPLATE).is_file() or read_json(src, "tokenizer_config.json").get("chat_template")
    if not template and not own:
        raise Refused("the checkpoint has no chat template: pass --chat-template")
    if (src.dir / INDEX).is_file():
        names = read_json(src, INDEX)["weight_map"]
        for l in range(layers):
            for t in ("experts.gate_up_proj", "experts.down_proj", "router.per_expert_scale"):
                if f"{LAYER}{l}.{t}" not in names:
                    raise Refused(f"{INDEX}: no {LAYER}{l}.{t}; the experts are not laid out as Google's checkpoint")
        if cfg.get("vision_config") and any(n.startswith("model.vision_tower.") for n in names):
            read_json(src, "processor_config.json")
    return layers


def check_drafter(src: Source) -> None:
    mt = read_json(src, "config.json").get("model_type")
    if mt != "gemma4_assistant":
        raise Refused(f"the drafter's model_type is {mt!r}, expected 'gemma4_assistant'")
    if weight_files(src) != [WHOLE]:
        raise Refused(f"the drafter is not one {WHOLE}")


def sha256(path: pathlib.Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(src: Source, names: list[str]) -> None:
    """Each file against the hub's record: the sha256 of a large (LFS) file, the git blob id of a small one."""
    for n in names:
        p, want = src.dir / n, src.files[n]
        if p.stat().st_size != want["size"]:
            raise Refused(f"{p}: {p.stat().st_size} bytes, the hub has {want['size']}")
        if want["sha256"]:
            ok = sha256(p) == want["sha256"]
        else:
            data = p.read_bytes()
            ok = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == want["blob"]
        if not ok:
            raise Refused(f"{p} does not match the hub's checksum: delete it and rerun")


def existing(path: pathlib.Path) -> pathlib.Path:
    while not path.exists():
        path = path.parent
    return path


def check_space(sources: list[Source], out: pathlib.Path) -> None:
    need: dict[int, list] = {}

    def add(path, n):
        at = existing(path)
        need.setdefault(at.stat().st_dev, [at, 0])[1] += n

    weights = 0
    for s in sources:
        names = weight_files(s)
        if s.repo:
            total = sum(s.files[n]["size"] for n in names)
            held = sum(p.stat().st_size for p in s.dir.rglob("*") if p.is_file())   # finished and partial files
            add(s.dir, max(total - held, 0))
        else:
            total = sum((s.dir / n).stat().st_size for n in names)
        weights += total
    add(out.parent, int(weights * PACK_SHARE))
    for at, n in need.values():
        free = shutil.disk_usage(at).free
        print(f"disk: about {n / 1e9:.1f} GB needed at {at}, {free / 1e9:.1f} GB free")
        if free < n + SPARE_BYTES:
            raise Refused(f"not enough space at {at}")


@contextlib.contextmanager
def staged(src: Source, template: pathlib.Path | None):
    """The checkpoint directory; with a template, links to its files beside that template."""
    if not template:
        yield src.dir
        return
    with tempfile.TemporaryDirectory(prefix="gemma4-mxfp8-") as t:
        d = pathlib.Path(t) / src.dir.name   # the pack's meta records this name
        d.mkdir()
        for p in src.dir.iterdir():
            if not p.name.startswith(".") and p.name != TEMPLATE:
                (d / p.name).symlink_to(p)
        shutil.copyfile(template, d / TEMPLATE)
        yield d


def converter_revision() -> str:
    try:
        return subprocess.run(["git", "-C", str(HERE), "describe", "--always", "--dirty", "--abbrev=12", "--exclude=*"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def describe(role: str, src: Source) -> list[str]:
    lines = [f"{role}: {src.repo} revision {src.revision}" if src.repo else f"{role}: {src.dir} (local, no hub checksums)"]
    for n in weight_files(src) + [n for n in ("config.json", "tokenizer.json") if (src.dir / n).is_file()]:
        p = src.dir / n
        # verify() has already matched a hub file with its recorded sha256
        digest = (src.files.get(n) or {}).get("sha256") or sha256(p)
        lines.append(f"  {n}  {p.stat().st_size} bytes  sha256 {digest}")
    return lines


def convert(a) -> None:
    out = a.out.resolve()
    template = a.chat_template.resolve() if a.chat_template else None
    if out.exists() and not a.force:
        raise Refused(f"{out} exists (use --force to overwrite)")
    if template and not (template.is_file() and template.read_text(encoding="utf-8").strip()):
        raise Refused(f"{template} is missing or empty")
    if importlib.util.find_spec("numpy") is None:
        raise Refused(f"{sys.executable} has no numpy, which convert.py needs")
    downloads = (a.downloads or out.parent / "downloads").resolve()

    model = resolve(a.model, a.revision, downloads)
    drafter = None if a.no_drafter else resolve(a.drafter, a.drafter_revision, downloads)
    sources = [s for s in (model, drafter) if s]
    for s in sources:
        fetch_small(s)
    layers = check_model(model, template)
    if drafter:
        check_drafter(drafter)
    for s in sources:
        print(f"source: {s.repo or s.dir}" + (f" at {s.revision}" if s.repo else ""))
    print(f"experts: MXFP8 in all {layers} layers\ntemplate: {template or "the checkpoint's own"}")
    check_space(sources, out)
    if a.dry_run:
        print("dry run: nothing converted")
        return

    for s in sources:
        if s.repo:
            names = weight_files(s)
            hub_download(s, names)
            print(f"checking {s.repo} against the hub's checksums", flush=True)
            verify(s, names)
    out.parent.mkdir(parents=True, exist_ok=True)
    name = a.name or (model.repo or model.dir.name).split("/")[-1].replace("-", " ")
    with staged(model, template) as d:
        cmd = [sys.executable, "-I", HERE / "convert.py", "--checkpoint", d, "--experts-mxfp8", f"0-{layers - 1}",
               "--name", name, "--out", out]
        cmd += ["--drafter", drafter.dir] if drafter else []
        cmd += ["--workers", a.workers] if a.workers else []
        cmd += ["--force"] if a.force else []
        run(cmd)

    print("writing the source record", flush=True)
    record = [f"{name}: Gemma 4 26B-A4B, every expert layer MXFP8", ""]
    record += describe("model", model) + (describe("drafter", drafter) if drafter else ["drafter: none"])
    record += [f"chat template: {template}  sha256 {sha256(template)}" if template else "chat template: the checkpoint's own", "",
               f"converted {datetime.date.today()} by basalt {converter_revision()}", "  " + shlex.join(map(str, cmd)),
               f"pack: {out.name}  {out.stat().st_size} bytes  sha256 {sha256(out)}", ""]
    note = out.with_suffix(".source.txt")
    note.write_text("\n".join(record), encoding="utf-8")
    print(f"pack: {out}\nrecord: {note}")
    for s in sources:
        if s.repo:
            print(f"no longer needed: {s.dir}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="OWNER/MODEL on Hugging Face, or a checkpoint directory")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the pack to write")
    ap.add_argument("--revision", help="the model's branch, tag or commit (default: main)")
    ap.add_argument("--chat-template", type=pathlib.Path, help="a Jinja file to use instead of the checkpoint's template")
    ap.add_argument("--name", help="the pack's display name (default: the model's name)")
    ap.add_argument("--drafter", default=DRAFTER, help="the assistant drafter's repo or directory (default: %(default)s)")
    ap.add_argument("--drafter-revision", help="the drafter's branch, tag or commit (default: main)")
    ap.add_argument("--no-drafter", action="store_true", help="a pack without speculative drafting")
    ap.add_argument("--downloads", type=pathlib.Path, help="where hub files go (default: downloads/ beside the pack)")
    ap.add_argument("--workers", type=int, help="convert.py's worker processes")
    ap.add_argument("--dry-run", action="store_true", help="fetch only the small files, run the checks and stop")
    ap.add_argument("--force", action="store_true", help="overwrite an existing pack")
    a = ap.parse_args(argv)
    if a.no_drafter and (a.drafter != DRAFTER or a.drafter_revision):
        ap.error("--no-drafter excludes --drafter and --drafter-revision")
    try:
        convert(a)
    except Refused as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
