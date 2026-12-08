"""Shared by Stage 1 and DPO: provenance hashes, checkpoint spacing, and S3-backed saving and resuming.

A run lives in S3 under runs/<run>/:
    <tag>-ckpt-NN/  adapter at each of the evenly spaced milestone steps (tag s1 or s2, NN = 01 .. 10)
    resume/         the latest full Trainer checkpoint (adapter, optimizer, scheduler, RNG), also saved every
                    `resume_every_min` minutes; deleted once the run is DONE
    log_history.json, meta.json, DONE (written last, a copy of meta.json)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from hg import storage

ROOT = Path(__file__).resolve().parents[3]
WORK = Path("/tmp/hg-runs")
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "src/hg").rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def milestones(total_steps: int, n: int) -> list[int]:
    return sorted({max(1, round(total_steps * i / n)) for i in range(1, n + 1)})


def is_done(run: str) -> bool:
    return storage.exists(f"runs/{run}/DONE")


def fetch_adapter(run: str, ckpt: str) -> Path:
    """Local copy of runs/<run>/<ckpt>/ (an adapter directory PEFT can load)."""
    for f in ADAPTER_FILES:
        path = storage.fetch(f"runs/{run}/{ckpt}/{f}")
    return path.parent


def download_resume(run: str, out: Path) -> Path | None:
    """The latest resume checkpoint from S3, downloaded into `out`, or None for a fresh run."""
    keys = storage.list_keys(f"runs/{run}/resume/")
    if not keys:
        return None
    name = keys[0].split("/resume/")[1].split("/")[0]
    storage.download_dir(f"runs/{run}/resume/{name}", out / name)
    print(f"resuming from {name}", flush=True)
    return out / name


def s3_checkpointing(run: str, tag: str, out: Path, marks: list[int], total: int, resume_every_min: float,
                     max_hours: float):
    """A TrainerCallback that saves at `marks` and every `resume_every_min`, mirrors saves to S3, and stops the
    run cleanly after `max_hours`. Returns (callback, state); state["timed_out"] says whether it stopped early."""
    from transformers import TrainerCallback

    prefix, started = f"runs/{run}", time.time()
    state = {"last_save": started, "timed_out": False}

    class S3Checkpointing(TrainerCallback):
        def on_step_end(self, args, s, control, **kw):
            now = time.time()
            if s.global_step in marks or now - state["last_save"] > resume_every_min * 60:
                control.should_save = True
            if now - started > max_hours * 3600 and s.global_step < total:
                state["timed_out"] = True
                control.should_save = control.should_training_stop = True
            return control

        def on_save(self, args, s, control, **kw):
            state["last_save"] = time.time()
            step, ckpt = s.global_step, out / f"checkpoint-{s.global_step}"
            if step in marks:
                nn = marks.index(step) + 1
                for f in ADAPTER_FILES:
                    storage.upload_file(ckpt / f, f"{prefix}/{tag}-ckpt-{nn:02d}/{f}")
                print(f"saved {tag}-ckpt-{nn:02d} (step {step})", flush=True)
            old = storage.list_keys(f"{prefix}/resume/")
            storage.upload_dir(ckpt, f"{prefix}/resume/checkpoint-{step}")
            for name in {k.split("/resume/")[1].split("/")[0] for k in old} - {f"checkpoint-{step}"}:
                storage.delete_prefix(f"{prefix}/resume/{name}")
            log = out / "log_history.json"
            log.write_text(json.dumps(s.log_history))
            storage.upload_file(log, f"{prefix}/log_history.json")

    return S3Checkpointing(), state


def finish(run: str, tag: str, out: Path, marks: list[int], meta: dict, trainer, state: dict) -> int:
    """Exit code for the run: 3 if it timed out (relaunch to resume), 1 if a milestone adapter is missing in S3,
    else 0 after writing meta.json and DONE and deleting the resume state."""
    prefix = f"runs/{run}"
    if state["timed_out"]:
        print("stopped at max_hours; relaunch the same command to resume", flush=True)
        return 3
    have = {k.split("/")[2] for k in storage.list_keys(f"{prefix}/{tag}-ckpt-")}
    want = {f"{tag}-ckpt-{i:02d}" for i in range(1, len(marks) + 1)}
    if have != want:
        print(f"missing checkpoints: {sorted(want - have)}", flush=True)
        return 1
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["final_loss"] = next((r["loss"] for r in reversed(trainer.state.log_history) if "loss" in r), None)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    storage.upload_file(out / "meta.json", f"{prefix}/meta.json")
    storage.upload_file(out / "meta.json", f"{prefix}/DONE")
    storage.delete_prefix(f"{prefix}/resume")
    print("DONE", json.dumps(meta), flush=True)
    return 0
