"""Validate the aligned release and freeze its NAV2 training sequence."""

import argparse
from array import array
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path

import numpy as np

from dataset_streaming import release_path
from nav2_first_action_sampler_20261030 import group, is_single_fff
from nav2_sampler_stop10_20261031 import BalancedSampler

REPO = "WaltzZ105/nav2-r2r-rxr-aligned-20261128"
REVISION = "b4272d6b3bf188533d452aa044747376ee8dc425"
RELEASE = "route_semantic_fix_29_06db8fde42"
TRAIN_SAMPLES = 9_076_146
TRAIN_EPISODES = 30_752
BATCH = 32
SEED = 20261027
QUOTAS = {"F_single_FFF": 3, "F_other": 9, "L": 12, "R": 12, "S": 4}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot(root, verify_all=False):
    receipt = json.loads((root / "UPLOAD_COMPLETE.json").read_text())
    if (receipt["release"], receipt["samples"], receipt["episodes"]) != (
        RELEASE, TRAIN_SAMPLES, TRAIN_EPISODES
    ):
        raise ValueError("The Hugging Face snapshot has an unexpected completion receipt")
    ledger = root / "CHECKSUMS.jsonl.gz"
    with gzip.open(ledger, "rt", encoding="utf-8") as stream:
        entries = {row["path"]: row for row in map(json.loads, stream)}
    if len(entries) + 1 != receipt["files"]:
        raise ValueError("The snapshot inventory has an unexpected file count")
    if sum(name.startswith("shards/") and name.endswith(".tar") for name in entries) != 20_840:
        raise ValueError("The snapshot inventory has an unexpected shard count")
    for name, entry in entries.items():
        # Gate-related card edits are separate from the immutable training payload.
        if not (verify_all or name == "dataset_release.json" or name.startswith(("shards/", "indexes/"))):
            continue
        path = Path(release_path(root, name))
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise ValueError(f"Missing or incomplete released file: {name}")
        if (verify_all or name == "dataset_release.json" or name.endswith(".npy")) and sha256(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    release = json.loads((root / "dataset_release.json").read_text())
    if (release["version"], release["train_samples"], release["train_episodes"]) != (
        RELEASE, TRAIN_SAMPLES, TRAIN_EPISODES
    ) or not release["complete"]:
        raise ValueError("Unexpected dataset release")
    sources = release["train_sources"]
    if len(sources) != 12 or sum(source["count"] for source in sources) != TRAIN_SAMPLES:
        raise ValueError("Unexpected manifest coverage")
    for source in sources:
        if source["sha256"] != entries[source["manifest"]]["sha256"]:
            raise ValueError(f"Manifest checksum is inconsistent: {source['manifest']}")
        if source["offsets"] not in entries:
            raise ValueError(f"Manifest byte offsets are missing: {source['offsets']}")
    return release


def prepare(data_root, model_path, work_dir, lr, smoke_manifest=None):
    root = Path(data_root).resolve(strict=True)
    model = Path(model_path).resolve(strict=True)
    if not (model / "config.json").is_file():
        raise ValueError("Download Qwen/Qwen3.5-4B and pass its local model directory")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=False)
    groups = {key: [] for key in QUOTAS}
    longest = []
    sources = []
    episodes = set()
    index = 0

    if smoke_manifest is None:
        release = verify_snapshot(root)
        raw_sources = release["train_sources"]
    else:
        raw_sources = [{"manifest": smoke_manifest, "dataset": None}]

    for source in raw_sources:
        manifest = release_path(root, source["manifest"])
        if smoke_manifest is None:
            offsets_path = release_path(root, source["offsets"])
            offsets = np.load(offsets_path, mmap_mode="r")
            if offsets.shape != (source["count"],) or offsets.dtype != np.dtype("<u8"):
                raise ValueError(f"Invalid byte-offset table: {offsets_path}")
        else:
            offsets_path = str(work / "smoke-offsets.npy")
            offsets = array("Q")
        digest = hashlib.sha256()
        position = 0
        count = 0
        with open(manifest, "rb", buffering=8 * 1024**2) as stream:
            for line in stream:
                if smoke_manifest is None:
                    if count >= len(offsets) or int(offsets[count]) != position:
                        raise ValueError(f"Invalid byte offset at {manifest}:{count + 1}")
                else:
                    offsets.append(position)
                digest.update(line)
                position += len(line)
                row = json.loads(line)
                task = f"{source['dataset']}/train/{int(row['episode'])}" if source.get("dataset") else row["alignment_task"]
                episodes.add(task)
                bucket = group(row)
                if bucket == "F":
                    bucket = "F_single_FFF" if is_single_fff(row) else "F_other"
                groups[bucket].append(index)
                entry = (len(row["instruction"]) + 10 * len(row.get("history_action_ids", [])), index)
                if len(longest) < BATCH:
                    heapq.heappush(longest, entry)
                elif entry > longest[0]:
                    heapq.heapreplace(longest, entry)
                count += 1
                index += 1
        content_sha = digest.hexdigest()
        if smoke_manifest is None:
            if count != source["count"] or content_sha != source["sha256"]:
                raise ValueError(f"Bad manifest count or checksum: {manifest}")
        else:
            np.save(offsets_path, np.asarray(offsets, dtype="<u8"))
        sources.append(dict(manifest=manifest, offsets=offsets_path, count=count, sha256=content_sha))
        print(f"INDEXED {source['manifest']} {count:,} rows", flush=True)

    if smoke_manifest is None and (index, len(episodes)) != (TRAIN_SAMPLES, TRAIN_EPISODES):
        raise ValueError("The union of train indexes does not match the release")
    if index < 4 * BATCH or any(not rows for rows in groups.values()):
        raise ValueError("Need at least 128 samples and nonempty NAV2 action groups")

    # The same seeded draw procedure and per-40 quotas as the original NAV2 run.
    sampler = object.__new__(BalancedSampler)
    sampler.seed = SEED
    sampler.num_samples = index
    sampler.subgroups = groups
    sampler.quotas = QUOTAS
    sequence = np.asarray(sampler._make(), dtype=np.int64)
    sequence_path = work / "sequence.npy"
    np.save(sequence_path, sequence)
    draws = np.bincount(sequence, minlength=index)
    coverage = {}
    for key, rows in groups.items():
        exposure = draws[np.asarray(rows, dtype=np.int64)]
        coverage[key] = dict(samples=len(rows), draws=int(exposure.sum()), unique_exposed=int(np.count_nonzero(exposure)))

    protocol = dict(
        profile="smoke" if smoke_manifest else "full", release=RELEASE, data_revision=REVISION,
        data_root=str(root), model_path=str(model), processor=str(model), train_sources=sources,
        train_samples=index, train_episodes=len(episodes), sample_exposures=index,
        sequence=str(sequence_path), sequence_sha256=sha256(sequence_path),
        sampler_first4000_sha256=hashlib.sha256(json.dumps(sequence[:4000].tolist()).encode()).hexdigest(),
        train_sha256=hashlib.sha256(json.dumps([source["sha256"] for source in sources]).encode()).hexdigest(),
        global_batch=BATCH, updates=math.ceil(index / BATCH), lr=lr, warmup_samples=960, seed=SEED,
        training_codec="Published JPEG, read directly from tar", gradient_checkpointing=True,
        sampler_quotas=QUOTAS, sampling_report=coverage, longest_indices=[i for _, i in sorted(longest, reverse=True)],
        sample_budget_note="One dataset-sized balanced draw budget, with repeats and partial unique-state coverage",
    )
    protocol_path = work / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"PREPARED {index:,} draws, {protocol['updates']:,} updates; {protocol_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--work-dir")
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--verify-only", action="store_true", help="Hash all files in the pinned HF snapshot")
    parser.add_argument("--smoke-manifest", help="Repository-relative manifest of a local real-data short test")
    args = parser.parse_args()
    if args.verify_only:
        verify_snapshot(args.data_root.resolve(strict=True), verify_all=True)
        print("SNAPSHOT_SHA256_VERIFIED")
        return
    if not args.model_path or not args.work_dir:
        parser.error("--model-path and --work-dir are required for preparation")
    prepare(args.data_root, args.model_path, args.work_dir, args.lr, args.smoke_manifest)


if __name__ == "__main__":
    main()
