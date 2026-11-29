"""Read published NAV2 manifests and archive members on demand."""

import bisect
import json
import os
from pathlib import Path

import numpy as np

from dataset_bounded import Nav2Dataset


def release_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Expected a repository-relative path: {name}")
    return str(Path(root) / relative)


class OffsetItems:
    def __init__(self, sources):
        self.sources = sources
        self.ends = np.cumsum([source["count"] for source in sources]).tolist()
        self.offsets = [np.load(source["offsets"], mmap_mode="r") for source in sources]
        self.handles = {}
        self.pid = None

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect.bisect_right(self.ends, index)
        local = index - (self.ends[part - 1] if part else 0)
        if self.pid != os.getpid():
            for handle in self.handles.values():
                handle.close()
            self.handles = {}
            self.pid = os.getpid()
        if part not in self.handles:
            self.handles[part] = open(self.sources[part]["manifest"], "rb")
        handle = self.handles[part]
        handle.seek(int(self.offsets[part][local]))
        return json.loads(handle.readline())


class Dataset(Nav2Dataset):
    def __init__(self, protocol, processor):
        self.root = protocol["data_root"]
        self.items = OffsetItems(protocol["train_sources"])
        self.processor = processor
        self.max_history = 16
        self._handles = {}

    def _read(self, item, key):
        portable = dict(item, archive=release_path(self.root, item["archive"]))
        if item.get("labels_archive"):
            portable["labels_archive"] = release_path(self.root, item["labels_archive"])
        else:
            portable.pop("labels_archive", None)
        return super()._read(portable, key)
