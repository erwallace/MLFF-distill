"""
Vendored LmdbDataset from fairchem v1.x (commit 977a803).
This was removed in fairchem v2.x but is needed to read existing LMDB datasets
created with fairchem v1.x (pickled PyG Data objects).

Copyright (c) Meta, Inc. and its affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import bisect
import logging
import pickle
from pathlib import Path
from typing import TypeVar

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

T_co = TypeVar("T_co", covariant=True)


def _pyg2_data_transform(data):
    """Backward compat: convert old-format PyG data to current format."""
    if isinstance(data, Data):
        return data
    # If it's a dict-like, convert
    if hasattr(data, "to_dict"):
        return Data(**data.to_dict())
    return data


def _rename_data_object_keys(data_object, key_mapping):
    """Rename keys in a PyG Data object according to a mapping."""
    for old_key, new_key in key_mapping.items():
        if hasattr(data_object, old_key):
            setattr(data_object, new_key, getattr(data_object, old_key))
            if old_key != new_key:
                delattr(data_object, old_key)
    return data_object


class LmdbDataset(Dataset):
    """Dataset class to load from LMDB files containing pickled PyG Data objects.

    Compatible with fairchem v1.x LMDB format.

    Args:
        config (dict): Must contain 'src' key pointing to LMDB file or directory.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config

        src = config["src"]
        self.path = Path(src)

        self.key_mapping = config.get("key_mapping", None)

        if not self.path.is_file():
            db_paths = sorted(self.path.glob("*.lmdb"))
            assert len(db_paths) > 0, f"No LMDBs found in '{self.path}'"

            self._keys = []
            self.envs = []
            for db_path in db_paths:
                cur_env = self._connect_db(db_path)
                self.envs.append(cur_env)

                length_entry = cur_env.begin().get("length".encode("ascii"))
                if length_entry is not None:
                    num_entries = pickle.loads(length_entry)
                else:
                    num_entries = cur_env.stat()["entries"]

                self._keys.append(list(range(num_entries)))

            keylens = [len(k) for k in self._keys]
            self._keylen_cumulative = np.cumsum(keylens).tolist()
            self.num_samples = sum(keylens)
        else:
            self.env = self._connect_db(self.path)

            length_entry = self.env.begin().get("length".encode("ascii"))
            if length_entry is not None:
                num_entries = pickle.loads(length_entry)
            else:
                num_entries = self.env.stat()["entries"]

            self._keys = list(range(num_entries))
            self.num_samples = num_entries

        # Metadata stubs for compatibility with CombinedDataset
        self._metadata = {}
        metadata_path = config.get("metadata_path")
        if metadata_path is not None:
            try:
                self._metadata = dict(np.load(metadata_path, allow_pickle=True))
            except Exception:
                pass

    def __len__(self) -> int:
        return self.num_samples

    def metadata_hasattr(self, attr) -> bool:
        return attr in self._metadata

    def get_metadata(self, attr, idx):
        if attr in self._metadata:
            return self._metadata[attr][idx]
        return None

    def __getitem__(self, idx: int) -> T_co:
        if not self.path.is_file():
            db_idx = bisect.bisect(self._keylen_cumulative, idx)
            el_idx = idx
            if db_idx != 0:
                el_idx = idx - self._keylen_cumulative[db_idx - 1]
            assert el_idx >= 0

            datapoint_pickled = (
                self.envs[db_idx]
                .begin()
                .get(f"{self._keys[db_idx][el_idx]}".encode("ascii"))
            )
            data_object = _pyg2_data_transform(pickle.loads(datapoint_pickled))
            data_object.id = f"{db_idx}_{el_idx}"
        else:
            datapoint_pickled = self.env.begin().get(
                f"{self._keys[idx]}".encode("ascii")
            )
            data_object = _pyg2_data_transform(pickle.loads(datapoint_pickled))

        if self.key_mapping is not None:
            data_object = _rename_data_object_keys(data_object, self.key_mapping)

        return data_object

    def _connect_db(self, lmdb_path: Path) -> lmdb.Environment:
        return lmdb.open(
            str(lmdb_path),
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,
            meminit=False,
            max_readers=1,
        )

    def close_db(self):
        if not self.path.is_file():
            for env in self.envs:
                env.close()
        else:
            self.env.close()

    def __del__(self):
        try:
            self.close_db()
        except Exception:
            pass
