import json
import os
import sys
import tempfile
from unittest.mock import MagicMock

import pytest

# Ensure cerebras.pytorch stub is available when running standalone
if "cerebras.pytorch" not in sys.modules:
    sys.modules["cerebras.pytorch"] = MagicMock()

from cerebras.modelzoo.tools.checkpoint_converters.streaming_checkpoints import (
    StreamingShardedHFReader,
)


def test_streaming_sharded_hf_reader_traversal_rejection():
    with tempfile.TemporaryDirectory() as tmpdir:
        index_file = os.path.join(tmpdir, "model.safetensors.index.json")
        index_data = {
            "metadata": {"total_size": 100},
            "weight_map": {
                "layer1.weight": "../../escaped.safetensors",
            },
        }
        with open(index_file, "w") as f:
            json.dump(index_data, f)

        with pytest.raises(ValueError, match="weight_map entry escapes checkpoint directory"):
            StreamingShardedHFReader(index_file)


def test_streaming_sharded_hf_reader_absolute_path_rejection():
    with tempfile.TemporaryDirectory() as tmpdir:
        index_file = os.path.join(tmpdir, "model.safetensors.index.json")
        abs_path = os.path.abspath(os.path.join(tmpdir, "other", "shard.safetensors"))
        index_data = {
            "metadata": {"total_size": 100},
            "weight_map": {
                "layer1.weight": abs_path,
            },
        }
        with open(index_file, "w") as f:
            json.dump(index_data, f)

        with pytest.raises(ValueError, match="weight_map entry must be a relative path"):
            StreamingShardedHFReader(index_file)


def test_streaming_sharded_hf_reader_valid_shard_within_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        index_file = os.path.join(tmpdir, "model.safetensors.index.json")
        shard_name = "model-00001-of-00001.safetensors"
        index_data = {
            "metadata": {"total_size": 100},
            "weight_map": {
                "layer1.weight": shard_name,
            },
        }
        with open(index_file, "w") as f:
            json.dump(index_data, f)

        # File does not exist yet -> FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Detected missing checkpoint shard"):
            StreamingShardedHFReader(index_file)

        # File exists -> instantiation succeeds
        shard_path = os.path.join(tmpdir, shard_name)
        with open(shard_path, "wb") as f:
            f.write(b"")

        reader = StreamingShardedHFReader(index_file)
        assert len(reader) == 1
        assert "layer1.weight" in list(reader)
