# SPDX-License-Identifier: Apache-2.0
"""Run with LEAPP_TEXT_NODE_STAGE pointing to the CMake install prefix."""

import json
import os
import shutil
from pathlib import Path

import leapp
from leapp.build_operators import _build_torch_tokenizer
from leapp.leapp_graph.custom_operator_registry import tokenizer_operator
from leapp.backends.native_package import save_package
import lrt
import numpy as np
import pytest
import tokenizers
import torch


def test_tokenizer_export_and_pinning(tmp_path, monkeypatch):
    stage = Path(os.environ["LEAPP_TEXT_NODE_STAGE"])
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    config = tmp_path / "capture"
    config.mkdir()
    tokenizer.save(str(config / "tokenizer.json"))
    (config / "special.txt").write_text("0\n")

    # Capture through LEAPP's existing Torch dispatcher over the same Rust engine.
    dispatch = tmp_path / "torch"
    dispatch.mkdir()
    shutil.copy2(stage / "lib/libleapp_text_runtime.so", dispatch)
    _build_torch_tokenizer(dispatch)
    monkeypatch.setenv("LEAPP_TEXT_PT2_RUNTIME_LIBRARY", str(dispatch / "libleapp_text_torch.so"))
    operation = tokenizer_operator.load_runtime()
    text = torch.zeros((1, 48), dtype=torch.uint8)
    text[0, :5] = torch.tensor(list(b"hello"))
    # The tokenizer consumes UTF-8 bytes and lengths. The result width depends on the text.
    leapp.start("bundle", save_path=str(tmp_path))
    try:
        data, lengths = leapp.annotate.input_tensors(
            "tokenizer",
            {
                "data": text,
                "lengths": torch.tensor([5], dtype=torch.int64),
            },
        )
        tokens = operation(data, lengths, tokenizer.to_str(), False)
        outputs = [
            leapp.TensorSemantics(name, value, axes=[None, leapp.Axis(size=(1, 16))])
            for name, value in zip(("ids", "mask", "types"), tokens, strict=True)
        ]
        leapp.annotate.output_tensors(
            "tokenizer",
            outputs,
            export_with=None,
            backend_params={
                "native_plugin": str(stage / "lib/libtext_node.so"),
                "config_dir": str(config),
                "pin_config": True,
            },
        )
    finally:
        leapp.stop()
    leapp.compile_graph(visualize=False, validate=False)

    directory = tmp_path / "bundle"
    monkeypatch.setenv("LEAPP_TRUSTED_PLUGIN_ROOT", str(directory))
    bundle = lrt.Bundle.open(str(directory / "bundle.yaml"))
    with lrt.Session.open(bundle, lrt.SessionOptions()) as session:
        for text in ("hello", "world hello", "unknown world hello"):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            data = np.zeros((1, 48), dtype=np.uint8)
            data[0, : len(text)] = np.frombuffer(text.encode(), dtype=np.uint8)
            result = session.run(
                {
                    "tokenizer/data": data,
                    "tokenizer/lengths": np.array([len(text)], dtype=np.int64),
                }
            )
            for name, expected in (
                ("ids", encoded.ids),
                ("mask", encoded.attention_mask),
                ("types", encoded.type_ids),
            ):
                np.testing.assert_array_equal(
                    np.from_dlpack(result[f"tokenizer/{name}"]), [expected]
                )
    (directory / "tokenizer/config/special.txt").write_text("1\n")
    with pytest.raises(Exception, match="checksum mismatch"):
        lrt.Session.open(bundle, lrt.SessionOptions())


def test_instances_share_binaries_and_keep_their_own_config(tmp_path):
    stage = Path(os.environ["LEAPP_TEXT_NODE_STAGE"])
    plugin = stage / "lib/libtext_node.so"
    config = tmp_path / "settings"
    config.mkdir()
    (config / "special.txt").write_text("0")
    first = save_package(plugin, tmp_path / "bundle", "first", config_dir=config)
    (config / "special.txt").write_text("1")
    second = save_package(
        plugin, tmp_path / "bundle", "second", config_dir=config, pin_config=True
    )
    a, b = (json.loads(p.read_text()) for p in (first, second))
    assert (first.parent / a["library"]).samefile(second.parent / b["library"])
    assert a["hashes"] == b["hashes"]
    assert "configuration" not in a and "special.txt" in b["configuration"]
    assert (first.parent / "config/special.txt").read_text() == "0"
