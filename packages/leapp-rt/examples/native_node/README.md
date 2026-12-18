# Bundled native node POC

The exporter stages an installed plugin target, hashes its linked libraries, and writes a node descriptor. Nodes with the same binaries share an artifact directory. Each node has its own configuration. Pass `backend_params={"native_plugin": str(plugin), "pin_config": True}` when declaring the node output with `export_with=None`. Omit `pin_config` for editable settings. `config_dir` selects an alternate directory, including settings captured from a live tokenizer. Use `leapp.compile_graph(visualize=False, validate=False)`, then validate the exported graph with `lrt.Session`.

The runtime recognizes one backend name, `native_plugin`. It verifies the files, opens the library, and calls the existing upstream C++ backend SDK through its `leapp_native_node_v1` entry point. Set `LEAPP_TRUSTED_PLUGIN_ROOT` to the bundle directory before opening a session. A checksum checks file consistency; selecting a trusted bundle is the host's responsibility.

## Tokenizer

From the LEAPP checkout, with CMake 3.25+, Cargo/Rust 1.88+ and the Python exporter environment:

```bash
cmake -S packages/leapp-rt/examples/native_node -B /tmp/leapp-poc-text \
    -DCMAKE_INSTALL_PREFIX=/tmp/leapp-text-stage -DLEAPP_NATIVE_BACKEND_TESTS=OFF
cmake --build /tmp/leapp-poc-text
cmake --install /tmp/leapp-poc-text
python -m pip install tokenizers ./packages/leapp-rt/bindings/python
LEAPP_TEXT_NODE_STAGE=/tmp/leapp-text-stage python -m pytest -q \
    packages/leapp-rt/examples/native_node/test_tokenizer.py
```

CMake runs Cargo to build the existing Rust tokenizer and links its FFI into the node adapter. The test serializes a Hugging Face tokenizer, exports the native node, compares IDs, masks and type IDs at three output widths, then edits the pinned configuration and checks load failure. It explicitly marks the node boundary; the stock ONNX tokenizer capture remains available.

## Control-loop lifecycle

Upstream v1 supports model loading, per-session instances and dynamic outputs. Its session reset resets feedback. For controllers, `ticked_node.h` maps a reserved input tensor to `reset(tick, inputs)` and `step(tick, inputs, outputs)`. A host supplies `leapp_tick` as three float64 values: timestamp, elapsed time, reset flag. Plugins without this port run normally. This POC keeps the upstream binary ABI intact. A first-class runtime lifecycle remains a design decision.

Build the C++ runtime for a host such as Isaac Deploy:

```bash
cmake -S packages/leapp-rt/bindings/cxx -B /tmp/leapp-poc-rt \
    -DCMAKE_BUILD_TYPE=Release -DLEAPP_BUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX=/tmp/leapp-poc-sdk
cmake --build /tmp/leapp-poc-rt
cmake --install /tmp/leapp-poc-rt
```

### Optional live interface (C++ POC)

A native node can additionally export `extern "C" void* leapp_native_query_interface_v1(void* instance, const char* id, size_t length) noexcept`. The length-delimited interface ID identifies the type and ABI agreed on by the host and plugin. Return a borrowed interface pointer for this instance or null for an unknown ID. The C++ backend SDK's instance is a `BackendPlugin*`.

The host calls `session.VisitInterface(node, id, callback)`. The runtime holds the session's execution locks during the callback and reports failure for an unknown node or interface. Use the pointer only inside the callback and avoid session re-entry. The world example uses this to apply scene changes between RMPflow ticks. The regular tensor execution ABI stays compatible with plugins that omit the symbol.
