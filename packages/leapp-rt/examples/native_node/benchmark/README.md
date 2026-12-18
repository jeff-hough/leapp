# Tokenizer latency

One CPU core, batch size one, alternating “hello” and “world” in a small WordLevel vocabulary. All three paths received the same UTF-8 bytes, lengths and JSON. IDs, masks and type IDs were checked against expected values. The C++ host reused caller-owned output buffers. Timings exclude model loading, export, UTF-8 packing, warmup and result checking.

| Output tokens | Direct ONNX Runtime | LEAPP → ONNX Runtime | LEAPP → native plugin |
|---:|---:|---:|---:|
| 2 | 3.38 µs | 8.68 µs | 3.30 µs |
| 32 | 11.53 µs | 17.68 µs | 11.51 µs |
| 256 | 68.54 µs | 75.50 µs | 69.61 µs |

Each entry is the median of 54 block means across three fresh processes on an Intel Core Ultra 9 285K. Each process warmed each path for 200 calls, then rotated measurement order over 18 rounds. A block comprised 1,000 calls for 2 and 32 tokens and 150 calls for 256 tokens.

Direct ONNX Runtime and the native plugin used the same Cargo release shared object (SHA-256 0391ed2a42d08bedc024b1ef7582497924a0cb8d8a2dd6996ba5b16c168799fa). The LEAPP-hosted ONNX path uses the tokenizer compiled into the release LEAPP runtime from the same Rust source. The C++ plugin and benchmark used GCC 13.3 with -O3 -DNDEBUG. ONNX Runtime was 1.29.0. These are whole-call measurements. The stock ONNX kernel retains its tokenizer handle and fills its outputs; the plugin uses the existing config-based FFI and copies the token batch to the supplied buffers.

## Reproduce

From the LEAPP worktree, use the exporter Python environment with tokenizers and ONNX installed. Build the Release LEAPP SDK as described in the parent README. Set ORT_DYLIB_PATH to the ONNX Runtime shared library and ORT_INCLUDE_DIR to the directory containing onnxruntime_c_api.h.

```bash
d=packages/leapp-rt/examples/native_node
sdk=/tmp/leapp-poc-sdk
cmake -S "$d" -B /tmp/leapp-poc-text -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/tmp/leapp-text-stage -DLEAPP_NATIVE_BACKEND_TESTS=OFF
cmake --build /tmp/leapp-poc-text
cmake --install /tmp/leapp-poc-text
export LEAPP_TRUSTED_PLUGIN_ROOT=/tmp/leapp-token-bench
kernel=$(PYTHONPATH=. python "$d/benchmark/models.py" /tmp/leapp-text-stage "$LEAPP_TRUSTED_PLUGIN_ROOT")
g++ -std=c++20 -O3 -DNDEBUG -I"$sdk/include" -I"$ORT_INCLUDE_DIR" "$d/benchmark/latency.cpp" \
    -L"$sdk/lib" -lleapp_rt -ldl -Wl,-rpath,"$sdk/lib" -o /tmp/leapp-token-latency
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
for pass in 1 2 3; do
    taskset -c 16 /tmp/leapp-token-latency "$LEAPP_TRUSTED_PLUGIN_ROOT" "$kernel" > "/tmp/leapp-token-timing-$pass.csv"
done
```

Choose an available CPU in place of 16 on another machine. CSV columns are token count, round, path (0 direct ONNX, 1 LEAPP ONNX, 2 LEAPP native), and microseconds per call.
