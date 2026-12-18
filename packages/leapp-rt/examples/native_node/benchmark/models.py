# SPDX-License-Identifier: Apache-2.0
"""Build equivalent one-node bundles, including a stand-alone ONNX graph."""
import argparse
import json
from pathlib import Path

import onnx
from onnx import helper as h, TensorProto as T
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers

from leapp.backends.native_package import save_package

p = argparse.ArgumentParser()
p.add_argument("stage", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
root = args.output.resolve()
config = root / "config"
config.mkdir(parents=True, exist_ok=True)
tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.save(str(config / "tokenizer.json"))
(config / "special.txt").write_text("0")
entry = save_package(args.stage / "lib/libtext_node.so", root, "text", config_dir=config)
inputs = [("data", T.UINT8, [1, "capacity"]), ("lengths", T.INT64, [1])]
outputs = [(name, T.INT64, [1, "tokens"]) for name in ("ids", "mask", "types")]
node = h.make_node("HfTokenizerUtf8", ["data", "lengths"], [o[0] for o in outputs],
                   domain="com.leapp.text", tokenizer_json=(config / "tokenizer.json").read_text(),
                   add_special_tokens=0)
graph = h.make_graph([node], "tokenizer", [h.make_tensor_value_info(*i) for i in inputs],
                     [h.make_tensor_value_info(*o) for o in outputs])
onnx.save(h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 18),
          h.make_opsetid("com.leapp.text", 1)]), root / "text.onnx")

def ports(items):
    return [dict(name=name, type="tensor", dtype=T.DataType.Name(dtype).lower(),
                 shape=[d if isinstance(d, int) else -1 for d in shape], **({"axes":[{}, {"size":[1, 2048]}]} if len(shape)==2 else {}))
            for name, dtype, shape in items]

for backend, path in [("native_plugin", entry.relative_to(root)), ("onnx", "text.onnx")]:
    model = dict(inputs=ports(inputs), outputs=ports(outputs),
                 parameters=dict(backend=backend, model_path=str(path)))
    pipeline = dict(inputs={"text": [i[0] for i in inputs]}, outputs={"text": [o[0] for o in outputs]},
                    data_flow={}, feedback_flow={})
    (root / f"{backend}.yaml").write_text(yaml.safe_dump({"models":{"text":model}, "pipeline":pipeline, "system information":{"leapp config version":"1.5"}}))
manifest = json.loads(entry.read_text())
print((entry.parent / manifest["library"]).resolve().parent / "libleapp_text_runtime.so")
