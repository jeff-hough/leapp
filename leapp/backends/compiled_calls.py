# SPDX-License-Identifier: Apache-2.0
"""Expand registered tensor calls inside an FX region into preinstalled compiled nodes."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import operator

import shutil
import json
import tempfile

import yaml

import torch
from torch import fx

from leapp.backends.export_backend import NoneExportBackend
from leapp.leapp_graph.traced_node import TracedTensorNode

_resolvers = ContextVar("compiled_call_resolvers", default={})


@dataclass
class CompiledCall:
    """Description of one call and its named tensor ports. Configuration writing belongs to its author."""

    instance: object
    inputs: list
    outputs: list
    input_samples: list
    write_model: object
    external_inputs: dict
    semantics: dict
    evaluate: object = None


@contextmanager
def compiled_calls(operator, resolve):
    """Register a resolver for an operator for the lifetime of one export."""
    token = _resolvers.set({**_resolvers.get(), operator: resolve})
    try:
        yield
    finally:
        _resolvers.reset(token)


def configured_model(descriptor, configuration):
    """Return a writer for an existing model descriptor and construction files."""
    descriptor, configuration = Path(descriptor), Path(configuration)

    def write(directory):
        directory.mkdir(parents=True, exist_ok=True)
        model = directory / "model.json"
        shutil.copyfile(descriptor, model)
        shutil.copytree(configuration, directory / "config", dirs_exist_ok=True)
        return model

    return write


class CompiledBackend(NoneExportBackend):
    def __init__(self, node, write_model):
        super().__init__(node, {})
        self.write_model = write_model

    def compile(self, m):
        pass  # The target supplies the compiled implementation.

    def save(self, save_path):
        path = self.write_model(Path(save_path) / self.node_context.name)
        md5, sha = self._verify_model_location_and_get_hash(str(path))

        def replay(*inputs):
            import lrt

            node = self.node_context

            def ports(direction):
                return [p.dict(semantics=node.get_port_semantics(direction, p)) for p in getattr(node, direction)]

            model = dict(
                inputs=ports("inputs"),
                outputs=ports("outputs"),
                parameters=dict(model_path=path.name, backend="compiled", sha256sum=sha),
            )
            io = {direction: {node.name: [p["name"] for p in model[direction]]} for direction in ("inputs", "outputs")}
            description = {
                "models": {node.name: model},
                "pipeline": dict(**io, data_flow={}, feedback_flow={}),
                "system information": {"leapp config version": "1.5"},
            }
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".yaml") as temp:
                yaml.safe_dump(json.loads(json.dumps(description)), temp)
                temp.flush()
                options = lrt.SessionOptions(device=str(inputs[0].device))
                with lrt.Session.open(lrt.Bundle.open(temp.name), options) as session:
                    result = session.run(
                        {
                            f"{node.name}/{port.name_str}": value.contiguous()
                            for port, value in zip(node.inputs, inputs, strict=True)
                        }
                    )
                    return tuple(torch.from_dlpack(result[f"{node.name}/{p.name_str}"]).clone() for p in node.outputs)

        self.compiled_model = replay
        return str(path), md5, sha

    def get_backend_model_type(self):
        return "compiled"


def expand_compiled_calls(nodes):
    resolvers = _resolvers.get()
    if not resolvers:
        return
    instances = set()
    ordered = []
    redirects = {}
    used_names = set(nodes)
    for parent in sorted(nodes.values(), key=lambda n: n.node_index):
        m = getattr(parent, "m", None)
        calls = {}
        if isinstance(m, fx.GraphModule):
            for n in m.graph.nodes:
                resolver = resolvers.get(str(n.target).removesuffix(".default"))
                if n.op == "call_function" and resolver:
                    call = resolver(n)
                    if call.instance is not None:
                        identity = (resolver, call.instance)
                        if identity in instances:
                            raise ValueError("Two recorded calls share a stateful compiled instance")
                        instances.add(identity)
                    calls[n] = call
        if not calls:
            ordered.append(parent)
            continue
        if parent.state_feedback_pairs():
            raise ValueError("Compiled calls in a region with declared state feedback are unsupported")
        parts, exit_node = _split(parent, calls, used_names)
        ordered.extend(parts)
        redirects[parent] = exit_node

    if redirects:
        nodes.clear()
        for i, node in enumerate(ordered):
            node._node_index = i
            nodes[node.name] = node
            for port in node.inputs:
                if port.source_node in redirects:
                    port.source_node = redirects[port.source_node]


def _split(parent, calls, used_names):
    parts = []
    values = {}
    sources = {}
    inputs = [n for n in parent.m.graph.nodes if n.op == "placeholder"]
    exit_args = next(n.args[0] for n in parent.m.graph.nodes if n.op == "output")
    results = list(exit_args) if isinstance(exit_args, (tuple, list)) else [exit_args]

    def part(label):
        name = parent.name if not parts else f"{parent.name}_{label}_{len(parts)}"
        if parts and name in used_names:
            raise ValueError(f"Compiled partition name collision: {name}")
        used_names.add(name)
        item = TracedTensorNode(name)
        item._model_captured = True
        parts.append(item)
        return item

    def connect(item, key, dep):
        (desc,) = item.add_input(key, key, values[dep])
        desc.source_node, desc.port = sources[dep]

    def publish(item, key, dep):
        item.add_output(key, key, values[dep])
        sources[dep] = item, key

    def torch_part(item, graph, outputs):
        graph.output(outputs[0] if len(outputs) == 1 else tuple(outputs))
        item.graph = graph
        item.m = fx.GraphModule(parent.m, graph)
        item.setup_backend(parent.backend, parent.export_backend.backend_params)

    entry = part("input")
    entry.inputs = parent.inputs
    entry.input_formats = parent.input_formats
    entry._semantics["inputs"] = parent._semantics["inputs"]
    g = fx.Graph()
    aliases = []
    for i, (n, desc) in enumerate(zip(inputs, parent.inputs, strict=True)):
        values[n] = desc.value
        aliases.append(g.call_method("clone", (g.placeholder(n.name),)))
        publish(entry, f"value_{i}", n)
    torch_part(entry, g, aliases)

    # Captured values are authoritative at native boundaries. Warp's FX runner
    # can provide shape-only tensors until its backend artifact is compiled.
    observed = {
        dep: value
        for call in calls.values()
        if call.evaluate is None
        for (_, dep), value in zip(call.inputs, call.input_samples, strict=True)
    }
    observed.update(zip(results, (d.value for d in parent.outputs), strict=True))

    pending = []

    def flush():
        if not pending:
            return
        item = part("tensor")
        ops = set(pending)
        deps = list(dict.fromkeys(d for n in pending for d in n.all_input_nodes if d not in ops and d.op != "get_attr"))
        exports = [n for n in pending if any(u not in ops for u in n.users)]
        graph = fx.Graph()
        refs = {}
        for i, d in enumerate(deps):
            key = f"x{i}"
            connect(item, key, d)
            refs[d] = graph.placeholder(key)

        def ref(d):
            if d not in refs and d.op == "get_attr":
                refs[d] = graph.get_attr(d.target)
            return refs[d]

        for n in pending:
            refs[n] = graph.node_copy(n, ref)
        torch_part(item, graph, [refs[n] for n in exports])
        result = item.m(*(values[d] for d in deps))
        for i, (n, v) in enumerate(zip(exports, (result,) if len(exports) == 1 else result, strict=True)):
            values[n] = observed.get(n, v)
            publish(item, f"y{i}", n)
        pending.clear()

    selected = set()
    for n in parent.m.graph.nodes:
        if n in selected:
            continue
        if n in calls:
            flush()
            call = calls[n]
            item = part("compiled")
            item.internal_outputs = True
            for key, dep in call.inputs:
                connect(item, key, dep)
                if key in call.semantics:
                    item._semantics["inputs"][key] = call.semantics[key]
            for key, sample in call.external_inputs.items():
                item.add_input(key, key, sample)
            outputs = call.outputs
            if call.evaluate is not None:
                samples = call.evaluate([values[dep] for _, dep in call.inputs])
                outputs = [(port, v) for (port, _), v in zip(outputs, samples, strict=True)]
            for key, value in outputs:
                item.add_output(key, key, value, semantics=call.semantics.get(key))
            for pick in n.users:
                if pick.target != operator.getitem or not isinstance(pick.args[1], int):
                    raise ValueError("A compiled call's results must be selected by tensor index")
                key, value = outputs[pick.args[1]]
                values[pick] = value
                sources[pick] = item, key
                selected.add(pick)
            item.export_backend = CompiledBackend(item, call.write_model)
        elif n.op not in ("output", "placeholder", "get_attr"):
            pending.append(n)
    flush()
    sink = part("result")
    graph = fx.Graph()
    refs = []
    for i, dep in enumerate(results):
        if dep.op == "get_attr":
            refs.append(graph.get_attr(dep.target))
            continue
        key = f"x{i}"
        connect(sink, key, dep)
        refs.append(graph.call_method("clone", (graph.placeholder(key),)))
    sink.outputs = [copy(d) for d in parent.outputs]
    for d in sink.outputs:
        d.source_node = sink
    sink.output_formats = parent.output_formats
    sink._semantics["outputs"] = parent._semantics["outputs"]
    torch_part(sink, graph, refs)
    return parts, sink
