# SPDX-License-Identifier: Apache-2.0
"""Stage a CMake-installed native node beside its LEAPP model description."""

import hashlib
import json
from pathlib import Path
import shutil


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(directory):
    entries = sorted(directory.iterdir()) if directory.exists() else []
    if any(not entry.is_file() for entry in entries):
        raise ValueError(f"Expected a flat directory of files: {directory}")
    return entries


def save_package(plugin, bundle, node, *, config_dir=None, pin_config=False):
    """Share binaries across nodes; keep optional configuration pins node-local."""
    plugin = Path(plugin)
    if (
        not plugin.is_file()
        or Path(node).name != node
        or node in ("", ".", "..", "artifacts")
    ):
        raise ValueError(f"Invalid native plugin or node name: {plugin}, {node}")
    libraries = files(plugin.parent)
    digests = {path.name: file_hash(path) for path in libraries}
    implementation = hashlib.sha256(
        json.dumps(digests, sort_keys=True).encode()
    ).hexdigest()
    directory = Path(bundle) / "artifacts" / implementation
    directory.mkdir(parents=True, exist_ok=True)
    for path in libraries:
        target = directory / path.name
        if not target.exists() or file_hash(target) != digests[path.name]:
            shutil.copyfile(path, target)

    node_dir = Path(bundle) / node
    config = node_dir / "config"
    config.mkdir(parents=True, exist_ok=True)
    hashes = {
        f"../artifacts/{implementation}/{name}": digest
        for name, digest in digests.items()
    }
    settings = files(
        Path(config_dir) if config_dir else plugin.parent.parent / "config"
    )
    if {p.name for p in files(config)} - {p.name for p in settings}:
        raise ValueError(
            f"Stale configuration in {config}; export to a fresh directory"
        )
    for path in settings:
        shutil.copyfile(path, config / path.name)
    manifest = {
        "library": f"../artifacts/{implementation}/{plugin.name}",
        "hashes": hashes,
    }
    if pin_config:
        manifest["configuration"] = {path.name: file_hash(path) for path in settings}

    model = node_dir / "model.native.json"
    model.write_text(json.dumps(manifest, indent=2) + "\n")
    return model
