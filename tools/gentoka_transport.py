"""Read campaign artifacts through SSH aliases configured by the operator."""
import json
import os
import re
import subprocess
from pathlib import PurePosixPath


def remote_any(source, start=0, timeout=160):
    nodes = json.loads(os.environ["TEEM_BACKUP_NODES"])
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("TEEM_BACKUP_NODES must map SSH aliases to remote campaign directories")
    entries = list(nodes.items())
    for alias, root in entries:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", alias) or not PurePosixPath(root).is_absolute():
            raise ValueError("Expected a valid SSH alias and an absolute remote directory")
    errors = []
    for offset in range(len(entries)):
        alias, root = entries[(start + offset) % len(entries)]
        try:
            result = subprocess.run(
                ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                 "-o", "ConnectTimeout=12", alias, "python3 -B -"],
                input=source(root).encode(), capture_output=True, timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{alias}: {exc}")
            continue
        if result.returncode == 0:
            return result.stdout
        errors.append(f"{alias}: {result.stderr.decode(errors='replace')[-250:]}")
    raise RuntimeError(" | ".join(errors))
