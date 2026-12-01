"""在真实试点上逐点比较紧凑磁通解码和已发布的 1 kHz 值与掩码。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from a100_psi_codec import can_encode_psi, decode_psi, encode_psi_provenance
from a100_resampling import DT
from prepare_a100_data import _field_values, _hash_file, _shot_argument, read_shot, write_json


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(raw_root, pilot, shots):
    manifest_path = pilot / "manifest.json"
    ready = _json(pilot / "PILOT_READY.json")
    if _hash_file(manifest_path) != ready["manifest_sha256"]:
        raise ValueError("Pilot manifest checksum mismatch")
    manifest = _json(manifest_path)
    entries = {(record["device"], record["shot_id"]): record for record in manifest["shots"]
               if record["status"] == "converted"}
    results = []
    for device, shot_id in shots:
        record = entries[device, shot_id]
        directory = pilot / record["directory"]
        field, = (item for item in _json(directory / "shot.json")["fields"] if item["kind"] == "psi")
        source_time = np.load(directory / field["source_time_file"], allow_pickle=False)
        if not can_encode_psi(source_time):
            results.append({"device": device, "shot_id": shot_id, "encoding": "dense", "time_method": field["time_method"]})
            continue
        if field["time_method"] != "linear":
            raise ValueError(f"Unexpected method for linear codec {device}:{shot_id}")
        raw = read_shot(raw_root, device, shot_id)
        signal, = (item for item in raw.signals if item.path == field["path"] and item.kind == "psi")
        del raw
        np.testing.assert_array_equal(signal.time, source_time)
        grids = {device: {axis: np.asarray(values) for axis, values in manifest["devices"][device].items()}}
        native, _, unit, _ = _field_values(signal, device, grids)
        if unit != field["unit"]:
            raise ValueError(f"PSI unit mismatch on {device}:{shot_id}")
        ticks = (record["first_tick"] + np.arange(record["rows"])) * DT
        plan = encode_psi_provenance(source_time, ticks)
        values = np.load(directory / "eq.psi.values.npy", mmap_mode="r", allow_pickle=False)
        flags = np.load(directory / "eq.psi.flags.npy", mmap_mode="r", allow_pickle=False)
        if values.shape != flags.shape or values.shape != (len(ticks), 65, 65):
            raise ValueError(f"PSI shape mismatch on {device}:{shot_id}")
        start = perf_counter()
        for lo in range(0, len(plan), 1024):
            rows = slice(lo, lo + 1024)
            decoded, mask = decode_psi(native, plan, rows)
            np.testing.assert_array_equal(decoded.view(np.uint32), values[rows].view(np.uint32))
            np.testing.assert_array_equal(mask, flags[rows])
        window = np.load(directory / "windows.npy", mmap_mode="r", allow_pickle=False)
        for length, bit in ((10, 1), (32, 2)):
            ends = window["end_row"][(window["kind"] == 1) & ((window["window_length_flags"] & bit) != 0)]
            if len(ends):
                end = int(ends[len(ends) // 2])
                rows = slice(end - length + 1, end + 1)
                region = (slice(30, 35), slice(30, 35))
                decoded, mask = decode_psi(native, plan, rows, region=region)
                np.testing.assert_array_equal(decoded.view(np.uint32), values[rows, *region].view(np.uint32))
                np.testing.assert_array_equal(mask, flags[rows, *region])
        dense = values.nbytes + flags.nbytes
        compact = native.nbytes + plan.nbytes
        result = {
            "device": device, "shot_id": shot_id, "encoding": "native_linear_v1",
            "native_frames": len(native), "ticks": len(ticks), "dense_payload_bytes": dense,
            "compact_payload_bytes": compact, "ratio": compact / dense, "comparison_seconds": perf_counter() - start,
            "values_and_flags": "bitwise_equal",
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    return {"pilot_dataset_id": manifest["dataset_id"], "pilot_manifest_sha256": ready["manifest_sha256"], "shots": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--shot", type=_shot_argument, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, check(args.raw_root, args.pilot, args.shot))


if __name__ == "__main__":
    main()
