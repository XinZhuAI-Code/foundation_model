"""清点 EAST 补充归档和可绑定时钟的代表字段。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py

from a100_east_reader import _ARCHIVES, _EFIT, _TIME_KEY, _WAVE, _find_clock, _text_attr
from index_a100_sources import HDF5_ERRORS, NON_SIGNALS, _directory_shots, _ordered, _write_text
from prepare_a100_data import _hash_file, _shot_argument


EXTRA_ARCHIVES = tuple(a for a in _ARCHIVES if a not in {_WAVE, _EFIT}) + (
    "2026_3_24_new/GASDiag", "2026_3_24_new/PCSFASTDiag",
)


def _metadata(path, archive):
    fields, issues = [], []
    try:
        with h5py.File(path, "r") as file:
            def inspect(name, item):
                leaf = name.rsplit("/", 1)[-1]
                if (not isinstance(item, h5py.Dataset) or not item.shape or item.dtype.kind not in "biuf"
                        or _TIME_KEY.fullmatch(leaf) or leaf in NON_SIGNALS):
                    return
                try:
                    linked = _find_clock(item, archive)
                    field = {"path": name, "shape": item.shape, "unit": _text_attr(item, "units", "unit") or None}
                    if linked is not None:
                        clock, axis = linked
                        field.update(time_path=clock.name, time_axis=axis, time_unit=_text_attr(clock, "units", "unit") or None)
                    fields.append(field)
                except HDF5_ERRORS as error:
                    issues.append({"dataset": name, "error": str(error)})

            file.visititems(inspect)
    except HDF5_ERRORS as error:
        issues.append({"error": str(error)})
    counts = Counter("linked" if "time_path" in field else "unlinked" for field in fields)
    return {"path": str(path), "counts": counts, "fields": fields, "issues": issues}


def run(east_root, shot_list, output):
    if output.exists():
        raise FileExistsError(output)
    primary = {shot for device, shot in (_shot_argument(line.strip()) for line in
               shot_list.read_text(encoding="utf-8-sig").splitlines() if line.strip()) if device == "EAST"}
    if not primary:
        raise ValueError("No EAST shots in the primary list")
    discovered = set()
    archives, issues = {}, []
    for archive in EXTRA_ARCHIVES:
        directory = east_root / archive
        found = _directory_shots(directory, ".h5", directories=False, issues=issues)
        discovered.update(found)
        ordered = _ordered(found)
        selected = {shot for shot in ("100000", "120344", "140000") if shot in found}
        if ordered:
            selected.update((ordered[0], ordered[len(ordered) // 2], ordered[-1]))
        archives[archive] = {
            "path": str(directory), "shots": ordered, "primary_matches": len(found & primary),
            "additional_shots": len(found - primary),
            "samples": [_metadata(directory / f"{shot}.h5", archive) for shot in _ordered(selected)],
        }
        print(json.dumps({"archive": archive, "shots": len(found), "primary": len(found & primary),
                          "additional": len(found - primary)}), flush=True)
    report = {
        "east_root": str(east_root), "primary_shot_list_sha256": _hash_file(shot_list),
        "primary_count": len(primary), "supplement_count": len(discovered),
        "primary_with_supplements": len(primary & discovered),
        "supplement_only_shots": _ordered(discovered - primary),
        "union_count": len(primary | discovered), "archives": archives, "issues": issues,
    }
    _write_text(output, json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--east-root", type=Path, required=True)
    parser.add_argument("--primary-shot-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.east_root.resolve(), args.primary_shot_list.resolve(), args.output.resolve())
    print(json.dumps({key: report[key] for key in
                     ("primary_count", "supplement_count", "primary_with_supplements", "union_count")}), flush=True)


if __name__ == "__main__":
    main()
