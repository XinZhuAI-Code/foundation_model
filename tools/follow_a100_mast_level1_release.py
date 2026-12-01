"""从已核对的 MAST Level 1 来源接续生产合并。"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import merge_a100_mast_level1 as merge


READY_MARKERS = {"efm": merge.efm.READY, "wave": "WAVE_SUPPLEMENT_READY.json",
                 "diagnostic": merge.DIAGNOSTIC_READY}
REPORT_FORMAT = "mast_level1_local_verification_plan_v1"
COVERAGE_FORMAT = "mast_level1_source_coverage_v1"


def _verified_roots(rows, root, *, census_sha=None):
    result, supplemental, paths = defaultdict(list), defaultdict(list), set()
    for row in rows:
        family = row["family"]
        path = Path(row["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or path == root or path in paths or str(path) != row["path"]:
            raise ValueError(f"Unexpected MAST Level 1 campaign path: {path}")
        paths.add(path)
        plan = path / "plan.json"
        ready = path / READY_MARKERS[family]
        raw_plan, raw_ready = plan.read_bytes(), ready.read_bytes()
        document = json.loads(raw_plan)
        if (sha256(raw_plan).hexdigest() != row["plan_file_sha256"]
                or merge._digest_json(document) != row["plan_sha256"]
                or sha256(raw_ready).hexdigest() != row["ready_sha256"]
                or len(document["requested_shots"]) != row["planned_shots"]):
            raise ValueError(f"MAST Level 1 campaign changed since source verification: {path}")
        group = (supplemental if census_sha is not None and document["shot_list_sha256"] != census_sha else result)
        group[family].append(path)
    return result, supplemental


def verify_source_coverage(proof_path, shot_list, campaign_root):
    raw = proof_path.read_bytes()
    proof = json.loads(raw)
    census_sha, shots = merge.efm._shot_list(shot_list, 0, None)
    if (proof.get("format") != COVERAGE_FORMAT or proof.get("status") != "complete"
            or proof.get("frozen_shot_list_sha256") != census_sha or proof.get("frozen_shots") != len(shots)):
        raise ValueError(f"Unverified MAST Level 1 source coverage: {proof_path}")
    report = Path(proof["reconciliation"]).resolve(strict=True)
    if not report.is_relative_to(campaign_root) or str(report) != proof["reconciliation"]:
        raise ValueError(f"Unexpected MAST reconciliation path: {report}")
    raw_report = report.read_bytes()
    document = json.loads(raw_report)
    if (sha256(raw_report).hexdigest() != proof["reconciliation_sha256"]
            or document["format"] != REPORT_FORMAT or document["frozen_shot_list_sha256"] != census_sha
            or document["frozen_shots"] != len(shots)
            or any(document[name] != proof[name] for name in ("public_campaigns", "local_campaigns"))):
        raise ValueError(f"Source coverage no longer matches its reconciliation: {report}")
    for family in READY_MARKERS:
        summary = document["families"][family]["summary"]
        if summary.get("public_closed_shots") != len(shots):
            raise ValueError(f"Public MAST {family} scope remains incomplete")
    public, supplemental = _verified_roots(proof["public_campaigns"], campaign_root, census_sha=census_sha)
    local, _ = _verified_roots(proof["local_campaigns"], campaign_root)
    if public.keys() != READY_MARKERS.keys():
        raise ValueError("Verified MAST source coverage must include EFM, wave and diagnostic campaigns")
    for family, paths in local.items():
        supplemental[family].extend(paths)
    return public, supplemental, sha256(raw).hexdigest()


def verify_prestage_scope(report_path, request_path, shot_list, campaign_root):
    from plan_a100_mast_local_supplements import build_probe_request

    for path in (report_path, request_path):
        if path.resolve(strict=True) != path or not path.is_relative_to(campaign_root):
            raise ValueError(f"Unexpected MAST source audit path: {path}")
    census_sha, shots = merge.efm._shot_list(shot_list, 0, None)
    report_raw = report_path.read_bytes()
    report = json.loads(report_raw)
    if (report.get("format") != REPORT_FORMAT or report.get("frozen_shot_list_sha256") != census_sha
            or report.get("frozen_shots") != len(shots)
            or any(report["families"][family]["summary"]["public_closed_shots"] != len(shots)
                   for family in READY_MARKERS)):
        raise ValueError(f"Expected the complete public reconciliation: {report_path}")
    request_raw = request_path.read_bytes()
    request = json.loads(request_raw)
    if (request != build_probe_request(report, sha256(report_raw).hexdigest())
            or len(request["requested_shots"]) != request["candidate_shots"]
            or set(request["requested_shots"]) - set(shots)):
        raise ValueError(f"Prestage requires the exact full local probe scope: {request_path}")
    public, supplemental = _verified_roots(report["public_campaigns"], campaign_root, census_sha=census_sha)
    if public.keys() != READY_MARKERS.keys():
        raise ValueError("Public reconciliation is missing a MAST source family")
    local, _ = _verified_roots(report["local_campaigns"], campaign_root)
    for family, paths in local.items():
        supplemental[family].extend(paths)
    return public, supplemental, request["requested_shots"], sha256(request_raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline-index", "shot-list", "grid", "output", "proof", "campaign-root", "scratch-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--scratch-max-mib", type=int, default=2048)
    parser.add_argument("--prestage-report", type=Path)
    parser.add_argument("--prestage-request", type=Path)
    parser.add_argument("--prestage-batch-limit", type=int)
    parser.add_argument("--prestage-equivalence", type=Path)
    args = parser.parse_args()
    root = args.campaign_root.resolve(strict=True)
    if bool(args.prestage_report) != bool(args.prestage_request) or (
            args.prestage_batch_limit is not None and not args.prestage_report):
        parser.error("Prestage requires the reconciliation and its complete probe request")
    if args.prestage_report and args.prestage_equivalence:
        parser.error("Use the checked prestage equivalence with the final merge")
    options = {}
    proof_hash = None
    if args.prestage_report:
        public, supplemental, excluded, request_hash = verify_prestage_scope(
            args.prestage_report, args.prestage_request, args.shot_list, root)
        options = {"prestage_exclude_shots": excluded, "prestage_request_sha256": request_hash,
                   "prestage_batch_limit": args.prestage_batch_limit}
    else:
        print("Waiting for the exact MAST q recovery index and verified native source coverage", flush=True)
        while not args.baseline_index.is_file() or not args.proof.is_file():
            sleep(20)
        public, supplemental, proof_hash = verify_source_coverage(args.proof, args.shot_list, root)
        if args.prestage_equivalence is not None:
            options["prestage_equivalence"] = args.prestage_equivalence
    report = merge.run(args.baseline_index, args.shot_list, args.grid, args.output, public["efm"],
                       fallback_roots=supplemental["efm"], wave_roots=public["wave"],
                       diagnostic_roots=public["diagnostic"], wave_fallback_roots=supplemental["wave"],
                       diagnostic_fallback_roots=supplemental["diagnostic"], workers=args.workers,
                       scratch_dir=args.scratch_dir, scratch_max_mib=args.scratch_max_mib,
                       source_coverage_sha256=proof_hash, **options)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
