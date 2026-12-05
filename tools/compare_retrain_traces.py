import argparse
import json
import math
import sys
from pathlib import Path


from trace_retrain import INITIALIZATION, STEP_STAGES

STAGES = (INITIALIZATION, *STEP_STAGES)


def read_run(directory):
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("rank-*.json")]
    if not reports:
        raise ValueError(f"No completed rank traces in {directory}")
    first = reports[0]
    world_size = first["world_size"]
    if {report["rank"] for report in reports} != set(range(world_size)) or len(reports) != world_size:
        raise ValueError(f"Expected one completed trace per rank (0 through {world_size - 1}) in {directory}")

    expected_steps = first["settings"]["steps"]
    if type(expected_steps) is not int or expected_steps < 1:
        raise ValueError(f"Invalid number of steps in {directory}")

    expected = {(0, 0, "master_shard")} | {
        (step, stage, name)
        for step in range(1, expected_steps + 1)
        for stage, names in enumerate(STEP_STAGES.values(), start=1)
        for name in names
    }
    events = {}
    for report in reports:
        rank = report["rank"]
        for field in ("schema", "world_size", "transformers", "settings"):
            if report[field] != first[field]:
                raise ValueError(f"Inconsistent {field} for rank {rank} in {directory}")
        if report["schema"] != 1:
            raise ValueError(f"Unsupported trace format in {directory}")
        if report["settings"].get("cpu") is False:
            runtime = report.get("runtime", {})
            if not all(runtime.get(field) for field in ("cuda", "nccl", "gpu", "compute_capability")):
                raise ValueError(f"Missing CUDA, NCCL or GPU metadata for rank {rank} in {directory}")
            if not report["settings"].get("model_weights_sha256"):
                raise ValueError(f"Missing base model weight digest for rank {rank} in {directory}")
        measured = set()
        for measurement in report["measurements"]:
            step, stage = measurement["step"], STAGES.index(measurement["stage"])
            key = step, stage, rank, measurement["name"]
            if key in events:
                raise ValueError(f"Duplicate measurement {key} in {directory}")
            numerical_value(measurement)
            events[key] = measurement
            measured.add((step, stage, measurement["name"]))
        if measured != expected:
            missing = [(step, STAGES[stage], name) for step, stage, name in sorted(expected - measured)]
            raise ValueError(f"Incomplete or unexpected steps for rank {rank} in {directory}. Missing {missing}")
    return first, {report["rank"]: report.get("runtime") for report in reports}, events


def signature(value):
    if isinstance(value, dict):
        return value["dtype"], value["shape"], value["sha256"]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("A scalar trace value is non-finite")
    return value


def numerical_value(measurement):
    value = signature(measurement["value"])
    mask = measurement.get("detail", {}).get("attn_mask")
    if mask is not None:
        return value, signature(mask)
    return value


def observation(measurement):
    value = measurement["value"]
    stride = value.get("stride") if isinstance(value, dict) else None
    return stride, measurement.get("detail")


def label(key):
    step, stage, rank, name = key
    return f"step {step}, {STAGES[stage]}, rank {rank}, {name}"


def compare(reference_dir, candidate_dir):
    left, left_runtime, reference = read_run(reference_dir)
    right, right_runtime, candidate = read_run(candidate_dir)
    changed_settings = sorted(
        field for field in left["settings"].keys() | right["settings"].keys()
        if left["settings"].get(field) != right["settings"].get(field)
    )
    if changed_settings:
        raise ValueError(f"Run settings differ: {', '.join(changed_settings)}")
    if left_runtime != right_runtime:
        raise ValueError("CUDA, NCCL or GPU metadata differ between corresponding ranks")
    if left["world_size"] != right["world_size"] or reference.keys() != candidate.keys():
        first = min(reference.keys() ^ candidate.keys(), default=None)
        location = f" at {label(first)}" if first else ""
        raise ValueError(f"Trace measurements differ between runs{location}")

    print(f"Transformers {left['transformers']} vs {right['transformers']}, {left['world_size']} ranks")
    different = []
    observed = []
    for key in sorted(reference):
        a, b = reference[key], candidate[key]
        if numerical_value(a) != numerical_value(b):
            different.append(key)
        if observation(a) != observation(b):
            observed.append(key)

    if observed:
        first = observed[0]
        print(f"First layout or call metadata difference ({len(observed)} measurements): {label(first)}")
        print(f"  reference {observation(reference[first])}")
        print(f"  candidate {observation(candidate[first])}")
    if not different:
        print(f"Numerical values match in all {len(reference)} measurements.")
        return 0

    first_phase = different[0][:2]
    first_differences = [key for key in different if key[:2] == first_phase]
    print(f"First numerical difference: step {first_phase[0]}, {STAGES[first_phase[1]]}")
    for key in first_differences[:12]:
        print(f"  {label(key)}")
        print(f"    reference {numerical_value(reference[key])}")
        print(f"    candidate {numerical_value(candidate[key])}")
    if len(first_differences) > 12:
        print(f"  {len(first_differences) - 12} more differences at this step and stage")
    return 1


def main():
    parser = argparse.ArgumentParser(description="Find the first measured difference in two complete ZeRO-3 traces.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        return compare(args.reference, args.candidate)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Cannot compare traces: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
