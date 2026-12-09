"""Read elapsed platform clocks between two retired CV32 instructions."""

import argparse
import json
from pathlib import Path


def measure(trace, column, begin, end, clock_ps, overhead):
    events = []
    with trace.open(encoding="ascii") as lines:
        for line in lines:
            fields = line.split(maxsplit=4)
            if len(fields) >= 4 and fields[column].lower() in (begin, end):
                events.append((int(fields[0]), int(fields[1]), fields[2], fields[column].lower()))
    if not events:
        return None
    if [event[3] for event in events] != [begin, end]:
        raise ValueError(f"Expected one ordered boundary pair in {trace}, found {len(events)} events")
    first, last = events
    delta_ps = last[0] - first[0]
    clocks, remainder = divmod(delta_ps, clock_ps)
    if clocks <= overhead or remainder:
        raise ValueError(f"Unexpected trace delta of {delta_ps} ps in {trace}")
    return {
        "trace": trace.name,
        "start_pc": first[2],
        "end_pc": last[2],
        "start_ps": first[0],
        "end_ps": last[0],
        "core_cycle_counter_delta": last[1] - first[1],
        "platform_cycles": clocks - overhead,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--start-pc", help="First retired boundary PC, from disassembly")
    parser.add_argument("--end-pc", help="Last retired boundary PC, from disassembly")
    parser.add_argument("--clock-ps", type=int, default=5000)
    parser.add_argument("--expected-cores", type=int, default=1)
    args = parser.parse_args()
    if args.clock_ps <= 0 or args.expected_cores <= 0:
        parser.error("Clock period and expected core count must be positive")
    if bool(args.start_pc) != bool(args.end_pc):
        parser.error("Supply both boundary PCs, or omit both to count sentinel markers")
    if args.start_pc:
        column, overhead = 2, 0
        begin = args.start_pc.lower().removeprefix("0x")
        end = args.end_pc.lower().removeprefix("0x")
    else:
        # Match PROFILE_SENTINEL in MAGIA: subtract the one marker cycle.
        column, overhead = 3, 1
        begin, end = "5aa00013", "5ff00013"
    measurements = []
    for trace in sorted(args.trace_dir.glob("trace_core_*.log")):
        result = measure(trace, column, begin, end, args.clock_ps, overhead)
        if result:
            measurements.append(result)
    if len(measurements) != args.expected_cores:
        raise ValueError(f"Expected {args.expected_cores} measured cores, found {len(measurements)}")
    print(json.dumps({
        "clock_period_ps": args.clock_ps,
        "marker_overhead_cycles": overhead,
        "maximum_platform_cycles": max(entry["platform_cycles"] for entry in measurements),
        "measurements": measurements,
    }, indent=2))


if __name__ == "__main__":
    main()
