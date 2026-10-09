"""Compare white-disk replay trace with hand-labelled frame centers."""

import argparse
import csv
import math


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return {int(row["frame"]): row for row in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", help="CSV: frame,present,center_x,center_y")
    parser.add_argument("trace", help="--trace CSV from replay, with frame numbers starting at 1")
    args = parser.parse_args()
    labels = read_rows(args.labels)
    trace = read_rows(args.trace)
    if not labels:
        parser.error("labels CSV is empty")
    missing = sorted(set(labels) - set(trace))
    if missing:
        parser.error(f"trace missing labelled frames: {missing[:10]}")

    errors = []
    present = no_disk = missed = false_positive = 0
    for frame, label in labels.items():
        expected = label["present"].strip().lower() in {"1", "true", "yes"}
        detected = trace[frame]["confirmed"].strip().lower() in {"1", "true"}
        if expected:
            present += 1
            if detected:
                errors.append(math.hypot(float(trace[frame]["center_x"]) - float(label["center_x"]),
                                         float(trace[frame]["center_y"]) - float(label["center_y"])))
            else:
                missed += 1
        else:
            no_disk += 1
            false_positive += detected

    within_10 = sum(error <= 10 for error in errors)
    print(f"labelled={len(labels)} present={present} no_disk={no_disk}")
    print(f"confirmed={len(errors)} missed={missed} no_disk_false_positive={false_positive}")
    if errors:
        print(f"confirmed_within_10px={within_10 / len(errors):.1%} "
              f"present_within_10px={within_10 / present:.1%} "
              f"max_error_px={max(errors):.2f}")
    else:
        print("confirmed_within_10px=none")


if __name__ == "__main__":
    main()
