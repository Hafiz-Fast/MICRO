"""Data validation for CI: check every dataset the models and the service depend on.

    python -m evaluation.validate_data                    # inputs only (always in git)
    python -m evaluation.validate_data --require-deeppcb  # also DeepPCB (after `dvc pull`)

Checks
  DeepPCB (Module 1)   split files match the committed contract (counts, box counts, line-ending
                       independent hashes), every image/label exists, JPEGs open at the expected
                       size, labels are five integers with a known class and a box inside the image,
                       train/val/test do not overlap, and data/splits/deeppcb.json still matches.
  BOM + netlist (M2)   both parse and cross-validate (same references, every pin on a net).
  MOSFET catalog (M3)  required fields, positive limits, unique part numbers, 3-pin D/G/S pinouts,
                       datasheet URL and evidence for every part.
  Supplier quotes (M4) every quote names a catalogued part, a known currency, positive ascending
                       price breaks, non-negative stock and a valid timestamp.

Exit code 1 when any check fails; --report writes the full result as JSON.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

from preprocessing.dataset import CLASS_NAMES, DEFAULT_DATA_ROOT, PROJECT_ROOT

CONTRACT_PATH = PROJECT_ROOT / "data/deeppcb_contract.json"
SPLIT_PATH = PROJECT_ROOT / "data/splits/deeppcb.json"
INPUTS = PROJECT_ROOT / "data/inputs"
SPEC_FIELDS = ("vds_max_v", "id_max_a", "vgs_th_max_v", "rds_on_max_ohm", "pd_max_w")


class Checks:
    """Collects pass/fail results so one run reports every problem, not just the first."""

    def __init__(self):
        self.results = []

    def check(self, section, name, passed, detail=""):
        self.results.append({"section": section, "check": name, "passed": bool(passed), "detail": detail})
        return passed

    @property
    def failed(self):
        return [r for r in self.results if not r["passed"]]


def lf_sha256(path):
    """Hash with LF line endings so Windows (autocrlf) and Linux checkouts agree."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _split_entries(root, split):
    entries = []
    for line in (root / f"{split}.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields:
            entries.append(fields)
    return entries


# ---------------------------------------------------------------- DeepPCB

def summarize_deeppcb(root):
    """Counts and hashes in the same shape as data/deeppcb_contract.json."""
    root = Path(root)
    summary = {"image_size": None, "splits": {}}
    for split in ("trainval", "test"):
        entries = _split_entries(root, split)
        boxes = sum(1 for _, label in entries if (root / label).is_file()
                    for line in (root / label).read_text(encoding="utf-8").splitlines() if line.strip())
        summary["splits"][split] = {"samples": len(entries), "boxes": boxes,
                                    "split_sha256_lf": lf_sha256(root / f"{split}.txt")}
    return summary


def validate_deeppcb(checks, root=DEFAULT_DATA_ROOT, contract_path=CONTRACT_PATH, split_path=SPLIT_PATH):
    section = "DeepPCB"
    root = Path(root)
    if not checks.check(section, "split files present",
                        all((root / f"{s}.txt").is_file() for s in ("trainval", "test")),
                        f"looked in {root}; run `dvc pull data/raw/DeepPCB.dvc`"):
        return
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    width, height = contract["image_size"]

    seen = {}
    for split in ("trainval", "test"):
        entries = _split_entries(root, split)
        expected = contract["splits"][split]
        checks.check(section, f"{split}: sample count", len(entries) == expected["samples"],
                     f"{len(entries)} (contract {expected['samples']})")
        checks.check(section, f"{split}: split file unchanged",
                     lf_sha256(root / f"{split}.txt") == expected["split_sha256_lf"])

        missing, bad_images, bad_labels, boxes, per_class = [], [], [], 0, dict.fromkeys(CLASS_NAMES, 0)
        for image_ref, label_ref in entries:
            base = Path(image_ref)
            image = root / base.with_name(f"{base.stem}_test.jpg")
            label = root / label_ref
            seen.setdefault(base.as_posix(), set()).add(split)
            if not (image.is_file() and label.is_file()):
                missing.append(base.as_posix())
                continue
            try:
                with Image.open(image) as photo:
                    if photo.format != "JPEG" or photo.size != (width, height):
                        bad_images.append(f"{image.name}: {photo.format} {photo.size}")
            except OSError as error:
                bad_images.append(f"{image.name}: {error}")
            for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    x1, y1, x2, y2, class_id = map(int, line.split())
                except ValueError:
                    bad_labels.append(f"{label_ref}:{number} not five integers")
                    continue
                if class_id not in CLASS_NAMES:
                    bad_labels.append(f"{label_ref}:{number} unknown class {class_id}")
                elif not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    bad_labels.append(f"{label_ref}:{number} box outside the image")
                else:
                    boxes += 1
                    per_class[class_id] += 1
        checks.check(section, f"{split}: every image and label exists", not missing, ", ".join(missing[:5]))
        checks.check(section, f"{split}: images are {width}x{height} JPEGs", not bad_images, "; ".join(bad_images[:5]))
        checks.check(section, f"{split}: labels valid", not bad_labels, "; ".join(bad_labels[:5]))
        checks.check(section, f"{split}: box count", boxes == expected["boxes"], f"{boxes} (contract {expected['boxes']})")
        empty = [CLASS_NAMES[c] for c, n in per_class.items() if n == 0]
        checks.check(section, f"{split}: every defect class present", not empty, ", ".join(empty))

    leaked = sorted(base for base, splits in seen.items() if len(splits) > 1)
    checks.check(section, "trainval and test do not overlap", not leaked, ", ".join(leaked[:5]))

    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    checks.check(section, "train/val split built from this trainval.txt",
                 split["source_sha256"] == contract["splits"]["trainval"]["split_sha256_lf"])
    train, val = set(split["train_indices"]), set(split["val_indices"])
    checks.check(section, "train/val split disjoint and complete",
                 not (train & val) and train | val == set(range(contract["splits"]["trainval"]["samples"])))
    checks.check(section, "train/val split keeps groups apart",
                 not set(split["train_groups"]) & set(split["val_groups"]))


# ---------------------------------------------------------------- Modules 2-4

def validate_inputs(checks, inputs=INPUTS):
    from components.circuit_map import build_circuit_map

    inputs = Path(inputs)
    try:
        circuit = build_circuit_map(inputs / "bom.csv", inputs / "board.net")
        validation = circuit["validation"]
        checks.check("BOM + netlist", "BOM and netlist agree", validation["is_valid"],
                     json.dumps({k: v for k, v in validation.items() if k != "is_valid"})[:300])
        checks.check("BOM + netlist", "has transistors to replace",
                     any(c["reference"].upper().startswith("Q") for c in circuit["components"]))
    except Exception as error:  # a parse error is a failed check, not a crash
        checks.check("BOM + netlist", "BOM and netlist parse", False, f"{type(error).__name__}: {error}")

    section = "MOSFET catalog"
    catalog = json.loads((inputs / "mosfet_catalog.json").read_text(encoding="utf-8"))
    parts = catalog.get("candidates", [])
    checks.check(section, "has a version and parts", catalog.get("catalog_version") and parts)
    numbers = [p.get("part_number") for p in parts]
    checks.check(section, "part numbers unique", len(numbers) == len(set(numbers)))
    problems = []
    for part in parts:
        name = part.get("part_number", "?")
        for field in ("manufacturer", "channel", "package"):
            if not part.get(field):
                problems.append(f"{name}: no {field}")
        if part.get("channel") not in ("N-channel", "P-channel"):
            problems.append(f"{name}: channel {part.get('channel')!r}")
        if sorted((part.get("pinout") or {}).values()) != ["D", "G", "S"]:
            problems.append(f"{name}: pinout is not D/G/S")
        specs = part.get("specs") or {}
        for field in SPEC_FIELDS:
            value = specs.get(field)
            if value is not None and not (isinstance(value, (int, float)) and value > 0):
                problems.append(f"{name}: {field}={value!r}")
        sheet = part.get("datasheet") or {}
        if not str(sheet.get("url", "")).startswith("http") or not sheet.get("evidence"):
            problems.append(f"{name}: datasheet url/evidence missing")
    checks.check(section, "every part complete and physically valid", not problems, "; ".join(problems[:6]))

    section = "Supplier quotes"
    payload = json.loads((inputs / "supplier_quotes.json").read_text(encoding="utf-8"))
    rates = payload.get("exchange_rates_to_usd", {})
    quotes = payload.get("quotes", [])
    checks.check(section, "has quotes and exchange rates",
                 quotes and rates.get("USD") == 1.0 and all(v > 0 for v in rates.values()))
    problems = []
    for quote in quotes:
        name = f"{quote.get('supplier')}/{quote.get('sku')}"
        if quote.get("part_number") not in numbers:
            problems.append(f"{name}: part {quote.get('part_number')} not in catalog")
        if quote.get("currency") not in rates:
            problems.append(f"{name}: unknown currency {quote.get('currency')}")
        if not (isinstance(quote.get("stock"), int) and quote["stock"] >= 0):
            problems.append(f"{name}: stock {quote.get('stock')!r}")
        if not (isinstance(quote.get("lead_time_days"), int) and quote["lead_time_days"] >= 0):
            problems.append(f"{name}: lead time {quote.get('lead_time_days')!r}")
        breaks = quote.get("price_breaks") or []
        quantities = [b.get("min_qty") for b in breaks]
        if not breaks or quantities != sorted(set(quantities)) or any(b.get("unit_price", 0) <= 0 for b in breaks):
            problems.append(f"{name}: price breaks not positive and ascending")
        try:
            datetime.fromisoformat(str(quote.get("quote_timestamp")).replace("Z", "+00:00"))
        except ValueError:
            problems.append(f"{name}: bad timestamp {quote.get('quote_timestamp')!r}")
    checks.check(section, "every quote valid", not problems, "; ".join(problems[:6]))
    keys = [(q.get("supplier"), q.get("sku")) for q in quotes]
    checks.check(section, "no duplicate supplier SKUs", len(keys) == len(set(keys)))


# ---------------------------------------------------------------- CLI

def report_markdown(checks):
    lines = ["## Data validation", "", "| Section | Check | Result |", "|---|---|---|"]
    for r in checks.results:
        detail = f" ({r['detail']})" if r["detail"] and not r["passed"] else ""
        lines.append(f"| {r['section']} | {r['check']} | {'✅ pass' if r['passed'] else '❌ fail' + detail} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--require-deeppcb", action="store_true", help="fail if the DeepPCB data is missing")
    parser.add_argument("--write-contract", action="store_true",
                        help="record the current DeepPCB counts and hashes as the contract (after a deliberate data change)")
    parser.add_argument("--report", type=Path, help="write the results as JSON")
    parser.add_argument("--summary", type=Path, help="append a Markdown table (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    if args.write_contract:
        contract = {"dataset": "DeepPCB", **summarize_deeppcb(args.root), "image_size": [640, 640]}
        CONTRACT_PATH.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {CONTRACT_PATH}")
        return 0

    checks = Checks()
    validate_inputs(checks)
    if args.require_deeppcb or (Path(args.root) / "test.txt").is_file():
        validate_deeppcb(checks, args.root)
    else:
        print("DeepPCB data not present: skipped (use --require-deeppcb in CI)")

    for r in checks.results:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['section']}: {r['check']}"
              + (f" -- {r['detail']}" if r["detail"] and not r["passed"] else ""))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"passed": not checks.failed, "checks": checks.results}, indent=2),
                               encoding="utf-8")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(report_markdown(checks))
    print(f"{len(checks.results) - len(checks.failed)}/{len(checks.results)} checks passed")
    return 1 if checks.failed else 0


if __name__ == "__main__":
    sys.exit(main())
