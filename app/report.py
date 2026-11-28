"""One-photo board check: run Modules 1-4 in order and explain each result in plain language.

The browser only shows what this returns. All processing happens here:

  photo -> Module 1 defects -> circuit estimated from the copper pattern -> Module 2 circuit map
        -> Module 3 replacement parts for every transistor -> Module 4 best place to buy each one
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path

from components.circuit_map import build_circuit_map, infer_rail_voltages
from components.image_to_circuit import synthesize_bom_and_netlist_from_image
from ranking.cost_performance import DEFAULT_QUOTES_PATH, rank_eligible_candidates
from recommendations.recommender import DEFAULT_CATALOG_PATH, recommend_replacements

ORDER_QUANTITY = 100
CURRENCY = "USD"

# What each DeepPCB defect type means for someone who has never seen a circuit board.
DEFECT_GUIDE = {
    "Open": ("Broken track", "serious",
             "A copper track is cut, so electricity can't get through. The circuit won't work."),
    "Short": ("Short circuit", "serious",
              "Two tracks that should be separate are touching. This can stop the board working or damage parts."),
    "Mousebite": ("Bitten edge", "minor",
                  "A small bite is missing from the edge of a track. It still conducts but is weaker and may break later."),
    "Spur": ("Copper spike", "minor",
             "A thin sliver of copper sticks out from a track. It may touch a nearby track and cause a short."),
    "Copper": ("Extra copper", "minor",
               "A leftover blob of copper sits where there should be none. It may connect things that shouldn't be."),
    "Pin hole": ("Pin hole", "minor",
                 "A tiny hole in the copper. It weakens the connection at that spot."),
}

# category -> (group name, what the group does, what one such part does)
PART_GROUPS = {
    "Resistor": ("Resistors", "Control how much electricity flows", "a resistor, which limits how much electricity flows"),
    "Potentiometer / Variable Resistor": ("Adjustable resistors", "Resistors you can turn to tune the circuit",
                                          "an adjustable resistor"),
    "Transistor / MOSFET": ("Transistors", "Tiny electronic switches", "a transistor, a tiny electronic switch"),
    "IC / Microcontroller / Regulator": ("Chips", "The 'brains' and power regulators of the board",
                                         "a chip"),
    "Capacitor": ("Capacitors", "Store a small charge to keep the power steady",
                  "a capacitor, which keeps the power steady"),
    "Diode / LED": ("Diodes", "Let electricity flow in one direction only",
                    "a diode, which lets electricity flow one way only"),
    "Inductor": ("Coils (inductors)", "Smooth out changes in current", "a coil, which smooths the current"),
    "Connector": ("Connectors", "Where cables plug in", "a connector"),
    "Header / Socket / Connector": ("Connectors", "Where cables or other boards plug in", "a connector"),
    "Solder Jumper": ("Jumpers", "Small solder links that set options", "a jumper"),
}
CHIP_ROLES = {"7805": "a 5 V voltage regulator: it turns the input power into a steady 5 volts",
              "LT1373": "a voltage booster: it raises 5 volts to the 13 V programming voltage",
              "PIC": "a socket for the microcontroller (a tiny computer) being programmed",
              "24C": "a socket for a memory chip",
              "74HC": "a logic chip that passes signals on"}

SPEC_PLAIN = {
    "vds_max_v": ("Can only handle {cand:g} volts, but this spot needs at least {req:g} volts.", 1),
    "id_max_a": ("Can only carry {cand:g} mA, but this spot needs at least {req:g} mA.", 1000),
    "vgs_th_max_v": ("Needs {cand:g} volts to switch on, but the circuit only gives about {req:g} volts.", 1),
    "rds_on_max_ohm": ("Wastes too much energy when switched on ({cand:g} Ω resistance, limit is {req:g} Ω).", 1),
    "pd_max_w": ("Would get too hot: it can only get rid of {cand:g} W of heat, but needs {req:g} W.", 1),
}


def _plural(n, word, plural=None):
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _money(value):
    return round(float(value), 2) if value is not None else None


def _date(timestamp):
    try:
        return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).strftime("%d %b %Y")
    except (AttributeError, ValueError):
        return timestamp


# ---------------------------------------------------------------- step 1

def _inspection(detection):
    defects = []
    for number, d in enumerate(sorted(detection["detections"], key=lambda d: -d["score"]), 1):
        name, severity, meaning = DEFECT_GUIDE.get(d["class_name"], (d["class_name"], "minor", ""))
        defects.append({"number": number, "box": d["box"], "type": d["class_name"], "name": name,
                        "severity": severity, "meaning": meaning, "confidence": round(d["score"] * 100),
                        "confidence_exact": d["score"], "saliency": d.get("saliency")})

    groups = {}
    for d in defects:
        group = groups.setdefault(d["type"], {"type": d["type"], "name": d["name"], "severity": d["severity"],
                                              "meaning": d["meaning"], "count": 0})
        group["count"] += 1
    serious = sum(1 for d in defects if d["severity"] == "serious")

    if not defects:
        verdict = {"level": "ok", "title": "No faults found",
                   "message": "The board looks clean. We found no broken tracks, short circuits or other copper faults."}
    elif serious:
        verdict = {"level": "bad", "title": f"{_plural(len(defects), 'fault')} found",
                   "message": f"{_plural(serious, 'serious problem')} would stop this board from working. "
                              "It should be repaired or rejected before parts are soldered on."}
    else:
        verdict = {"level": "warn", "title": f"{_plural(len(defects), 'minor fault')} found",
                   "message": "Nothing here stops the board from working today, but these spots are weak "
                              "and could fail later. A quick repair is recommended."}

    return {
        "verdict": verdict,
        "defects": defects,
        "groups": sorted(groups.values(), key=lambda g: (g["severity"] != "serious", -g["count"])),
        "image": detection["image"],
        "seconds": round(detection["inference_ms"] / 1000, 1),
        "explanation": _explanation(detection.get("explanation")),
    }


def _explanation(saliency):
    if not saliency:
        return None
    return {
        "overlay_png": saliency["overlay_png"],
        "method": saliency["method"],
        "how_to_read": "The glow shows which pixels made the AI decide there is a fault. Red means strong evidence "
                       "and blue means weak evidence. A glow sitting on the copper fault itself means the AI is "
                       "looking at the right thing, not guessing from the background.",
        "confidence_note": "Confidence is how sure the AI is that the box contains that type of fault (0-100%). "
                           "We only show faults above the threshold below.",
    }


# ---------------------------------------------------------------- step 2

def _line_name(net, rails):
    """Plain name for a wire: power lines get their voltage, everything else is a signal wire."""
    volts = rails.get(net)
    if volts == 0:
        return "ground line (0 V)"
    if volts:
        return f"{volts:g} V power line"
    return None


def _part_role(component):
    kind = PART_GROUPS.get(component["category"], (component["category"], "", component["category"].lower()))
    if component["category"].startswith("IC"):
        value = component["value"].upper()
        return next((role for key, role in CHIP_ROLES.items() if key in value), kind[2])
    return kind[2]


def _circuit(circuit_map, topology):
    validation = circuit_map["validation"]
    components = circuit_map["components"]
    rails = infer_rail_voltages(components, circuit_map["nets"])
    kind_of = {c["reference"]: PART_GROUPS.get(c["category"], (c["category"],))[0] for c in components}

    groups = {}
    for c in components:
        name, role, _ = PART_GROUPS.get(c["category"], (c["category"], "", ""))
        group = groups.setdefault(name, {"name": name, "role": role, "count": 0, "references": []})
        group["count"] += 1
        group["references"].append(c["reference"])

    parts = []
    for c in components:
        neighbours, lines = [], []
        for pin in c["pins"]:
            line = _line_name(pin["net_name"], rails)
            if line:
                # Almost everything shares ground and the power lines, so list those separately.
                if line not in lines:
                    lines.append(line)
                continue
            for peer in pin["connected_peers"]:
                ref = peer.split(":", 1)[0]
                if ref != c["reference"] and ref not in neighbours:
                    neighbours.append(ref)
        role = _part_role(c)
        sentence = f"{c['reference']} ({c['value']}) is {role}."
        if neighbours:
            sentence += f" It is wired directly to {_plural(len(neighbours), 'other part')}."
        if lines:
            sentence += f" It is connected to the {' and the '.join(lines)}."
        parts.append({"reference": c["reference"], "value": c["value"], "kind": kind_of[c["reference"]],
                      "role": role, "sentence": sentence, "power_lines": lines,
                      "neighbours": [{"reference": r, "kind": kind_of.get(r, "Other")} for r in neighbours],
                      "replaceable": c["reference"].upper().startswith("Q")})

    power = sorted({(v, n) for n, v in rails.items() if any(n == p["net_name"] for c in components for p in c["pins"])})
    total = len(components)
    touched = sum(1 for d in topology["defects"] if d.get("touched_region_ids"))
    return {
        "headline": f"Your board connects {_plural(total, 'part')} through {_plural(validation['active_nets'], 'wire')}",
        "message": "The copper tracks in your photo are the board's wiring. From that pattern we worked out which "
                   "parts the board is built for and which part is wired to which.",
        "how_it_works": [
            "Power comes in and a regulator turns it into a steady 5 V for the whole board.",
            "A booster raises 5 V to 13 V, the voltage needed to program the chip in the socket.",
            "Transistors act as switches that turn the 5 V and 13 V on and off at the right moment.",
            "Resistors, capacitors, diodes and the coil protect and steady those voltages.",
        ] if any("PIC" in c["value"].upper() for c in components) else [],
        "power_lines": list(dict.fromkeys(_line_name(n, rails) for v, n in power)),
        "copper_coverage": round(topology["copper_coverage_ratio"] * 100),
        "copper_regions": topology["extracted_region_count"],
        "defects_on_tracks": touched,
        "check": {"ok": bool(validation["is_valid"]),
                  "message": "The parts list and the wiring agree with each other." if validation["is_valid"]
                  else "The parts list and the wiring don't fully agree. Check the technical details."},
        "groups": sorted(groups.values(), key=lambda g: -g["count"]),
        "parts": parts,
    }


# ---------------------------------------------------------------- step 3

def _needs(req):
    needs = [f"Fit the same {req['package']} holes, with its legs in the same order"]
    if req.get("min_vds_v"):
        needs.append(f"Handle at least {round(req['min_vds_v'], 1):g} volts")
    if req.get("min_id_a"):
        needs.append(f"Carry at least {req['min_id_a'] * 1000:.0f} mA of current")
    if req.get("max_vgs_th_v"):
        needs.append(f"Switch on with {req['max_vgs_th_v']:g} volts or less")
    return needs


def _how_needs_were_set(req):
    op = req.get("dynamic_circuit_derivation") or {}
    volts, ohms = op.get("operating_voltage_v"), op.get("minimum_connected_resistance_ohm")
    amps = op.get("estimated_branch_current_a")
    if not (volts and ohms and amps):
        return ""
    return (f"This transistor sits on a {volts:g} V line, and the smallest resistor wired to it is {ohms:g} Ω. "
            f"By Ohm's law at most about {amps * 1000:.0f} mA can flow ({volts:g} V ÷ {ohms:g} Ω). "
            f"We then add a 2.5× safety margin to the voltage and current, with a minimum of 20 V and 100 mA.")


def _plain_reasons(candidate):
    checks = candidate.get("checks") or {}
    reasons = []
    pkg = checks.get("package", {})
    if pkg and not pkg.get("passed"):
        reasons.append(f"Wrong shape: it is a {pkg['candidate']} part, but the board has holes for {pkg['required']}.")
    ch = checks.get("channel", {})
    if ch and not ch.get("passed"):
        reasons.append(f"Wrong type of switch: it is {ch['candidate']}, but this spot needs {ch['required']} "
                       "(it would switch the opposite way).")
    pins = checks.get("pinout", {})
    if pins and not pins.get("passed"):
        order = lambda p: "-".join(p[k] for k in sorted(p))  # noqa: E731
        reasons.append(f"Its legs are in a different order ({order(pins['candidate'])} instead of "
                       f"{order(pins['required'])}), so it would be connected the wrong way round.")
    for key, (text, scale) in SPEC_PLAIN.items():
        check = checks.get(key)
        if check and check.get("status") == "limit_violation":
            required = float(str(check["required"]).split()[-1])
            digits = 0 if scale == 1000 else 3
            reasons.append(text.format(cand=round(check["candidate"] * scale, digits), req=round(required * scale, digits)))
    return reasons or candidate.get("violations", [])


def _source(candidate):
    sheet = candidate.get("datasheet") or {}
    return {"url": sheet.get("url"), "revision": sheet.get("revision"), "evidence": sheet.get("evidence")}


def _replacement(report, chosen=None):
    """`chosen` is the part Module 4 picked, so steps 3 and 4 recommend the same part."""
    target = report["target_component"]
    req = report["operating_requirements"]
    eligible = sorted(report["eligible_candidates"], key=lambda c: -c["electrical_suitability_score"])
    options = [{"part_number": c["part_number"], "manufacturer": c["manufacturer"],
                "fit_score": round(c["electrical_suitability_score"]),
                "datasheet_url": _source(c)["url"], "source": _source(c),
                "needs_review": bool(c["requires_human_review"]),
                "specs": c["specs"]} for c in eligible]
    return {
        "reference": target["reference"],
        "original": target["value"],
        "needs": _needs(req),
        "how_needs_were_set": _how_needs_were_set(req),
        "checked": report["summary"]["total_catalog_candidates"],
        "fitting": len(options),
        "best": next((o for o in options if o["part_number"] == chosen), options[0] if options else None),
        "options": options,
        "rejected": [{"part_number": c["part_number"], "manufacturer": c["manufacturer"],
                      "reasons": _plain_reasons(c), "source": _source(c)}
                     for c in report["rejected_candidates"]],
    }


def _catalog_info():
    catalog = json.loads(Path(DEFAULT_CATALOG_PATH).read_text(encoding="utf-8"))
    return {"version": catalog.get("catalog_version"), "parts": len(catalog.get("candidates", []))}


# ---------------------------------------------------------------- step 4

def _trend(lstm):
    history, nxt = lstm.get("price_history_6w") or [], lstm.get("predicted_next_unit_price")
    if not history or nxt is None:
        return None
    change = (nxt - history[-1]) / history[-1] * 100 if history[-1] else 0
    if change > 1.5:
        text, direction = f"might rise about {change:.0f}% next week", "up"
    elif change < -1.5:
        text, direction = f"might drop about {-change:.0f}% next week", "down"
    else:
        text, direction = "should stay about the same next week", "flat"
    return {"text": text, "direction": direction, "history": history,
            "forecast": lstm.get("price_forecast_3w") or []}


def _purchase(ranking):
    reference = ranking["target_component"]["reference"]
    if not ranking["ranked_candidates"]:
        return {"reference": reference, "available": False,
                "message": "None of the fitting parts is offered in our supplier price list."}
    best = ranking["ranked_candidates"][0]
    quote, ml = best["best_quote"], best.get("ml_predictions") or {}
    fair = ml.get("linear_regression_fair_unit_price")
    if ml.get("linear_regression_valuation") == "undervalued_bargain":
        value_note = "Good deal: cheaper than similar parts usually cost."
    elif fair:
        value_note = f"A bit more than similar parts usually cost (about ${fair:.2f}), but still the best overall choice."
    else:
        value_note = ""
    return {
        "reference": reference,
        "available": True,
        "part_number": best["part_number"],
        "manufacturer": best["manufacturer"],
        "supplier": quote["supplier"],
        "sku": quote["sku"],
        "unit_price": quote["normalized_unit_price"],
        "total_price": _money(quote["total_price"]),
        "in_stock": quote["stock"],
        "enough_stock": bool(quote["sufficient_stock"]),
        "delivery_days": quote["lead_time_days"],
        "quote_date": _date(quote.get("quote_timestamp")),
        "quote_is_old": bool(quote.get("is_stale_quote")),
        "score": round(best["scores"]["total_score"]),
        "value_note": value_note,
        "trend": _trend(ml.get("lstm_forecast") or {}),
        "why": best.get("tradeoff_explanation", ""),
        "alternatives": [{"rank": c["rank"], "part_number": c["part_number"], "supplier": c["best_quote"]["supplier"],
                          "unit_price": c["best_quote"]["normalized_unit_price"],
                          "total_price": _money(c["best_quote"]["total_price"]),
                          "in_stock": c["best_quote"]["stock"], "delivery_days": c["best_quote"]["lead_time_days"],
                          "quote_date": _date(c["best_quote"].get("quote_timestamp")),
                          "score": round(c["scores"]["total_score"])}
                         for c in ranking["ranked_candidates"]],
    }


def _quotes_info():
    quotes = json.loads(Path(DEFAULT_QUOTES_PATH).read_text(encoding="utf-8"))
    entries = quotes.get("quotes", [])
    dates = sorted(q["quote_timestamp"] for q in entries if q.get("quote_timestamp"))
    return {"version": quotes.get("quotes_version"), "quotes": len(entries),
            "suppliers": sorted({q["supplier"] for q in entries}),
            "from": _date(dates[0]) if dates else None, "to": _date(dates[-1]) if dates else None}


# ---------------------------------------------------------------- pipeline

def analyze_board(image_bytes, filename, detector, score_threshold=None, explain=True):
    """Run the whole pipeline on one photo and return every step's result, ready to display."""
    threshold = score_threshold if score_threshold is not None else detector.info()["default_score_threshold"]
    detection = detector.predict(image_bytes, threshold, explain=explain)

    with tempfile.TemporaryDirectory(prefix="micro-analyze-") as work:
        work = Path(work)
        image_path = work / (Path(filename or "board.jpg").name or "board.jpg")
        image_path.write_bytes(image_bytes)
        synthesis = synthesize_bom_and_netlist_from_image(image_path, output_dir=work,
                                                          defects=detection["detections"])
        circuit_map = build_circuit_map(synthesis["bom_path"], synthesis["netlist_path"])
    topology = synthesis["metadata"]["topology_summary"]

    transistors = [c["reference"] for c in circuit_map["components"]
                   if c["reference"].upper().startswith("Q")]
    replacements, purchases = [], []
    for reference in transistors:
        report = recommend_replacements(reference=reference, circuit_map=circuit_map)
        purchase = _purchase(rank_eligible_candidates(
            reference=reference, quantity=ORDER_QUANTITY, currency=CURRENCY, recommendations_report=report))
        replacements.append(_replacement(report, purchase.get("part_number")))
        purchases.append(purchase)

    inspection = _inspection(detection)
    circuit = _circuit(circuit_map, topology)
    catalog, quotes = _catalog_info(), _quotes_info()
    buyable = [p for p in purchases if p["available"]]
    total = round(sum(p["total_price"] for p in buyable), 2)
    slowest = max((p["delivery_days"] for p in buyable), default=None)
    originals = sorted({r["original"] for r in replacements})

    return {
        "filename": filename,
        "inspection": inspection,
        "circuit": circuit,
        "replacements": {
            "headline": f"We found modern replacements for {sum(1 for r in replacements if r['best'])} "
                        f"of {_plural(len(replacements), 'transistor')}",
            "message": "Transistors are the electronic switches on your board. We searched our parts catalog for "
                       "modern parts that fit the same holes and can safely handle the voltage and current in "
                       "this circuit.",
            "why_only_transistors": [
                "Resistors, capacitors, diodes and coils are standard parts. Any shop sells them by value "
                "(for example a 10 kΩ resistor), so you simply buy the same value again.",
                "Chips must be the exact same model, because each one is built for one job.",
                f"The transistors ({', '.join(originals)}) are old models that are hard to buy today. "
                "They are the parts that need a modern substitute, so this step searches for those.",
            ],
            "sources": {
                "catalog": catalog,
                "text": f"Each part's limits (volts, current, leg order and so on) come from our catalog of "
                        f"{catalog['parts']} parts, version {catalog['version']}. The catalog was copied by hand from "
                        "the manufacturers' datasheets, which are linked for every part. A part is rejected when it "
                        "breaks any limit this spot needs. The limits are worked out from the circuit as explained "
                        "on each card.",
            },
            "items": replacements,
        },
        "purchasing": {
            "headline": f"Best place to buy each part ({ORDER_QUANTITY} pieces each)",
            "message": "We compared supplier prices, stock and delivery times, then picked the best balance "
                       "of low price, good performance and parts available right now.",
            "quantity": ORDER_QUANTITY,
            "currency": CURRENCY,
            "items": purchases,
            "total_price": total,
            "sources": {
                "quotes": quotes,
                "text": f"Prices, stock and delivery times come from a saved price list of {quotes['quotes']} "
                        f"quotes from {', '.join(quotes['suppliers'])}, dated {quotes['from']} to {quotes['to']}. "
                        "They are not fetched live from the supplier websites, so check the real price before you "
                        "order. The 'usual price' is a simple model fitted to that same price list.",
                "trend_note": "There is no real price history yet, so the price outlook comes from a simulated "
                              "6-week history. Treat it as a rough guess.",
            },
        },
        "summary": {
            "verdict": inspection["verdict"],
            "defect_count": len(inspection["defects"]),
            "part_count": sum(g["count"] for g in circuit["groups"]),
            "shopping_list": [{"reference": p["reference"], "part_number": p["part_number"], "supplier": p["supplier"],
                               "total_price": p["total_price"]} for p in buyable],
            "total_price": total,
            "delivery_days": slowest,
        },
        "technical": {
            "detector": {k: v for k, v in detector.info().items() if k in ("architecture", "device", "source")},
            "score_threshold": threshold,
            "raw_detections": detection["detections"],
            "inference_ms": detection["inference_ms"],
        },
    }
