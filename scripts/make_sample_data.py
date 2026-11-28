"""
make_sample_data.py — creates the demo data so ProcessIQ works out of the box.

Run once:  python scripts/make_sample_data.py
It writes:
  data/machines.csv     - 3 injection-molding presses
  data/prices.csv       - 24 hourly electricity prices (off-peak / mid-peak / peak)
  data/sensor_data.csv  - 24 h of 1-minute temperature + vibration readings;
                          Press 3 starts overheating at 02:14 (the demo fault)
  docs/*.pdf            - a sample maintenance manual and SOP (FICTIONAL equipment)

All equipment, alarm codes and procedures here are invented for the demo.
Swap in real manuals/data later by dropping files into docs/ and data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parent.parent
DATA, DOCS = ROOT / "data", ROOT / "docs"
DATA.mkdir(exist_ok=True)
DOCS.mkdir(exist_ok=True)

# ---------------- machines.csv ----------------
machines = pd.DataFrame({
    "machine_id": ["M1", "M2", "M3"],
    "name": ["Press 1 (PX-200)", "Press 2 (PX-200)", "Press 3 (PX-300)"],
    "power_kw": [45, 50, 60],             # electricity drawn while running
    "units_per_hour": [25, 28, 35],       # parts produced per running hour
    "max_hours": [18, 18, 18],            # crew/maintenance limit per day
})
machines.to_csv(DATA / "machines.csv", index=False)

# ---------------- prices.csv (time-of-use electricity rates) ----------------
rows = []
for h in range(24):
    if 12 <= h < 19:
        tier, price = "peak", 0.24
    elif 8 <= h < 12 or 19 <= h < 22:
        tier, price = "mid-peak", 0.14
    else:
        tier, price = "off-peak", 0.08
    rows.append({"hour": h, "tier": tier, "price_per_kwh": price})
pd.DataFrame(rows).to_csv(DATA / "prices.csv", index=False)

# ---------------- sensor_data.csv ----------------
rng = np.random.default_rng(42)           # fixed seed -> same data every run
times = pd.date_range("2026-11-28 00:00", periods=24 * 60, freq="min")
frames = []
for mid, base_temp, base_vib in [("M1", 68.0, 2.1), ("M2", 70.0, 2.3), ("M3", 72.0, 2.4)]:
    temp = base_temp + rng.normal(0, 0.6, len(times))
    vib = base_vib + rng.normal(0, 0.12, len(times))
    if mid == "M3":
        start = 2 * 60 + 14                          # 02:14
        minutes_after = np.arange(len(times)) - start
        ramp = np.clip(minutes_after, 0, None)        # 0 before 02:14, then 1, 2, 3...
        temp += np.minimum(ramp * 0.06, 14)           # +0.06 °C per minute, capped
        vib += np.minimum(ramp * 0.01, 2.5)
    frames.append(pd.DataFrame({"timestamp": times, "machine_id": mid,
                                "temperature_c": temp.round(2),
                                "vibration_mm_s": vib.round(3)}))
pd.concat(frames).to_csv(DATA / "sensor_data.csv", index=False)

# ---------------- PDFs ----------------
styles = getSampleStyleSheet()
H1, H2, P = styles["Title"], styles["Heading2"], styles["BodyText"]
NOTE = "<i>SAMPLE DOCUMENT generated for the ProcessIQ demo. Equipment, alarm codes and " \
       "procedures are fictional.</i>"


def para(text):
    return Paragraph(text, P)


def build(path, story):
    SimpleDocTemplate(str(path), pagesize=letter, title=path.stem).build(story)


alarms = [
    ("E-12", "Hydraulic pressure low",
     "Pressure below 120 bar during injection. Short shots, slow clamp.",
     "Hydraulic oil level low; worn pump; leaking hose fitting.",
     ["Check oil level in the sight glass; top up with ISO VG 46 oil.",
      "Inspect hoses and fittings at the pump outlet for leaks.",
      "If pressure stays low, measure pump output; replace pump if below 85% of rated flow."],
     "1.5 hours (oil/fitting) to 6 hours (pump replacement)"),
    ("E-23", "Barrel heater band failure",
     "One heating zone will not reach setpoint; cold slugs in parts.",
     "Burned-out heater band; loose thermocouple; failed solid-state relay.",
     ["Lock out power (see Section 6).",
      "Measure heater band resistance; replace if open circuit.",
      "Re-seat the zone thermocouple and verify reading against a handheld probe."],
     "2 hours"),
    ("E-31", "Mold clamp position sensor fault",
     "Clamp will not close fully, or HMI shows clamp position jumping.",
     "Dirty or misaligned linear position sensor; damaged cable.",
     ["Clean the sensor rod and check alignment bracket.",
      "Inspect cable for pinch damage near the moving platen.",
      "Recalibrate clamp open/close positions from the HMI setup menu."],
     "1 hour"),
    ("E-47", "Main drive motor / bearing over-temperature",
     "Motor housing temperature rising steadily (more than 8 °C above normal), "
     "vibration increasing, possible grinding noise. Machine trips at 90 °C.",
     "Most common: COOLANT PUMP FAILURE so the motor jacket is not cooled. "
     "Also: dry or contaminated main bearing grease; blocked coolant filter.",
     ["Stop production and lock out the machine (Section 6). Do not restart a tripped E-47.",
      "Check coolant flow indicator on the motor jacket. No flow = coolant pump failure.",
      "Replace the coolant pump (part CP-300) and clean the coolant filter.",
      "Re-grease the main bearing with 15 g of high-temperature lithium grease.",
      "Run unloaded for 20 minutes; confirm temperature returns to within 3 °C of normal "
      "and vibration is below 3.0 mm/s before resuming production."],
     "4 hours"),
    ("E-52", "Coolant flow low",
     "Warning only. Coolant flow below 8 L/min.",
     "Clogged coolant filter; low coolant level; failing pump (early sign of E-47).",
     ["Clean or replace the coolant filter.",
      "Top up coolant. If flow is still low, schedule a pump inspection within 24 hours."],
     "30 minutes"),
    ("E-60", "Emergency stop circuit open",
     "Machine will not start; HMI shows E-STOP.",
     "E-stop button pressed; safety gate open; faulty safety relay.",
     ["Release all E-stop buttons and close safety gates.",
      "Press RESET on the HMI. If the fault remains, have an electrician test the safety relay."],
     "15 minutes to 2 hours"),
]

story = [Paragraph("PX-Series Injection Molding Press", H1),
         Paragraph("Maintenance &amp; Troubleshooting Manual (Models PX-200 / PX-300)", H2),
         para(NOTE), Spacer(1, 12),
         Paragraph("Section 1 - Safety", H2),
         para("Only trained maintenance technicians may open guards or perform repairs. "
              "Always follow lockout/tagout (Section 6) before any work inside the machine. "
              "Hot surfaces: barrel and motor housing can exceed 80 °C."),
         PageBreak(),
         Paragraph("Section 2 - Specifications", H2),
         Table([["Model", "Drive power", "Normal motor temp", "Normal vibration", "Output"],
                ["PX-200", "45-50 kW", "66-72 °C", "below 2.8 mm/s", "25-28 parts/h"],
                ["PX-300", "60 kW", "70-74 °C", "below 3.0 mm/s", "35 parts/h"]]),
         Spacer(1, 8),
         para("The main drive motor is cooled by a water jacket fed by the coolant pump "
              "(part CP-300). Loss of coolant flow causes motor and bearing temperatures to "
              "rise within minutes."),
         PageBreak(),
         Paragraph("Section 3 - Alarm Code Quick Reference", H2),
         Table([["Code", "Meaning", "Typical repair time"]] +
               [[a[0], a[1], a[5]] for a in alarms]),
         PageBreak()]

for code, name, symptoms, causes, steps, repair in alarms:
    story += [Paragraph(f"Section 4 - Alarm {code}: {name}", H2),
              para(f"<b>Symptoms:</b> {symptoms}"),
              para(f"<b>Likely causes:</b> {causes}"),
              para("<b>Corrective action:</b>")]
    story += [para(f"{i}. {s}") for i, s in enumerate(steps, 1)]
    story += [para(f"<b>Estimated repair time:</b> {repair}."), PageBreak()]

story += [Paragraph("Section 5 - Preventive Maintenance Schedule", H2),
          Table([["Task", "Interval"],
                 ["Check hydraulic oil level", "Daily"],
                 ["Check coolant flow indicator", "Daily"],
                 ["Clean coolant filter", "Weekly"],
                 ["Grease main bearing (15 g)", "Every 500 running hours"],
                 ["Replace hydraulic oil filter", "Every 2,000 running hours"],
                 ["Inspect coolant pump CP-300", "Every 3 months"]]),
          PageBreak(),
          Paragraph("Section 6 - Lockout / Tagout", H2),
          para("1. Notify the shift lead and stop production."),
          para("2. Switch the main disconnect to OFF and apply your personal lock and tag."),
          para("3. Bleed hydraulic pressure to 0 bar using the dump valve."),
          para("4. Verify zero energy: attempt to start from the HMI (nothing should move)."),
          para("5. Only the person who applied the lock may remove it after work is complete.")]
build(DOCS / "PX-Series_Maintenance_Manual.pdf", story)

sop = [Paragraph("SOP-014: Press Startup, Shutdown and Shift Handoff", H1),
       para(NOTE), Spacer(1, 12),
       Paragraph("1. Startup", H2),
       para("1. Confirm the previous shift's handoff notes and any open alarms."),
       para("2. Check hydraulic oil level and coolant flow indicator (must read at least 8 L/min)."),
       para("3. Preheat barrel zones for 30 minutes before the first shot."),
       para("4. Run 5 test parts and inspect for short shots or flash before full production."),
       PageBreak(),
       Paragraph("2. Shutdown", H2),
       para("1. Purge the barrel and lower heater setpoints to standby (150 °C)."),
       para("2. Close the mold to within 5 mm to protect mold faces."),
       para("3. Record total parts produced and any alarms in the shift log."),
       PageBreak(),
       Paragraph("3. Shift Handoff", H2),
       para("Every handoff note must list: parts produced vs. target, open alarms, "
            "machines down and expected return time, and any abnormal temperature or "
            "vibration trends. Rising motor temperature on any press must be reported to "
            "maintenance immediately, even if no alarm is active.")]
build(DOCS / "SOP-014_Startup_Shutdown_Handoff.pdf", sop)

print("Sample data written to", DATA, "and", DOCS)
