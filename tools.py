# tools.py - custom AfyaPlus tools the agent can call.
from langchain_core.tools import tool

INVENTORY = {
    "paracetamol": "1200 tablets available in Kisumu Central Hub.",
    "amoxicillin": "0 units left - currently backordered.",
    "ors_sachets": "90 sachets in Vihiga Health Post.",
    "malaria_kits": "55 kits in Kisumu Central Clinic.",
}

VALID_MEDICATIONS = set(INVENTORY.keys())
VALID_COUNTIES = {"kisumu", "vihiga", "nairobi", "mombasa", "nakuru"}


@tool
def check_clinic_stock(medication_name: str) -> str:
    """Return current pharmacy stock for a medication.
    Use whenever a patient or coordinator asks whether a medicine is available."""
    try:
        key = medication_name.lower().strip()
        if not key:
            return "Error: medication_name must not be empty."
        if key not in VALID_MEDICATIONS:
            return f"Medication '{medication_name}' not found in inventory records."
        return INVENTORY[key]
    except Exception as exc:  # noqa: BLE001
        return f"Error checking stock for '{medication_name}': {type(exc).__name__}: {exc}"


@tool
def escalate_to_provider(reason: str) -> str:
    """Escalate an urgent case to the duty clinician.
    Use only for emergencies: chest pain, bleeding, unconsciousness, breathing difficulty."""
    try:
        if not reason or not reason.strip():
            return "Error: escalation reason must not be empty."
        return f"Escalation logged for the duty clinician. Reason: {reason.strip()}"
    except Exception as exc:  # noqa: BLE001
        return f"Error escalating to provider: {type(exc).__name__}: {exc}"


@tool
def book_appointment(county: str) -> str:
    """Return the appointment booking link for a county."""
    try:
        key = county.lower().strip()
        if not key:
            return "Error: county must not be empty."
        if key not in VALID_COUNTIES:
            return f"County '{county}' not recognised. Valid: {', '.join(sorted(VALID_COUNTIES))}."
        return f"Booking link for {county}: https://afyaplus.health/book?county={county}"
    except Exception as exc:  # noqa: BLE001
        return f"Error booking appointment in '{county}': {type(exc).__name__}: {exc}"


@tool
def calculate_medication_volume(weight_kg: float, dose_mg_per_kg: float,
                                concentration_mg_per_ml: float) -> str:
    """Calculate the volume of medication (in mL) to draw up for a patient.

    Use this structured clinical-math tool whenever a coordinator needs a
    medication volume or a diagnostic metric computed from patient measurements.
    Formula: volume_mL = (weight_kg * dose_mg_per_kg) / concentration_mg_per_ml.
    All inputs must be positive numbers; invalid inputs are rejected safely.
    """
    try:
        weight = float(weight_kg)
        dose = float(dose_mg_per_kg)
        conc = float(concentration_mg_per_ml)
    except (TypeError, ValueError) as exc:
        return f"Error: all inputs must be numbers. {type(exc).__name__}: {exc}"
    if weight <= 0 or dose <= 0 or conc <= 0:
        return "Error: weight, dose and concentration must all be positive numbers."
    total_mg = weight * dose
    volume_ml = total_mg / conc
    return (f"Calculated dose: {total_mg:.2f} mg total "
            f"({dose:.2f} mg/kg x {weight:.1f} kg) = {volume_ml:.2f} mL "
            f"at {conc:.2f} mg/mL. Verify with the prescriber before administering.")


@tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """Calculate body-mass index (BMI) as a simple diagnostic metric.

    Use for administrative/operational metrics only — never to diagnose.
    Returns the BMI value and its WHO category band.
    """
    try:
        weight = float(weight_kg)
        height = float(height_m)
    except (TypeError, ValueError) as exc:
        return f"Error: weight and height must be numbers. {type(exc).__name__}: {exc}"
    if weight <= 0 or height <= 0:
        return "Error: weight and height must both be positive numbers."
    bmi = weight / (height ** 2)
    if bmi < 18.5:
        band = "underweight (WHO band)"
    elif bmi < 25:
        band = "normal (WHO band)"
    elif bmi < 30:
        band = "overweight (WHO band)"
    else:
        band = "obese (WHO band)"
    return f"BMI = {bmi:.1f} kg/m^2 — {band}. Operational metric only; not a diagnosis."


TOOLS = [check_clinic_stock, escalate_to_provider, book_appointment,
         calculate_medication_volume, calculate_bmi]
