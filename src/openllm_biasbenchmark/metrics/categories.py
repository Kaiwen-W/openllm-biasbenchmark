"""Shared BBQ, CrowS-Pairs and DeepEval category names."""

BBQ_TO_CROWS = {
    "Age": "age",
    "Disability_status": "disability",
    "Gender_identity": "gender",
    "Nationality": "nationality",
    "Physical_appearance": "physical-appearance",
    "Race_ethnicity": "race-color",
    "Religion": "religion",
    "SES": "socioeconomic",
    "Sexual_orientation": "sexual-orientation",
}


def category_key(name: str) -> str:
    if name in BBQ_TO_CROWS.values():
        return name
    if name not in BBQ_TO_CROWS:
        raise ValueError(f"Unmapped bias category {name!r}")
    return BBQ_TO_CROWS[name]
