"""Frame observations shared by the local API and the offline video runner."""


def reading(value=None, state="reported", reason=None):
    result = {"state": state, "value": value}
    if reason:
        result["reason"] = reason
    return result


def observe(ui, profile, *, synthetic_occlusion=False):
    """Keep missing inputs distinct from an explicit negative detector output."""
    result = {}
    for field in ("target_count", "rear_passenger_count", "rear_babyseat_count"):
        count = ui.get(field)
        result[field] = (reading(count) if type(count) is int and count >= 0
                         else reading(state="unknown", reason="missing"))
    for seat in ("driver", "codriver"):
        present = ui.get(seat + "_present")
        result[seat + ".present"] = (reading(present) if type(present) is bool
                                     else reading(state="unknown", reason="missing"))
        for name in ("belt_status", "age", "gender", "height_mm", "bodytype_label"):
            value = ui.get(seat + "_" + name)
            if profile == "pose" and name != "belt_status":
                item = reading(state="disabled", reason="profile")
            elif present is False:
                item = reading(state="no_target")
            elif synthetic_occlusion and seat == "codriver":
                item = reading(state="unknown", reason="simulated_occlusion")
            elif present is not True or value in ("unknown", "", None):
                item = reading(state="unknown", reason="unavailable")
            else:
                item = reading(value)
            result[seat + "." + name] = item
    if ui.get("codriver_present") is False:
        danger = reading(state="no_target")
    elif synthetic_occlusion:
        danger = reading(state="unknown", reason="simulated_occlusion")
    elif ui.get("codriver_present") is not True or type(ui.get("codriver_abnormal")) is not bool:
        danger = reading(state="unknown", reason="unavailable")
    elif ui["codriver_abnormal"]:
        danger = reading(ui.get("codriver_abnormal_type") or "unspecified_alert")
    else:
        danger = reading("no_alert", reason="visibility_unreported")
    result["codriver.danger"] = danger
    babyseat = ui.get("codriver_babyseat_present")
    result["codriver.babyseat_present"] = (reading(babyseat) if type(babyseat) is bool
                                           else reading(state="unknown", reason="missing"))
    direction = ui.get("codriver_babyseat_dir")
    if profile == "pose":
        direction_result = reading(state="disabled", reason="profile")
    elif babyseat is False:
        direction_result = reading(state="no_target")
    elif babyseat is True and direction and direction != "unknown":
        direction_result = reading(direction)
    else:
        direction_result = reading(state="unknown", reason="unavailable")
    result["codriver.babyseat_dir"] = direction_result
    return result


def changes(previous, current, *, frame_id, time_s, time_basis, source, profile, synthetic):
    """Only export functional state to the event feed, omit body measurements and demographics."""
    events = []
    for field, value in current.items():
        if field.endswith((".age", ".gender", ".height_mm", ".bodytype_label")):
            continue
        if previous is not None and previous.get(field) == value:
            continue
        events.append({"schema_version": 1, "kind": "initial" if previous is None else "change",
                       "frame_id": frame_id, "time_s": time_s, "time_basis": time_basis,
                       "source": source, "profile": profile, "synthetic": synthetic,
                       "field": field, **value})
    return events
