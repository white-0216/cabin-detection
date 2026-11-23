const defaultState = {
    frame_id: -1, target_count: 0,
    driver_present: false,
    driver_age: null, driver_gender: null,
    driver_belt_status: "unknown",
    driver_height_mm: null, driver_height_conf: 0, driver_height_src: null,
    driver_bodytype_label: "unknown", driver_bodytype_conf: 0, driver_bodytype_src: null, driver_bodytype_features: 0,
    codriver_present: false,
    codriver_age: null, codriver_gender: null,
    codriver_belt_status: "unknown",
    codriver_abnormal: false, codriver_abnormal_type: null,
    codriver_height_mm: null, codriver_height_conf: 0, codriver_height_src: null,
    codriver_bodytype_label: "unknown", codriver_bodytype_conf: 0, codriver_bodytype_src: null, codriver_bodytype_features: 0,
    codriver_babyseat_present: false, codriver_babyseat_dir: null,
    rear_passenger_count: 0, rear_babyseat_count: 0
};

let currentState = null;
let displayedStateKey = null;

// ── Helpers ──────────────────────────────────────────
// Setting unchanged textContent still replaces nodes and invalidates layout.
function setText(element, value) {
    const text = value == null ? '' : String(value);
    if (element.textContent !== text) element.textContent = text;
}

function pt(v, fb = "--") {
    if (v === null || v === undefined || v === "") return fb;
    return String(v).replace(/_/g, " ");
}

function formatGender(g) {
    const k = pt(g, "").toLowerCase();
    if (k === "male")   return "男 / MALE";
    if (k === "female") return "女 / FEMALE";
    return "--";
}

function formatHeight(mm) {
    return (Number.isFinite(mm) && mm > 0) ? `${Math.round(mm)} mm` : "--";
}

function formatConf(c) {
    return (Number.isFinite(c) && c > 0) ? `${Math.round(c * 100)}%` : "--";
}

function bodyTypeFeatureCount(features) {
    const n = Number(features);
    return Number.isFinite(n) && n > 0 ? Math.round(n) : 0;
}

function formatBodyType(label, conf, features = 0) {
    const k = pt(label, "unknown").toUpperCase();
    if (k === "P5" || k === "P50" || k === "P95") {
        const c = formatConf(conf);
        const cn = k === "P5" ? "5分位" : k === "P50" ? "50分位" : "95分位";
        return c === "--" ? `${cn} / ${k}` : `${cn} / ${k} · ${c}`;
    }
    if (k === "UNKNOWN") {
        const n = bodyTypeFeatureCount(features);
        return n > 0 ? `比例不匹配 / ${n}/6特征` : "关节点不足 / 0/6";
    }
    return "--";
}

function formatBodyTypeBadge(label, features = 0) {
    const k = pt(label, "unknown").toUpperCase();
    if (k === "P5" || k === "P50" || k === "P95") {
        const cn = k === "P5" ? "5分位" : k === "P50" ? "50分位" : "95分位";
        return `体型 ${k} / ${cn}`;
    }
    const n = bodyTypeFeatureCount(features);
    return n > 0 ? `体型 比例不匹配 ${n}/6` : "体型 关节点不足";
}

function setBodyTypeBadge(el, present, label, features) {
    if (!el) return;
    if (!present) {
        setText(el, "体型 --");
        el.className = "bodytype-badge off";
        return;
    }
    const k = pt(label, "unknown").toUpperCase();
    setText(el, formatBodyTypeBadge(label, features));
    el.className = `bodytype-badge ${k === "P5" || k === "P50" || k === "P95" ? "known" : "pending"}`;
}

function normalizeBelt(s) {
    const k = pt(s, "unknown").toLowerCase().replace(/ /g,"_");
    if (k === "fastened" || k === "belt" || k === "buckled")
        return { text: "已系 / FASTENED", cls: "text-ok", icon: "✓", mode: "ok" };
    if (k === "unfastened" || k === "no_belt" || k === "unbuckled")
        return { text: "未系 / UNFASTENED", cls: "text-warn", icon: "!", mode: "warn" };
    if (k === "waist_only" || k === "laponly")
        return { text: "腰带 / WAIST ONLY", cls: "text-warn", icon: "!", mode: "warn" };
    if (k === "rear_only")
        return { text: "后排 / REAR", cls: "text-muted", icon: "--", mode: "off" };
    return { text: "未知 / UNKNOWN", cls: "text-muted", icon: "--", mode: "off" };
}

function formatBabyseatDir(d) {
    const k = pt(d, "").toLowerCase();
    if (k === "forward" || k === "前向") return "前向 / FWD";
    if (k === "back" || k === "backward" || k === "rearward" || k === "后向") return "后向 / RWD";
    if (k === "error")                return "异常 / ERR";
    return "未知 / UNK";
}

function abnormalText(t) {
    const k = String(t ?? "").toLowerCase();
    if (k === "foot_on_dashboard")  return "脚踩仪表台 / FOOT ON DASHBOARD";
    if (k === "head_near_dashboard") return "头部前倾 / HEAD NEAR DASHBOARD";
    if (k === "foot_and_head")       return "复合异常 / FOOT + HEAD";
    return pt(t, "UNKNOWN");
}

// ── Arc confidence ───────────────────────────────────
// arc total length ≈ 94.2 (180° semicircle)
function setArc(pathId, conf, color) {
    const el = document.getElementById(pathId);
    if (!el) return;
    const total = 94.2;
    const c = (Number.isFinite(conf) && conf > 0) ? Math.min(conf, 1) : 0;
    const offset = total - c * total;
    el.style.strokeDashoffset = offset;
    el.setAttribute("stroke", c > 0.6 ? color.hi : c > 0.3 ? color.mid : color.lo);
}

// ── Ring progress ────────────────────────────────────
function setRing(ringId, conf) {
    const el = document.getElementById(ringId);
    if (!el) return;
    const total = 264; // 2π × 42
    const c = (Number.isFinite(conf) && conf > 0) ? Math.min(conf, 1) : 0;
    el.style.strokeDashoffset = total - c * total;
}

// ── Indicator badge ──────────────────────────────────
function setIndicator(el, mode, text) {
    if (!el) return;
    if (mode === "off") {
        el.className = "avatar-badge";
        setText(el, "");
    } else {
        el.className = `avatar-badge show ${mode}`;
        setText(el, text);
    }
}

// ── Badge ────────────────────────────────────────────
function setBadge(el, mode, text) {
    if (!el) return;
    setText(el, text);
    el.className = `status-badge ${mode}`;
}

// ── Observation helpers ─────────────────────────────
function getReading(observations, field) {
    const item = observations?.[field];
    return item && typeof item === "object" && typeof item.state === "string" ? item : null;
}

function presenceState(observations, seat, rawValue) {
    const item = getReading(observations, `${seat}.present`);
    return {
        value: item?.state === "reported" ? item.value === true : !!rawValue,
        unknown: item?.state === "unknown"
    };
}

function attributeText(observations, field, present, rawValue, formatter) {
    const item = getReading(observations, field);
    if (item?.state === "disabled") return "未启用";
    if (item?.state === "no_target") return "无乘员";
    if (item?.state === "unknown") return "待复核";
    if (item?.state === "reported") return formatter(item.value);
    return present ? formatter(rawValue) : "--";
}

function beltState(observations, seat, present, rawValue) {
    const item = getReading(observations, `${seat}.belt_status`);
    if (item?.state === "disabled") return {text:"未启用", cls:"text-muted", icon:"--", mode:"off"};
    if (item?.state === "no_target") return {text:"无乘员", cls:"text-muted", icon:"--", mode:"off"};
    if (item?.state === "unknown") return {text:"待复核", cls:"text-warn", icon:"?", mode:"pending"};
    if (item?.state === "reported") return normalizeBelt(item.value);
    return present ? normalizeBelt(rawValue) : {text:"无乘员", cls:"text-muted", icon:"--", mode:"off"};
}

function setBodyTypeObservationBadge(element, item, present, label, features) {
    if (item?.state === "disabled" || item?.state === "no_target" || item?.state === "unknown") {
        const text = item.state === "disabled" ? "体型未启用" : item.state === "no_target" ? "体型无目标" : "体型待复核";
        setText(element, text);
        element.className = `bodytype-badge ${item.state === "unknown" ? "pending" : "off"}`;
    } else {
        setBodyTypeBadge(element, present, label, features);
    }
}

function setSummaryRow(seat, state, detail, mode) {
    const row = document.getElementById(`summary-${seat}`);
    if (!row) return;
    row.className = `summary-row ${mode}`;
    setText(row.querySelector(".summary-state"), state);
    setText(row.querySelector(".summary-detail"), detail);
}

// ── Event display ────────────────────────────────────
let eventHistory = [], eventKeys = new Set();
const eventFieldNames = {
    target_count:"检测目标数", rear_passenger_count:"后排乘员", rear_babyseat_count:"后排儿童座椅",
    "driver.present":"主驾在位", "codriver.present":"副驾在位",
    "driver.belt_status":"主驾安全带", "codriver.belt_status":"副驾安全带",
    "codriver.danger":"副驾姿态", "codriver.babyseat_present":"副驾儿童座椅",
    "codriver.babyseat_dir":"儿童座椅朝向"
};

function eventValue(event) {
    const value = event.value;
    if (event.state === "unknown") return "待复核";
    if (event.state === "disabled") return "未启用";
    if (event.state === "no_target") return "无目标";
    if (event.field.endsWith(".present")) return value ? "有人" : "无人";
    if (event.field.endsWith(".belt_status")) return normalizeBelt(value).text.split(" / ")[0];
    if (event.field === "codriver.danger") return value === "no_alert" ? "无告警" : abnormalText(value).split(" / ")[0];
    if (event.field === "codriver.babyseat_present") return value ? "已检测" : "未检测";
    if (event.field === "codriver.babyseat_dir") return formatBabyseatDir(value).split(" / ")[0];
    return value == null ? "—" : String(value);
}

function eventKey(event) {
    return JSON.stringify([event.frame_id, event.time_s, event.field, event.kind, event.state, event.value, event.reason]);
}

function resetEventDisplay() {
    eventHistory = [];
    eventKeys = new Set();
    const list = document.getElementById("event-list");
    if (list) list.replaceChildren();
    const empty = document.getElementById("event-empty");
    if (empty) empty.hidden = false;
}

function updateEventDisplay(events) {
    if (!Array.isArray(events)) return;
    for (const event of events) {
        const key = eventKey(event);
        if (eventKeys.has(key)) continue;
        eventKeys.add(key);
        eventHistory.push(event);
    }
    eventHistory = eventHistory.slice(-30);
    eventKeys = new Set(eventHistory.map(eventKey));
    const list = document.getElementById("event-list");
    if (!list) return;
    list.replaceChildren();
    for (const event of eventHistory.slice(-8).reverse()) {
        const item = document.createElement("li");
        item.className = `event-item ${event.state === "unknown" ? "review" : ""}`;
        const time = document.createElement("time");
        setText(time, `${Number(event.time_s || 0).toFixed(1)} 秒`);
        const text = document.createElement("span");
        setText(text, `${eventFieldNames[event.field] || event.field}：${eventValue(event)}`);
        item.append(time, text);
        list.append(item);
    }
    const empty = document.getElementById("event-empty");
    if (empty) empty.hidden = eventHistory.length > 0;
}

// ── Main update ──────────────────────────────────────
function updateUI(data, profile = "full", observations = {}) {
    setText(document.getElementById("raw-data"), JSON.stringify({ui_state:data, observations}, null, 2));
    setText(document.getElementById("sys-frame"), data.frame_id >= 0 ? data.frame_id + 1 : "--");
    const {frame_id, ...fields} = data;
    const key = JSON.stringify([profile, fields, observations]);
    if (key === displayedStateKey) return false;
    displayedStateKey = key;

    const targetReading = getReading(observations, "target_count");
    const rearPassengerReading = getReading(observations, "rear_passenger_count");
    const rearBabyseatReading = getReading(observations, "rear_babyseat_count");
    const rearPassengers = !rearPassengerReading ? data.rear_passenger_count : rearPassengerReading.state === "reported" ? rearPassengerReading.value : null;
    const rearBabyseats = !rearBabyseatReading ? data.rear_babyseat_count : rearBabyseatReading.state === "reported" ? rearBabyseatReading.value : null;
    setText(document.getElementById("sys-targets"), targetReading && targetReading.state !== "reported" ? "—" : targetReading?.value ?? data.target_count ?? 0);
    setText(document.getElementById("sys-rear"), rearPassengers ?? "—");
    setText(document.getElementById("rear-passengers"), rearPassengers ?? "—");
    setText(document.getElementById("rear-babyseats"), rearBabyseats ?? "—");

    // ── Driver ──────────────────────────────────────
    const driverPresence = presenceState(observations, "driver", data.driver_present);
    const dp = driverPresence.value;
    const db = beltState(observations, "driver", dp, data.driver_belt_status);
    setBadge(document.getElementById("driver-status-badge"), driverPresence.unknown ? "pending" : dp ? "occupied-driver" : "vacant",
        driverPresence.unknown ? "待复核" : dp ? "有人" : "无人");

    const dav = document.getElementById("driver-avatar");
    dav.className = `avatar-inner ${dp ? "driver" : ""}`;
    setText(dav, driverPresence.unknown ? "?" : dp ? "D" : "--");
    setText(document.getElementById("driver-gender"), attributeText(observations, "driver.gender", dp, data.driver_gender, formatGender));
    setText(document.getElementById("driver-age"), attributeText(observations, "driver.age", dp, data.driver_age, value => pt(value)));
    setText(document.getElementById("driver-height"), attributeText(observations, "driver.height_mm", dp, data.driver_height_mm, formatHeight));
    const driverBodytype = attributeText(observations, "driver.bodytype_label", dp, data.driver_bodytype_label,
        value => formatBodyType(value, data.driver_bodytype_conf, data.driver_bodytype_features));
    for (const id of ["driver-bodytype", "driver-bodytype-card", "driver-bodytype-summary"]) setText(document.getElementById(id), driverBodytype);
    document.getElementById("driver-bodytype-card").className = `mc-value ${dp ? "text-ok" : "text-muted"}`;
    setBodyTypeObservationBadge(document.getElementById("driver-bodytype-badge"), getReading(observations, "driver.bodytype_label"), dp,
        data.driver_bodytype_label, data.driver_bodytype_features);
    const driverHeightKnown = getReading(observations, "driver.height_mm")?.state === "reported" ||
        (!getReading(observations, "driver.height_mm") && dp && Number.isFinite(data.driver_height_mm));
    setText(document.getElementById("driver-confidence-value"), driverHeightKnown ? formatConf(data.driver_height_conf) : "--");

    const dPresentEl = document.getElementById("driver-present-text");
    setText(dPresentEl, driverPresence.unknown ? "待复核" : dp ? "有人" : "无人");
    dPresentEl.className = `mc-value ${driverPresence.unknown ? "text-warn" : dp ? "text-ok" : "text-muted"}`;
    const dBeltEl = document.getElementById("driver-belt-text");
    setText(dBeltEl, db.text);
    dBeltEl.className = `mc-value ${db.cls}`;
    setText(document.getElementById("live-belt"), driverPresence.unknown ? "待复核" : db.text);
    setIndicator(document.getElementById("driver-belt-indicator"), db.mode, db.icon);
    setRing("driver-ring", driverHeightKnown ? data.driver_height_conf ?? 0 : 0);
    setArc("driver-arc-path", driverHeightKnown ? data.driver_height_conf ?? 0 : 0,
        { hi: "rgba(113,132,106,0.9)", mid: "rgba(113,132,106,0.62)", lo: "rgba(113,132,106,0.26)" });
    setSummaryRow("driver", driverPresence.unknown ? "待复核" : dp ? "有人" : "无人",
        driverPresence.unknown ? "当前在位状态缺少可靠依据" : dp ? `安全带：${db.text}` : "当前分区未发布乘员",
        driverPresence.unknown ? "review" : dp ? "occupied" : "vacant");

    // ── Co-driver ────────────────────────────────────
    const codriverPresence = presenceState(observations, "codriver", data.codriver_present);
    const cp = codriverPresence.value;
    const cb = beltState(observations, "codriver", cp, data.codriver_belt_status);
    const babyseatReading = getReading(observations, "codriver.babyseat_present");
    const babyseatUnknown = babyseatReading?.state === "unknown";
    const cbs = babyseatReading?.state === "reported" ? babyseatReading.value === true : !!data.codriver_babyseat_present;
    const dangerReading = getReading(observations, "codriver.danger");
    const dangerUnknown = dangerReading?.state === "unknown";
    const dangerValue = dangerReading?.state === "reported" ? dangerReading.value : data.codriver_abnormal_type;
    const ca = dangerReading ? dangerReading.state === "reported" && dangerValue !== "no_alert" : cp && !!data.codriver_abnormal;

    let codriverBadgeMode = "vacant", codriverBadgeText = "无人";
    let codriverAvatarMode = "", codriverAvatarText = "--";
    if (codriverPresence.unknown || babyseatUnknown) {
        codriverBadgeMode = "pending";
        codriverBadgeText = "待复核";
        codriverAvatarText = "?";
    } else if (cp) {
        codriverBadgeMode = "occupied-codriver";
        codriverBadgeText = cbs ? "有人 · 有儿童座椅" : "有人";
        codriverAvatarMode = ca ? "codriver alert" : "codriver";
        codriverAvatarText = "P";
    } else if (cbs) {
        codriverBadgeMode = "babyseat";
        codriverBadgeText = "有儿童座椅";
        codriverAvatarMode = "babyseat";
        codriverAvatarText = "BS";
    }
    setBadge(document.getElementById("codriver-status-badge"), codriverBadgeMode, codriverBadgeText);
    const cav = document.getElementById("codriver-avatar");
    cav.className = `avatar-inner ${codriverAvatarMode}`;
    setText(cav, codriverAvatarText);

    setText(document.getElementById("codriver-gender"), attributeText(observations, "codriver.gender", cp, data.codriver_gender, formatGender));
    setText(document.getElementById("codriver-age"), attributeText(observations, "codriver.age", cp, data.codriver_age, value => pt(value)));
    setText(document.getElementById("codriver-height"), attributeText(observations, "codriver.height_mm", cp, data.codriver_height_mm, formatHeight));
    const codriverBodytype = attributeText(observations, "codriver.bodytype_label", cp, data.codriver_bodytype_label,
        value => formatBodyType(value, data.codriver_bodytype_conf, data.codriver_bodytype_features));
    for (const id of ["codriver-bodytype", "codriver-bodytype-card", "codriver-bodytype-summary"]) setText(document.getElementById(id), codriverBodytype);
    document.getElementById("codriver-bodytype-card").className = `mc-value ${cp ? "text-warn" : "text-muted"}`;
    setBodyTypeObservationBadge(document.getElementById("codriver-bodytype-badge"), getReading(observations, "codriver.bodytype_label"), cp,
        data.codriver_bodytype_label, data.codriver_bodytype_features);
    const codriverHeightKnown = getReading(observations, "codriver.height_mm")?.state === "reported" ||
        (!getReading(observations, "codriver.height_mm") && cp && Number.isFinite(data.codriver_height_mm));
    setText(document.getElementById("codriver-confidence-value"), codriverHeightKnown ? formatConf(data.codriver_height_conf) : "--");

    const cBeltEl = document.getElementById("codriver-belt-text");
    setText(cBeltEl, cb.text);
    cBeltEl.className = `mc-value ${cb.cls}`;
    const bsEl = document.getElementById("babyseat-text");
    const directionReading = getReading(observations, "codriver.babyseat_dir");
    if (babyseatUnknown) {
        setText(bsEl, "待复核");
        bsEl.className = "mc-value text-warn";
        setIndicator(document.getElementById("babyseat-indicator"), "pending", "?");
    } else if (cbs) {
        const direction = directionReading?.state === "disabled" ? "朝向未启用" :
            directionReading?.state === "unknown" ? "朝向待复核" : formatBabyseatDir(data.codriver_babyseat_dir);
        setText(bsEl, `已检测 · ${direction}`);
        bsEl.className = "mc-value text-warn";
        setIndicator(document.getElementById("babyseat-indicator"), "babyseat", "BS");
    } else {
        setText(bsEl, "未检测");
        bsEl.className = "mc-value text-muted";
        setIndicator(document.getElementById("babyseat-indicator"), "off", "");
    }

    const alertPill = document.getElementById("codriver-alert");
    const alertBar = document.getElementById("abnormal-bar");
    alertPill.className = "alert-pill-inline";
    alertBar.className = "alert-bar";
    if (ca) {
        alertPill.classList.add("show");
        alertBar.classList.add("show");
        setText(alertPill, "异常");
        setText(document.getElementById("abnormal-text"), abnormalText(dangerValue));
    } else if (dangerUnknown) {
        alertPill.classList.add("show", "review");
        alertBar.classList.add("show", "review");
        setText(alertPill, "待复核");
        setText(document.getElementById("abnormal-text"), "副驾姿态判断依据不足，请查看原始画面");
    }

    const codriverSummaryState = codriverPresence.unknown || babyseatUnknown ? "待复核" : cp ? "有人" : cbs ? "有儿童座椅" : "无人";
    const codriverSummaryDetail = ca ? `异常：${abnormalText(dangerValue).split(" / ")[0]}` : dangerUnknown ? "姿态判断依据不足" :
        cp ? `安全带：${cb.text}${cbs ? " · 有儿童座椅" : ""}` : cbs ? "仅发布儿童座椅目标" : "当前分区未发布乘员";
    setSummaryRow("codriver", codriverSummaryState, codriverSummaryDetail,
        ca ? "alert" : codriverPresence.unknown || babyseatUnknown || dangerUnknown ? "review" : cp || cbs ? "occupied" : "vacant");
    setSummaryRow("rear", `乘员 ${rearPassengers ?? "—"}`, `儿童座椅 ${rearBabyseats ?? "—"}`,
        rearPassengers == null || rearBabyseats == null ? "review" : rearPassengers > 0 || rearBabyseats > 0 ? "occupied" : "vacant");

    setRing("codriver-ring", codriverHeightKnown ? data.codriver_height_conf ?? 0 : 0);
    setArc("codriver-arc-path", codriverHeightKnown ? data.codriver_height_conf ?? 0 : 0,
        { hi: "rgba(180,132,69,0.9)", mid: "rgba(180,132,69,0.64)", lo: "rgba(180,132,69,0.28)" });
    return true;
}
