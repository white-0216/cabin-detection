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

// ── Main update ──────────────────────────────────────
function updateUI(data, profile = 'full') {
    setText(document.getElementById("raw-data"), JSON.stringify(data, null, 2));
    setText(document.getElementById("sys-frame"), data.frame_id >= 0 ? data.frame_id : "--");
    // The frame counter changes continuously; most detection labels do not.
    const {frame_id, ...fields} = data;
    const key = JSON.stringify([profile, fields]);
    if (key === displayedStateKey) return false;
    displayedStateKey = key;
    setText(document.getElementById("sys-targets"), data.target_count ?? 0);
    setText(document.getElementById("sys-rear"), (data.rear_passenger_count ?? 0) + (data.rear_babyseat_count ?? 0));
    setText(document.getElementById("rear-passengers"), data.rear_passenger_count ?? 0);
    setText(document.getElementById("rear-babyseats"), data.rear_babyseat_count ?? 0);

    // ── Driver ──────────────────────────────────────
    const dp = !!data.driver_present;
    const db = normalizeBelt(data.driver_belt_status);
    setBadge(document.getElementById("driver-status-badge"), dp ? "occupied-driver" : "vacant", dp ? "OCCUPIED" : "VACANT");

    const dav = document.getElementById("driver-avatar");
    if (dp) {
        dav.className = "avatar-inner driver";
        setText(dav, "D");
    } else {
        dav.className = "avatar-inner";
        setText(dav, "--");
    }

    setText(document.getElementById("driver-gender"), dp ? formatGender(data.driver_gender) : "--");
    setText(document.getElementById("driver-age"), dp ? pt(data.driver_age) : "--");
    setText(document.getElementById("driver-height"), dp ? formatHeight(data.driver_height_mm) : "--");
    const driverBodytype = dp ? formatBodyType(data.driver_bodytype_label, data.driver_bodytype_conf, data.driver_bodytype_features) : "--";
    setText(document.getElementById("driver-bodytype"), driverBodytype);
    setText(document.getElementById("driver-bodytype-card"), driverBodytype);
    setText(document.getElementById("driver-bodytype-summary"), driverBodytype);
    document.getElementById("driver-bodytype-card").className = `mc-value ${dp ? "text-ok" : "text-muted"}`;
    setBodyTypeBadge(document.getElementById("driver-bodytype-badge"), dp, data.driver_bodytype_label, data.driver_bodytype_features);
    setText(document.getElementById("driver-confidence-value"), dp ? formatConf(data.driver_height_conf) : "--");

    const dPresentEl = document.getElementById("driver-present-text");
    setText(dPresentEl, dp ? "YES" : "NO");
    dPresentEl.className   = `mc-value ${dp ? "text-ok" : "text-muted"}`;

    const dBeltEl = document.getElementById("driver-belt-text");
    setText(dBeltEl, dp ? db.text : "N/A");
    dBeltEl.className   = `mc-value ${dp ? db.cls : "text-muted"}`;

    setIndicator(document.getElementById("driver-belt-indicator"), dp ? db.mode : "off", dp ? db.icon : "");
    setRing("driver-ring", dp ? (data.driver_height_conf ?? 0) : 0);
    setArc("driver-arc-path", dp ? (data.driver_height_conf ?? 0) : 0,
        { hi: "rgba(113,132,106,0.9)", mid: "rgba(113,132,106,0.62)", lo: "rgba(113,132,106,0.26)" });

    // ── Co-driver ────────────────────────────────────
    const cp  = !!data.codriver_present;
    const cbs = !!data.codriver_babyseat_present;
    const ca  = cp && !!data.codriver_abnormal;
    const cb  = normalizeBelt(data.codriver_belt_status);

    let codriverBadgeMode = "vacant", codriverBadgeText = "VACANT";
    let codriverAvatarMode = "";
    let codriverAvatarText = "--";

    if (cp) {
        codriverBadgeMode = "occupied-codriver";
        codriverBadgeText = "OCCUPIED";
        codriverAvatarMode = ca ? "codriver alert" : "codriver";
        codriverAvatarText = "P";
    } else if (cbs) {
        codriverBadgeMode = "babyseat";
        codriverBadgeText = "CHILD SEAT";
        codriverAvatarMode = "babyseat";
        codriverAvatarText = "BS";
    }

    setBadge(document.getElementById("codriver-status-badge"), codriverBadgeMode, codriverBadgeText);
    const cav = document.getElementById("codriver-avatar");
    cav.className = `avatar-inner ${codriverAvatarMode}`;
    setText(cav, codriverAvatarText);

    setText(document.getElementById("codriver-gender"), cp ? formatGender(data.codriver_gender) : "--");
    setText(document.getElementById("codriver-age"), cp ? pt(data.codriver_age) : "--");
    setText(document.getElementById("codriver-height"), cp ? formatHeight(data.codriver_height_mm) : "--");
    const codriverBodytype = cp ? formatBodyType(data.codriver_bodytype_label, data.codriver_bodytype_conf, data.codriver_bodytype_features) : "--";
    setText(document.getElementById("codriver-bodytype"), codriverBodytype);
    setText(document.getElementById("codriver-bodytype-card"), codriverBodytype);
    setText(document.getElementById("codriver-bodytype-summary"), codriverBodytype);
    document.getElementById("codriver-bodytype-card").className = `mc-value ${cp ? "text-warn" : "text-muted"}`;
    setBodyTypeBadge(document.getElementById("codriver-bodytype-badge"), cp, data.codriver_bodytype_label, data.codriver_bodytype_features);
    setText(document.getElementById("codriver-confidence-value"), cp ? formatConf(data.codriver_height_conf) : "--");

    const cBeltEl = document.getElementById("codriver-belt-text");
    setText(cBeltEl, cp ? cb.text : "N/A");
    cBeltEl.className   = `mc-value ${cp ? cb.cls : "text-muted"}`;

    const bsEl = document.getElementById("babyseat-text");
    if (cbs) {
        setText(bsEl, `已检测 · ${formatBabyseatDir(data.codriver_babyseat_dir)}`);
        bsEl.className = "mc-value text-warn";
        setIndicator(document.getElementById("babyseat-indicator"), "babyseat", "BS");
    } else {
        setText(bsEl, "NONE");
        bsEl.className = "mc-value text-muted";
        setIndicator(document.getElementById("babyseat-indicator"), "off", "");
    }

    const alertPill = document.getElementById("codriver-alert");
    const alertBar  = document.getElementById("abnormal-bar");
    if (ca) {
        alertPill.classList.add("show");
        alertBar.classList.add("show");
        setText(document.getElementById("abnormal-text"), `⚠  ${abnormalText(data.codriver_abnormal_type)}`);
    } else {
        alertPill.classList.remove("show");
        alertBar.classList.remove("show");
    }

    setRing("codriver-ring", cp ? (data.codriver_height_conf ?? 0) : 0);
    setArc("codriver-arc-path", cp ? (data.codriver_height_conf ?? 0) : 0,
        { hi: "rgba(180,132,69,0.9)", mid: "rgba(180,132,69,0.64)", lo: "rgba(180,132,69,0.28)" });
    return true;
}
