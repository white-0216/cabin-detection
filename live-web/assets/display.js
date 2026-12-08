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
    let added = false;
    for (const event of events) {
        const key = eventKey(event);
        if (eventKeys.has(key)) continue;
        eventKeys.add(key);
        eventHistory.push(event);
        added = true;
    }
    if (!added) return;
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


// Presentation only: never infer new detections or task lifecycle states.
function setChecks(seat, rows) {
    const list = document.getElementById(`checks-${seat}`);
    list.replaceChildren();
    for (const [label, value, tone = ""] of rows) {
        const row = document.createElement("div");
        const term = document.createElement("dt"), result = document.createElement("dd");
        setText(term, label); setText(result, value);
        result.className = tone;
        row.append(term, result); list.append(row);
    }
}

function showWaitingReadings(profile) {
    for (const seat of ["driver", "codriver", "rear"]) {
        setSummaryRow(seat, "等待检测", "尚未收到本次检测帧", "vacant");
        setChecks(seat, (seat === "driver" ? ["安全带"] : seat === "codriver" ? ["安全带", "姿态", "儿童座椅"] : ["乘员目标", "儿童座椅目标"])
            .map(label => [label, "等待检测"]));
    }
    for (const id of ["sys-targets", "sys-rear", "rear-passengers", "rear-babyseats", "live-belt"]) setText(document.getElementById(id), "—");
    for (const seat of ["driver", "codriver"]) {
        setBadge(document.getElementById(`${seat}-status-badge`), "vacant", "等待检测");
        setText(document.getElementById(`${seat}-belt-text`), "等待检测");
        for (const suffix of ["gender", "age", "height", "confidence-value", "bodytype", "bodytype-card", "bodytype-summary"])
            setText(document.getElementById(`${seat}-${suffix}`), profile === "pose" ? "未启用" : "等待检测");
        setText(document.getElementById(`${seat}-bodytype-badge`), profile === "pose" ? "体型未启用" : "体型等待检测");
    }
    setText(document.getElementById("driver-present-text"), "等待检测");
    setText(document.getElementById("babyseat-text"), "等待检测");
}


// Demo focus is presentation state only. It does not call /api/control or toggle models.
let demoFocus = 'overview';
let demoReadings = null;
const demoFeatures = {
    occupants: {title:'乘员检测', description:'观察人体检测框和检测目标数变化。', shooting:'一人入座，保持数秒，再增加一人。', limit:'检测目标数可能包括儿童座椅或误检，不等于总人数；人体框由后端画在画面中。'},
    pose: {title:'人体姿态', description:'观察画面中的 17 点人体骨架随动作变化。', shooting:'正坐 → 抬手 → 转身；每个动作保持数秒。', limit:'接口没有逐点坐标或关键点可见性；不能据此确认 17 点均被检出，也不能独立开关骨架。'},
    belt: {title:'安全带检测', description:'主驾与副驾分别展示已系、未系、仅系腰带或待复核。', shooting:'在静止车辆或安全演示环境中，依次展示三种系带状态，各保持数秒。', limit:'这里只展示模型发布结果，不能代替实际安全检查。'},
    babyseat: {title:'儿童座椅', description:'分开展示座椅检出结果与前向、后向判断。', shooting:'同一座椅分别以两种安装方向拍摄，可使用空座椅。', limit:'当前朝向结果对应副驾区域，后排只有座椅目标计数；检出座椅不等于有儿童。', full:true},
    face: {title:'人脸、年龄和性别', description:'将前排年龄段和性别估计提升到主要读数区。', shooting:'人脸清晰朝向镜头，保持数秒；不需要身份识别。', limit:'接口未提供人脸位置坐标，位置只能查看输出画面是否已绘制人脸框；属性为模型估计，不是身份或精确年龄。', full:true},
    danger: {title:'危险姿态', description:'分别观察副驾前倾提示与抬腿风险提示。', shooting:'固定机位安全演示：正坐 → 前倾 → 恢复 → 抬腿 → 恢复；不要在行驶中演示。', limit:'由关键点几何规则触发，并非头距仪表台 20 cm 的实测；未触发不代表姿态安全。'},
    seats: {title:'座位判断', description:'前排分区在位状态与后排区域乘员目标统计。', shooting:'主驾、副驾、后排依次坐人，核对位置与界面对应关系。', limit:'机位变化后需重新标定；前排名称只是分区，后排暂不提供左中右独立状态。'}
};


// This metadata belongs only to the image successfully committed to the page.
let displayedFrameMeta = null;
let resultView = {status:'stopped', online:false, stalled:false, pending:false};
function resultContextText() {
    const state = !resultView.online ? '已断开' : resultView.status === 'paused' ? '已暂停 · 已定格' :
        resultView.status === 'stopped' ? '已停止 · 最后结果' : resultView.status === 'completed' ? '已完成 · 最后结果' :
        resultView.status === 'error' ? '异常中断 · 最后结果' : resultView.stalled ? '更新延迟 · 最后结果' :
        resultView.pending ? '新画面待显示' : resultView.status === 'running' ? '持续更新' : '等待画面';
    if (!displayedFrameMeta) return `${resultView.online ? '等待首帧' : '尚无检测结果'} · ${state}`;
    const cycle = displayedFrameMeta.cycle > 1 ? ` · 第 ${displayedFrameMeta.cycle} 轮` : '';
    return `第 ${displayedFrameMeta.frameId + 1} 帧${cycle} · ${state}`;
}
function updateResultContext(view) {
    resultView = view;
    setText(document.getElementById('result-frame-context'), resultContextText());
    renderFocusStatus();
}
function renderFocusStatus() {
    if (demoFocus === 'overview' || !demoReadings) return;
    const feature=demoFeatures[demoFocus];
    const limited=feature.full && demoReadings.profile === 'pose';
    const prefix=limited ? (demoFocus==='babyseat' ? '朝向未启用 · ' : '未启用 · ') : demoFocus==='pose' ? '画面展示 · ' : '';
    setText(document.getElementById('demo-focus-status'),prefix+resultContextText());
    document.getElementById('demo-focus-status').className=`focus-status ${limited || !resultView.online || resultView.stalled ? 'review' : ''}`;
}
function renderAttention() {
    const list=document.getElementById('attention-list');
    if (!demoReadings) return;
    const {data:d, observations:o, profile}=demoReadings;
    const messages=[];
    const add=(text,tone='review')=>messages.push({text,tone});
    if(d.frame_id<0) add('等待本次检测结果','neutral');
    else {
        for(const [key,label] of [['driver','主驾'],['codriver','副驾']]) {
            const p=presenceState(o,key,d[key+'_present']);
            if(p.unknown) add(`${label}：在位状态待复核`);
            const belt=beltState(o,key,p.value,d[key+'_belt_status']);
            if(belt.mode==='warn') add(`${label}：安全带${belt.text.startsWith('腰带') ? '仅系腰带' : belt.text.split(' / ')[0]}`,'alert');
            else if(belt.mode==='pending' || p.value && belt.text.startsWith('未知')) add(`${label}：安全带待复核`);
        }
        const danger=getReading(o,'codriver.danger');
        const value=danger?.state==='reported'?danger.value:d.codriver_abnormal?d.codriver_abnormal_type || 'unspecified_alert':'no_alert';
        if(danger?.state==='unknown') add('副驾：姿态判断待复核');
        else if((!danger || danger.state==='reported') && value!=='no_alert' && (d.codriver_present || danger?.state==='reported'))
            add('副驾：'+(value==='unspecified_alert'?'姿态告警，类型待复核':abnormalText(value).split(' / ')[0]),'alert');
        const baby=getReading(o,'codriver.babyseat_present');
        if(baby?.state==='unknown') add('副驾：儿童座椅检出状态待复核');
        if(profile==='full' && (baby?.state==='reported'?baby.value:d.codriver_babyseat_present)) {
            const dir=getReading(o,'codriver.babyseat_dir');
            if(dir?.state==='unknown' || !dir && !d.codriver_babyseat_dir) add('副驾：儿童座椅朝向待复核');
        }
        if(!messages.length) add('当前无规则告警；未触发不等于安全，关键点可见性未提供。','neutral');
    }
    // Alert/review ordering is display-only, not a new risk score.
    messages.sort((a,b)=>(a.tone==='alert'?0:1)-(b.tone==='alert'?0:1));
    list.replaceChildren();
    for(const {text,tone} of messages) {
        const li=document.createElement('li');li.className=`attention-${tone}`;
        setText(li,text);list.append(li);
    }
}

function focusReading(field, raw, formatter = String, needsFull = false, hasTarget = true) {
    const {data, profile, observations} = demoReadings;
    if (needsFull && profile === 'pose') return '未启用';
    if (data.frame_id < 0) return '等待检测';
    const item = getReading(observations, field);
    if (item?.state === 'disabled') return '未启用';
    if (item?.state === 'unknown') return '待复核';
    if (item?.state === 'no_target') return '无目标';
    if (item?.state === 'reported') return formatter(item.value);
    if (!hasTarget) return '无目标';
    return raw == null || raw === 'unknown' ? '待复核' : formatter(raw);
}

function renderDemoFocus() {
    const panel = document.getElementById('demo-focus-panel');
    const selected = demoFocus !== 'overview';
    panel.hidden = !selected;
    document.getElementById('overview-readings').classList.toggle('focus-secondary', selected);
    for (const button of document.querySelectorAll('[data-demo-focus]'))
        button.setAttribute('aria-pressed', String(button.dataset.demoFocus === demoFocus));
    if (!selected || !demoReadings) return;
    const feature = demoFeatures[demoFocus];
    const {data:d, profile, observations:o} = demoReadings;
    setText(document.getElementById('demo-focus-title'), feature.title);
    setText(document.getElementById('demo-focus-description'), feature.description);
    setText(document.getElementById('demo-focus-shooting'), feature.shooting);
    const limited = feature.full && profile === 'pose';
    renderFocusStatus();
    setText(document.getElementById('demo-focus-limit'), (limited ? '需先停止推理，再切换为完整座舱流程；本按钮不会自动切换模型。 ' : '') + feature.limit);
    const rows=[];
    const read=(...args)=>focusReading(...args);
    const presence=v=>v===true?'有人':'无人';
    const seats=()=>{
        rows.push(['主驾分区',read('driver.present',d.driver_present,presence)],['副驾分区',read('codriver.present',d.codriver_present,presence)],['后排乘员目标',read('rear_passenger_count',d.rear_passenger_count)]);
    };
    if(demoFocus==='occupants') { rows.push(['检测目标数',read('target_count',d.target_count)]); seats(); }
    if(demoFocus==='seats') seats();
    if(demoFocus==='pose') rows.push(['人体骨架',d.frame_id<0?'等待画面':'请查看主画面叠加'],['关键点有效数量','接口未提供']);
    if(demoFocus==='belt') for(const [key,label] of [['driver','主驾'],['codriver','副驾']])
        rows.push([label+'安全带',read(key+'.belt_status',d[key+'_belt_status'],v=>normalizeBelt(v).text.split(' / ')[0],false,d[key+'_present'])]);
    if(demoFocus==='babyseat') rows.push(
        ['副驾区域座椅',read('codriver.babyseat_present',d.codriver_babyseat_present,v=>v?'已检出':'未检出')],
        ['副驾座椅朝向',read('codriver.babyseat_dir',d.codriver_babyseat_dir,v=>formatBabyseatDir(v).split(' / ')[0],true,d.codriver_babyseat_present)],
        ['后排座椅目标',read('rear_babyseat_count',d.rear_babyseat_count)]);
    if(demoFocus==='face') for(const [key,label] of [['driver','主驾'],['codriver','副驾']]) {
        rows.push([label+'年龄段',read(key+'.age',d[key+'_age'],String,true,d[key+'_present'])],
            [label+'性别估计',read(key+'.gender',d[key+'_gender'],v=>formatGender(v).split(' / ')[0],true,d[key+'_present'])]);
    }
    if(demoFocus==='danger') {
        const value=o['codriver.danger']?.state==='reported'?o['codriver.danger'].value:
            d.codriver_abnormal ? d.codriver_abnormal_type || 'unspecified_alert' : 'no_alert';
        for(const [label,type] of [['副驾前倾','head_near_dashboard'],['副驾抬腿','foot_on_dashboard']])
            rows.push([label,read('codriver.danger',value,v=>v==='unspecified_alert'?'已告警，类型待复核':v===type||v==='foot_and_head'?'已触发':'未触发（非安全结论）',false,d.codriver_present)]);
    }
    const list=document.getElementById('demo-focus-readings');
    list.replaceChildren();
    for(const [label,value] of rows) {
        const row=document.createElement('div'), term=document.createElement('dt'), result=document.createElement('dd');
        setText(term,label); setText(result,value);
        if(['未系','仅系腰带','腰带','已触发'].includes(value)) result.className='text-danger';
        else if(['待复核','未启用','等待检测'].includes(value)) result.className='text-warn';
        row.append(term,result); list.append(row);
    }
}

for(const button of document.querySelectorAll('[data-demo-focus]')) button.addEventListener('click',()=>{
    demoFocus=button.dataset.demoFocus;
    document.getElementById('overview-readings').open=demoFocus==='overview';
    renderDemoFocus();
});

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
        driverPresence.unknown ? "当前在位状态缺少可靠依据" : dp ? "当前分区已发布乘员" : "当前分区未发布乘员",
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
    setSummaryRow("codriver", codriverSummaryState,
        codriverPresence.unknown ? "在位状态待复核" : "各检测项独立显示，不互相覆盖",
        ca ? "alert" : codriverPresence.unknown || babyseatUnknown || dangerUnknown ? "review" : cp || cbs ? "occupied" : "vacant");
    const shortBelt = value => value.text.split(" / ")[0];
    setChecks("driver", [["安全带", shortBelt(db), db.cls]]);
    const posture = dangerReading?.state === "disabled" ? "未启用" : dangerReading?.state === "no_target" ? "无乘员" :
        dangerUnknown ? "待复核" : ca ? abnormalText(dangerValue).split(" / ")[0] : cp ? "未触发规则告警（可见性未提供）" : "无乘员";
    setChecks("codriver", [
        ["安全带", shortBelt(cb), cb.cls],
        ["姿态", posture, ca ? "text-danger" : dangerUnknown ? "text-warn" : "text-muted"],
        ["儿童座椅", bsEl.textContent.split(" / ")[0], babyseatUnknown ? "text-warn" : "text-muted"]
    ]);
    setChecks("rear", [["乘员目标", rearPassengers ?? "待复核"], ["儿童座椅目标", rearBabyseats ?? "待复核"]]);
    setSummaryRow("rear", `乘员 ${rearPassengers ?? "—"}`, `儿童座椅 ${rearBabyseats ?? "—"}`,
        rearPassengers == null || rearBabyseats == null ? "review" : rearPassengers > 0 || rearBabyseats > 0 ? "occupied" : "vacant");

    setRing("codriver-ring", codriverHeightKnown ? data.codriver_height_conf ?? 0 : 0);
    setArc("codriver-arc-path", codriverHeightKnown ? data.codriver_height_conf ?? 0 : 0,
        { hi: "rgba(180,132,69,0.9)", mid: "rgba(180,132,69,0.64)", lo: "rgba(180,132,69,0.28)" });
    if (data.frame_id < 0) showWaitingReadings(profile);
    demoReadings = {data, profile, observations};
    renderAttention();
    renderDemoFocus();
    return true;
}
