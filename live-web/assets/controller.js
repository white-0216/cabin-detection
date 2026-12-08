/* HTTP interaction only. Session decisions belong to live-web/session.py. */
const el = id => document.getElementById(id);
const active = status => ['starting', 'running', 'paused'].includes(status);
const stateNames = {starting:'正在加载模型…', running:'正在推理', paused:'已暂停',
    stopped:'已停止 / 空闲', completed:'检测完成', occupied:'设备被占用', error:'检测异常'};
let snapshot = null, frameKey = '', generation = null, busy = false, requestEpoch = 0;
let connected = false;
let displayTimes = [];

function markDisabledMetrics(profile) {
    if (profile !== 'pose') return;
    for (const seat of ['driver', 'codriver']) {
        for (const suffix of ['age', 'gender', 'height', 'confidence-value', 'bodytype', 'bodytype-card', 'bodytype-summary']) {
            setText(el(`${seat}-${suffix}`), '未启用');
        }
        setText(el(`${seat}-bodytype-badge`), '体型未启用');
        el(`${seat}-bodytype-badge`).className = 'bodytype-badge off';
    }
}

function updateSystemStatus() {
    const status = snapshot?.status || 'stopped';
    const mode = !connected || status === 'error' ? 'offline'
        : ['starting', 'paused'].includes(status) ? 'warning'
        : ['stopped', 'completed', 'occupied'].includes(status) ? 'idle' : '';
    el('status-dot').className = `status-dot ${mode}`;
    el('status-dot-wrap').className = `status-dot-wrap ${mode}`;
}

function updateFreshness(data) {
    const badge = el('live-freshness');
    const waiting = el('live-image').hidden;
    // Five seconds is a UI freshness threshold, not a model failure decision.
    const stalled = connected && data.status === 'running' && Number.isFinite(data.frame_age_s) && data.frame_age_s >= 5;
    updateResultContext({status:data.status, online:connected, stalled,
        pending:!!displayedFrameMeta && !!data.frame_key && data.frame_key!==frameKey});
    if (waiting) {
        const placeholder = !connected ? '连接中断，正在等待服务恢复'
            : ['starting', 'running'].includes(data.status) ? '正在等待首帧'
            : data.status === 'occupied' ? '设备正在被占用，暂时无法获取画面'
            : data.status === 'error' ? '检测异常，尚未收到画面'
            : '暂无本次结果，选择输入后点击开始';
        setText(el('live-placeholder'), placeholder);
    }
    const waitingFirstFrame = waiting && connected && ['starting', 'running'].includes(data.status);
    badge.hidden = waiting && !waitingFirstFrame;
    const labels = {
        starting:'正在等待首帧', running:data.mode === 'mock' ? '模拟画面 · 持续更新' : '实时推理 · 持续更新',
        paused:'已暂停 · 结果定格', stopped:'已停止 · 最后一帧', completed:'检测完成 · 最后一帧',
        error:'异常中断 · 最后一帧', occupied:'设备占用中'
    };
    const label = !connected ? '连接中断 · 保留最后画面'
        : waitingFirstFrame ? '等待首帧 · 尚无检测结果'
        : stalled ? '结果更新延迟 · 保留最后一帧' : labels[data.status] || data.status;
    setText(badge, label);
    badge.className = `live-freshness ${connected && data.status === 'running' && !stalled && !waiting ? 'live' : 'stale'}`;
    el('live-info-warning').hidden = !stalled;
    setText(el('live-info-warning'), stalled ? `最近 ${data.frame_age_s.toFixed(1)} 秒无新结果，请检查输入或服务；当前数据是最后一帧。` : '');
    if (stalled) {
        displayTimes = [];
        setText(el('display-rate'), '网页更新：停滞，保留最后一帧');
    }
}

function resetDisplay(profile) {
    frameKey = '';
    displayedFrameMeta = null;
    updateResultContext({status:'stopped', online:connected, stalled:false, pending:false});
    displayTimes = [];
    setText(el('display-rate'), '网页更新：等待画面');
    currentState = null;
    el('live-image').removeAttribute('src');
    el('live-image').hidden = true;
    el('live-freshness').hidden = true;
    el('live-placeholder').hidden = false;
    setText(el('live-placeholder'), '暂无本次结果，选择输入后点击开始');
    el('live-progress').value = 0;
    for (const id of ['live-ms', 'live-position', 'live-targets', 'live-belt']) setText(el(id), '—');
    resetEventDisplay();
    if (updateUI(defaultState, profile)) markDisabledMetrics(profile);
}

function updateControls() {
    const running = active(snapshot?.status), locked = !!snapshot?.occupied;
    el('start-live').disabled = busy || !connected || locked || running;
    setText(el('start-live'), locked ? '设备使用中' : snapshot?.mode === 'mock' ? '开始模拟检测' : '开始推理');
    el('pause-live').disabled = busy || !connected || !['running', 'paused'].includes(snapshot?.status);
    setText(el('pause-live'), snapshot?.status === 'paused' ? '继续' : '暂停');
    el('stop-live').disabled = busy || !connected || !running;
    el('preview-mode').disabled = el('input-source').disabled = busy || running || locked;
    el('apply-scenario').disabled = busy || !connected;
    el('delete-result').disabled = busy || !connected || running || locked || !snapshot?.has_result;
}

async function api(path, body) {
    const options = {cache:'no-store', signal:AbortSignal.timeout(20000)};
    if (body) Object.assign(options, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
    if (data.api_version !== 1) throw new Error('接口版本不匹配，请更新网页与服务');
    return data;
}

async function renderLive(data, epoch) {
    if (epoch !== requestEpoch) return;
    const mock = data.mode === 'mock', camera = data.source === 'camera';
    const contextKey = `${data.session_id}:${data.generation}`;
    if (generation !== contextKey) {
        resetDisplay(data.profile);
        generation = contextKey;
    }
    snapshot = data;
    connected = true;
    document.body.classList.toggle('pi-display', !mock);
    setText(el('mode-badge'), mock ? '模拟开发模式 · 非真实 AI 检测' : '真实推理模式 · 树莓派 CPU');
    el('mock-controls').hidden = !data.capabilities.scenarios;
    setText(el('occupancy'), data.occupied
        ? `${data.occupied.name} 正在使用。${data.occupied.external ? '请协调后使用；此处为模拟占用。' : '先停止，再切换输入或开始新任务。'}`
        : '设备空闲，可以开始。');
    setText(el('execution-label'), mock ? '无硬件界面开发 · 使用合成帧与状态' : '现场逐帧推理 · 骨架与状态同步更新');
    setText(el('input-title'), mock ? '模拟输入 · 640 × 480' : camera ? 'USB 摄像头 · 640 × 480' : '已有视频 · 640 × 480');
    setText(el('input-description'), mock ? '开始后约 9 秒完成；也可切换固定场景' : camera ? '实时采集最新画面，丢弃积压帧' : '完整片段 7.5 秒 / 225 帧');
    setText(el('input-note'), mock ? '画面、数值和耗时均为合成示例，不能作为准确率或性能结果。'
        : camera ? '摄像头尚未进行车内标定，座位名称只作界面分区，距离和体型估计尚未校准。'
        : '样本带旧检测框，可能干扰识别；这里显示的是本轮重新计算的结果。');
    setText(el('live-belt-label'), '主驾安全带');
    setText(el('live-status'), data.error || stateNames[data.status] || data.status);
    setText(el('system-status-text'), stateNames[data.status] || data.status);
    updateSystemStatus();
    setText(el('live-fps'), data.status !== 'running' ? '—' : mock ? '模拟' : Number(data.received_fps).toFixed(1));
    setText(el('live-rate-label'), mock ? '合成更新 · 非性能数据' : '帧 / 秒 · 后端输出');
    if (data.status !== 'running') {
        displayTimes = [];
        setText(el('display-rate'), '网页更新：—');
    }
    setText(el('live-cycle'), mock ? '模拟单次' : camera ? '持续采集' : (data.cycle || '—'));
    el('live-progress').hidden = camera && !mock;
    setText(el('live-age'), data.frame_age_s == null ? '等待首帧' : `最近一帧：${data.frame_age_s.toFixed(1)} 秒前`);
    setText(el('mock-result'), data.has_result ? active(data.status)
        ? '正在生成模拟结果，停止后才能删除' : `本次模拟结果 · ${stateNames[data.status]} · 可删除或重新开始` : '尚无模拟结果');
    if (active(data.status)) {
        el('preview-mode').value = data.profile;
        el('input-source').value = data.source;
    }
    updateControls();
    updateFreshness(data);
    if (!data.frame) return;
    const f = data.frame, decoded = new Image();
    // Mock previews may only use this repository's bundled fixture; no arbitrary HTML/URL.
    const preview = ['multiple', 'empty', 'occluded', 'danger'].includes(f.scenario)
        ? '/fixtures/detection.svg#' + f.scenario : '/fixtures/cabin.svg';
    decoded.src = mock ? preview : 'data:image/jpeg;base64,' + f.jpeg;
    try { await decoded.decode(); }
    catch (_) { if (epoch === requestEpoch) setText(el('action-message'), '画面解码失败，等待下一帧'); return; }
    if (epoch !== requestEpoch || generation !== contextKey) return;
    el('live-image').src = decoded.src;
    el('live-image').alt = mock ? '模拟乘员及骨架示意图，非真实检测' : '树莓派当前帧推理画面';
    el('live-image').hidden = false;
    el('live-placeholder').hidden = true;
    updateFreshness(data);
    if (data.status === 'running' && data.frame_key !== frameKey) {
        displayTimes.push(performance.now());
        if (displayTimes.length > 30) displayTimes.shift();
        const duration = displayTimes.at(-1) - displayTimes[0];
        if (duration > 0) setText(el('display-rate'), `网页更新：${((displayTimes.length-1)*1000/duration).toFixed(1)} 帧/秒`);
    }
    frameKey = data.frame_key;
    currentState = f.ui_state;
    if (updateUI({...defaultState, ...f.ui_state}, data.profile, f.observations || {})) markDisabledMetrics(data.profile);
    displayedFrameMeta = {frameId:f.frame_id, cycle:f.cycle ?? data.cycle ?? 1};
    updateResultContext({status:data.status, online:connected, stalled:data.status==='running' && data.frame_age_s>=5, pending:false});
    updateEventDisplay(f.events);
    // updateUI also writes the status label; keep task state authoritative.
    setText(el('system-status-text'), stateNames[data.status] || data.status);
    setText(el('live-ms'), Number(f.processing_ms).toFixed(0) + (mock ? ' ms（模拟）' : ' ms'));
    setText(el('live-position'), `${f.frame_id+1}${f.source_frames > 0 ? ' / '+f.source_frames : ''}`);
    const targetReading = f.observations?.target_count;
    setText(el('live-targets'), targetReading?.state === 'unknown' ? '—' : targetReading?.value ?? f.ui_state.target_count);
    if (f.source_frames > 0) {
        el('live-progress').max = f.source_frames;
        el('live-progress').value = f.frame_id+1;
    }
}

async function command(action, scenario) {
    if (busy) return;
    if (action === 'delete_result' && !confirm('删除当前模拟结果？这只清除本机模拟服务内存，不涉及真实视频。')) return;
    busy = true;
    const epoch = ++requestEpoch;
    updateControls();
    setText(el('action-message'), '正在处理操作…');
    try {
        const data = await api(scenario ? '/api/mock' : '/api/control', scenario ? {scenario} : {
            action, profile:el('preview-mode').value, source:el('input-source').value,
        });
        await renderLive(data, epoch);
        setText(el('action-message'), action === 'delete_result' ? '模拟结果已删除，可重新开始。' : '操作已完成');
    } catch (error) {
        // Do not retry a timed-out mutation: query the authoritative state on the next poll.
        setText(el('action-message'), error.message + '；将查询当前状态，不会自动重复操作。');
    } finally { busy = false; updateControls(); }
}

async function pollLive() {
    const epoch = requestEpoch;
    const started = performance.now();
    try {
        if (!busy) {
            const data = await api('/api/live?since=' + encodeURIComponent(frameKey));
            if (!busy && epoch === requestEpoch) await renderLive(data, epoch);
        }
    } catch (error) {
        if (epoch === requestEpoch) {
            connected = false;
            displayTimes = [];
            setText(el('display-rate'), '网页更新：—');
            setText(el('live-status'), '连接中断：' + error.message);
            setText(el('system-status-text'), '已断开');
            updateSystemStatus();
            updateFreshness({status:snapshot?.status || 'stopped', mode:snapshot?.mode || 'mock'});
            updateControls();
        }
    } finally {
        // Budget the complete request/decode/render cycle, not another 100 ms after it.
        // Keep one request in flight; poll at most 25 Hz and slow down with inference.
        const running = connected && ['starting', 'running'].includes(snapshot?.status);
        const interval = running
            ? snapshot?.mode === 'mock' ? 100 : Math.max(40, Math.min(100, 500 / (snapshot?.received_fps || 10)))
            : 700;
        setTimeout(pollLive, Math.max(10, interval - (performance.now() - started)));
    }
}

el('start-live').onclick = () => command('start');
el('pause-live').onclick = () => command(snapshot?.status === 'paused' ? 'resume' : 'pause');
el('stop-live').onclick = () => command('stop');
el('apply-scenario').onclick = () => command(null, el('mock-scenario').value);
el('delete-result').onclick = () => command('delete_result');
el('preview-mode').value = 'pose';
resetDisplay('pose');
updateControls();
pollLive();
