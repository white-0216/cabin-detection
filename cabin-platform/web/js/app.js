/* 智能座舱交互监测平台主控逻辑（双空间分屏：座舱感知演示台 / 四组研发协作与评测台） */
(function () {
  "use strict";

  const CLIENT_ID = (window.crypto && typeof window.crypto.randomUUID === "function")
    ? window.crypto.randomUUID()
    : `tab-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

  const requestedMode = new URLSearchParams(window.location.search).get("mode");
  const state = {
    space: "demo",
    terminalMode: requestedMode === "car" ? "car_screen" : "web_full",
    carMode: "playback",
    captureCapabilityKnown: false,
    captureEnabled: false,
    mjpegStreamAvailable: false,
    sseStreamAvailable: false,
    liveStreamActive: false,
    liveEventSource: null,
    pendingSsePayload: null,
    liveSseRafId: 0,
    lastLiveDataUrl: "",
    activeBackend: "cpu_ort_fp32",
    activeBackendLabel: "ORT 基线",
    backendProfiles: [],
    mayHoldCaptureLease: false,
    liveReleasePromise: null,
    liveRunning: false,
    liveRunEpoch: 0,
    liveInFlightPromise: null,
    liveSeq: 0,
    lastLiveEffFps: null,
    cameraLabel: "",
    lastCopilotKey: "",
    clips: [],
    clipCache: {},
    currentEval: null,
    playbackEvents: [],
    selectToken: 0,
    currentClip: null,
    currentFrameIdx: 0,
    liveFrame: null,
    livePoseSize: null,
    liveLoopTimer: null,
    flipSeats: false,
    gtIntervals: [],
    teamGroups: [],
    activeModuleId: "pi_fps",
    editingMetric: false,
    loggingUpdate: false
  };

  const el = (id) => document.getElementById(id);
  const video = el("stage-video");
  const liveImg = el("stage-live-img");
  const stageRenderer = new window.CabinStageRenderer(el("stage-canvas"));
  const twinRenderer = new window.CabinDigitalTwinRenderer(el("twin-canvas"));

  function toast(msg, variant) {
    if (window.TanweiUI && window.TanweiUI.toast) {
      const toneMap = { danger: "danger", warning: "warning", success: "success", info: "accent" };
      window.TanweiUI.toast(msg, "", toneMap[variant] || "accent");
    }
  }

  let copilotToken = "";
  // Image consent is scoped to this local camera session, independent of text alerts.
  let visionAvailable = false, visionMode = "", visionEpoch = 0, visionTimer = null;
  let visionSending = false, visionBusy = false, visionOff = Promise.resolve();
  const consent = el("vision-consent"), trial = el("vision-trial"), once = el("vision-once");
  const visionResult = el("vision-result");
  const visionDash = { state: "idle", hits: new Set(), meta: "", summary: "" };

  function syncFullArmButton() {
    const armBtn = el("btn-web-full-arm");
    if (!armBtn) return;
    const llmOn = Boolean(qaConfigured && copilotToken !== "offline");
    const autoOn = llmOn && autoRemaining > 0;
    const visOn = Boolean(playbackReview?.auto || visionMode === "auto");
    const fullyArmed = autoOn && visOn;
    armBtn.dataset.armed = String(fullyArmed);
    armBtn.textContent = fullyArmed
      ? "✓ 主动介入 + 全局视觉复核已全开"
      : (autoOn ? "⚡ 主动介入已开 · 点此开启全局视觉复核" : "⚡ 一键点亮主动介入 + 全局视觉复核");
  }

  function refreshVisionDashboards() {
    const inCam = state.carMode === "camera";
    const llmReady = Boolean(qaConfigured && !copilotToken);
    const camReady = inCam && visionAvailable && state.liveRunning && llmReady;
    const vidReady = !inCam && Boolean(state.currentClip?.vision_marks) && liveImg.hidden && !cueLoading && llmReady;
    const armed = inCam ? Boolean(visionMode) : Boolean(playbackReview.auto || playbackReview.running);
    const autoArmed = inCam ? visionMode === "auto" : Boolean(playbackReview.auto);
    const busyNow = inCam ? (visionBusy || visionSending) : Boolean(playbackReview.running);
    const effState = visionDash.state !== "idle" ? visionDash.state : (autoArmed ? "armed" : "idle");

    document.querySelectorAll("#car-behavior-grid .behavior-pill, #web-behavior-tags .behavior-pill").forEach((pill) => {
      const b = pill.dataset.behavior;
      pill.dataset.armed = String(autoArmed);
      pill.dataset.hit = String(visionDash.hits.has(b));
    });

    const carDeck = el("car-vision-deck");
    if (carDeck) {
      carDeck.dataset.state = effState;
      const tBtn = el("btn-car-vision-toggle");
      const oBtn = el("btn-car-vision-once");
      if (tBtn) {
        tBtn.setAttribute("aria-pressed", String(armed));
        tBtn.disabled = inCam ? visionSending : false;
        if (!llmReady) {
          tBtn.textContent = "需先开大模型";
        } else if (inCam) {
          tBtn.textContent = visionMode === "auto" ? "自动复核 · 开" : (visionMode ? "取消复核" : "开启视觉复核");
        } else {
          tBtn.textContent = playbackReview.auto ? "全局复核 · 开" : (playbackReview.running ? "停止等待" : "开启视觉复核");
        }
      }
      if (oBtn) {
        oBtn.hidden = !(autoArmed && (camReady || vidReady));
        oBtn.disabled = busyNow;
      }
      if (el("car-vision-meta")) {
        el("car-vision-meta").textContent = visionDash.meta || (
          !llmReady ? "当前为纯本地规则模式 · 开启大模型后可用" :
          autoArmed ? (inCam ? "实时摄像头双帧巡检中 (≥8s 节流)" : "全局视频双帧巡检已激活 · 跨片保持") :
          "待开启授权 · 候选姿态自动触发 (≥8s 节流)"
        );
      }
      if (el("car-vision-summary")) {
        el("car-vision-summary").textContent = visionDash.summary || (
          autoArmed
            ? "正在监测手靠耳侧、手靠口鼻、持续低头、抬手与单手握盘候选动作，命中后自动联动右侧 AI 解读。"
            : "双帧间隔 0.35s 裁剪主驾区并遮罩副驾隐私 · 支持七类分心行为千问多模态复核并写入复盘时间轴。"
        );
      }
    }

    const webTier = el("web-tier-vision");
    if (webTier) {
      webTier.dataset.state = effState;
      const wPill = el("web-vision-pill");
      const wBtn = el("btn-web-vision-toggle");
      if (wPill) {
        wPill.dataset.tone = effState === "match" ? "gold" : (autoArmed ? "teal" : "");
        wPill.textContent = visionDash.meta || (
          !llmReady ? "模型已关" :
          busyNow ? "千问识图中…" :
          autoArmed ? "全局巡检中" : "待开启"
        );
      }
      if (wBtn) {
        wBtn.hidden = !vidReady && !camReady;
        wBtn.setAttribute("aria-pressed", String(armed));
        wBtn.textContent = autoArmed ? "全局复核 · 开" : (armed ? "停止等待" : "开启全局复核");
      }
      if (el("web-vision-desc") && (visionDash.summary || !autoArmed)) {
        el("web-vision-desc").textContent = visionDash.summary ||
          "时间轴青色标记为姿态候选触发点；开启全局复核后切换任意实测片段均持续生效，自动截取 0.35s 双帧送检千问视觉。";
      }
    }
    syncFullArmButton();
  }

  function clearVisionDashState() {
    visionDash.state = "idle";
    visionDash.hits.clear();
    visionDash.meta = "";
    visionDash.summary = "";
    refreshVisionDashboards();
  }

  async function visionRequest(action) {
    const response = await apiFetch("/api/device/vision", {
      method: "POST", keepalive: action === "off", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ client_id: CLIENT_ID, flip: state.flipSeats, action,
        consent: action === "auto" || action === "once" }),
      signal: AbortSignal.timeout(3500)
    });
    return response.ok;
  }

  function syncVision() {
    const visible = visionAvailable && state.carMode === "camera" && state.liveRunning;
    if ((!visible || copilotToken || !qaConfigured) && (visionMode || (consent.open && consent.dataset.source !== "video") || visionSending)) endVision();
    trial.hidden = !visible;
    trial.disabled = visionSending;
    trial.setAttribute("aria-pressed", String(Boolean(visionMode)));
    trial.textContent = visionMode === "auto" ? "视觉复核 · 开" : visionMode ? "取消复核" : "视觉复核 · 关";
    once.hidden = !visible || visionMode !== "auto";
    once.disabled = visionBusy || visionSending;
    refreshVisionDashboards();
  }

  function endVision(keepResult = false) {
    ++visionEpoch;
    if (consent.open) consent.close();
    if (playbackReview.auto || playbackReview.running) stopVideoReview();
    clearInterval(visionTimer);
    if (visionMode || visionSending) visionOff = visionRequest("off").catch(() => false);
    visionMode = "";
    visionBusy = visionSending = false;
    if (!keepResult) {
      visionResult.hidden = true;
      clearVisionDashState();
    }
    syncVision();
  }

  function showVision(text, status, metaOverride = "", hitLabels = null) {
    if (visionResult.textContent !== text) {
      visionResult.textContent = text;
      visionResult.dataset.state = status;
    }
    visionResult.hidden = false;
    visionDash.state = status || "idle";
    if (Array.isArray(hitLabels)) {
      visionDash.hits = new Set(hitLabels);
    } else if (status === "error") {
      visionDash.hits.clear();
    }
    if (metaOverride) visionDash.meta = metaOverride;
    visionDash.summary = text;
    refreshVisionDashboards();
  }

  function renderVision(v) {
    if (!visionMode || !v || visionSending) return;
    recordVisualReview(v);
    const busy = ["waiting", "sampling", "loading"].includes(v.state);
    if (busy !== visionBusy) {
      visionBusy = busy;
      once.disabled = busy;
    }
    const frame = v.seq ? " · #" + v.seq : "";
    const time = Number.isFinite(v.ms) ? " · " + durationText(v.ms) : "";
    let text;
    let meta = "";
    if (v.state === "match") {
      text = "上次千问视觉 · 疑似" + v.labels.join("、") + frame + time;
      meta = "Qwen3.7-Flash" + frame + time;
    } else if (v.state === "unclear") {
      text = v.detail || ("千问视觉 · 无法确认" + frame + time);
      meta = "千问视觉 · 未确认" + time;
    } else if (v.state === "error") {
      text = (time ? "千问视觉失败" + time : "本地复核未完成") + " · " + v.detail;
      meta = "复核异常" + time;
    } else if (v.state === "loading") {
      text = "千问视觉 · 正在复核" + frame;
      meta = "Qwen3.7 识图中" + frame;
    } else if (v.state === "sampling") {
      text = "本地采样 · " + v.reason + frame;
      meta = "双帧采集中 · " + v.reason;
    } else {
      text = "本地观察 · " + (!v.present ? "等待主驾入镜" : v.candidate || "等待动作");
      meta = visionMode === "auto" ? "自动巡检中" : "等待主驾动作";
    }
    if (v.auto && !busy && v.state !== "idle") {
      if (v.cooldown) text += " · " + v.cooldown + " 秒后可自动复核";
      else if (!v.present) text += " · 等待主驾";
    }
    showVision(text, v.state, meta, v.state === "match" ? v.labels : null);
    if (visionMode === "once" && ["match", "unclear", "error"].includes(v.state)) endVision(true);
  }

  async function startVision(action) {
    if (consent.open) consent.close();
    if (visionSending || trial.hidden || copilotToken || !qaConfigured) return;
    const epoch = visionEpoch;
    visionSending = true;
    syncVision();
    await visionOff;
    if (epoch !== visionEpoch) return;
    const ok = await visionRequest(action).catch(() => false);
    if (epoch !== visionEpoch) return;
    visionSending = false;
    if (!ok) {
      endVision();
      toast("复核未开启，请确认本机已取得实时画面后重试", "warning");
      return;
    }
    visionMode = visionMode || action;
    visionBusy = action === "once";
    showVision(visionBusy ? "本地观察 · 等待主驾入镜" : "自动复核已开启 · 等待动作", "idle");
    clearInterval(visionTimer);
    visionTimer = setInterval(async () => {
      const active = await visionRequest("ping").catch(() => false);
      if (!active && epoch === visionEpoch) {
        endVision();
        toast("视觉复核连接中断，已关闭", "warning");
      }
    }, 4000);
    syncVision();
  }

  trial.onclick = () => {
    if (visionMode) return endVision();
    if (copilotToken || !qaConfigured) return toast("请先开启共享千问大模型", "warning");
    if (!state.liveFrame) return toast("请先等待实时首帧", "warning");
    openVisionDialog(false);
  };
  el("vision-cancel").onclick = () => consent.close();
  el("vision-enable").onclick = () => chooseReview("auto");
  el("vision-single").onclick = () => chooseReview("once");
  once.onclick = () => startVision("once");
  window.addEventListener("pagehide", () => endVision());
  document.addEventListener("visibilitychange", () => { if (document.hidden) endVision(); });

  // Playback is a separate source. No browser camera, uploaded pixels or image URLs.
  const videoTrial = el("video-review"), videoOnce = el("video-once");
  const playbackReview = { auto: false, running: null, lastIndex: -1, lastSent: -Infinity,
    results: new Map(), marker: 0, resume: false };

  function syncVideoReview() {
    const visible = Boolean(state.currentClip?.vision_marks && state.carMode !== "camera" && liveImg.hidden && !cueLoading);
    el("video-vision").hidden = !visible;
    videoTrial.setAttribute("aria-pressed", String(playbackReview.auto));
    videoTrial.textContent = playbackReview.auto ? "全局复核 · 开" : "视觉复核 · 关";
    videoTrial.title = playbackReview.auto ? "本页切换视频后继续自动复核，点击关闭" : "选择仅本次复核或全局自动复核";
    videoOnce.hidden = !playbackReview.auto;
    videoOnce.disabled = Boolean(playbackReview.running);
    if (!playbackReview.auto && playbackReview.running) videoTrial.textContent = "停止等待";
    refreshVisionDashboards();
  }

  function stopVideoReview() {
    playbackReview.auto = false;
    clearVisionDashState();
    cancelVideoRequest();
  }

  function resetClipReview() {
    // Consent belongs to this page. Evidence and trigger positions belong to one clip and seat.
    playbackReview.results.clear();
    playbackReview.lastIndex = -1;
    playbackReview.marker = 0;
    playbackReview.lastSent = -Infinity;
    clearVisionDashState();
    cancelVideoRequest();
  }

  function cancelVideoRequest() {
    playbackReview.running?.abort();
    playbackReview.running = null;
    playbackReview.resume = false;
    if (consent.open && consent.dataset.source === "video") consent.close();
    if (liveImg.hidden) {
      visionResult.hidden = true;
      if (!playbackReview.auto) clearVisionDashState();
    }
    syncVideoReview();
  }

  function videoReferences() {
    if (!state.currentClip?.vision_marks) return null;
    return [...playbackReview.results.values()]
      .filter(item => item.ref && item.index <= state.currentFrameIdx).map(item => item.ref);
  }

  function displayVideoResult(v, reused = false) {
    const status = v.state === "match" ? "疑似" + v.labels.join("、") :
      v.detail || "未能确认具体行为";
    const provider = (reused ? "复用记录 · " : "") + (Number.isFinite(v.ms)
      ? "千问视觉 · " + durationText(v.ms) : v.kind === "vision" ? "千问视觉记录" : "本地检查");
    const meta = (reused ? "复用 · " : "") + (Number.isFinite(v.ms) ? "Qwen3.7 · " + durationText(v.ms) : "Qwen3.7 视觉") + " · #" + v.seq;
    showVision(provider + " · " + formatSec(v.start) + " · #" + v.seq + " · " + status, v.state, meta, v.state === "match" ? v.labels : []);
  }

  async function reviewVideo(index, manual) {
    const r = playbackReview;
    const clip = state.currentClip;
    if (r.running || !clip?.vision_marks || !qaConfigured || copilotToken || cueLoading ||
        !liveImg.hidden || state.carMode === "camera" || state.space !== "demo" || document.hidden) return;
    const existing = r.results.get(index);
    if (existing) {
      if (manual) displayVideoResult(existing, true);
      return;
    }
    const frame = clip.frames[index];
    if (!frame || !frame[state.flipSeats ? "codriver_present" : "driver_present"] || frame.time < .2) {
      if (manual) showVision("请选择主驾清晰入镜且已播放至少半秒的画面，未发送图片", "idle");
      return;
    }
    const ctrl = new AbortController();
    r.running = ctrl;
    const started = performance.now();
    r.lastSent = started;
    syncVideoReview();
    showVision("千问视觉 · 正在复核 " + formatSec(frame.time) + " 的主驾画面", "loading", "Qwen3.7 识图中 · " + formatSec(frame.time));
    const timeout = setTimeout(() => ctrl.abort(), 25000);
    try {
      const response = await apiFetch("/api/video/vision", {
        method: "POST", signal: ctrl.signal, headers: {"Content-Type":"application/json"},
        body: JSON.stringify({client_id: CLIENT_ID, clip_id: clip.id, flip: state.flipSeats, index, consent: true})
      });
      const v = await response.json();
      if (r.running !== ctrl || clip !== state.currentClip) return;
      if (!response.ok || v.index !== index) {
        showVision((v.error || "视频复核暂不可用") + " · 请求 " + durationText(performance.now() - started), "error");
        return;
      }
      if (v.state !== "error") {
        r.results.set(index, v);
        if (r.results.size > 200) r.results.delete(r.results.keys().next().value);
      }
      if (index > state.currentFrameIdx) {
        visionResult.hidden = true;
        return;
      }
      displayVideoResult(v);
      if (v.ref && v.state === "match" && cueState) {
        if (panel.open) el("assistant-sync-now").textContent = "有新复核 · 同步";
        if (qaConfigured && !copilotToken && autoRemaining > 0 && demoMode === "unified") {
          const hand = cueState.active.get("hand");
          if (hand) explainedEpisodes.add(hand);
          clearTimeout(cueState.handTimer);
          requestIntervention(frame, {events: [], visual: v}, false);
        }
      }
    } catch (_) {
      if (r.running === ctrl) showVision("复核中断 · 请求 " + durationText(performance.now() - started), "error");
    } finally {
      clearTimeout(timeout);
      if (r.running === ctrl) {
        r.running = null;
        syncVideoReview();
      }
    }
  }

  function observePlayback(index) {
    const r = playbackReview, marks = state.currentClip?.vision_marks?.[Number(state.flipSeats)];
    if (!marks || cueLoading || r.lastIndex === index) return;
    const prev = r.lastIndex;
    r.lastIndex = index;
    if (index < prev) {
      if (!r.running) visionResult.hidden = true;
      r.marker = 0;
    }
    while (r.marker < marks.length && marks[r.marker] <= index) {
      const at = marks[r.marker++];
      if (r.auto && !r.running && !video.paused && !video.seeking && at > prev &&
          state.currentClip.frames[index].time - state.currentClip.frames[at].time < .25 &&
          performance.now() - r.lastSent >= 8000) reviewVideo(at, false);
    }
  }

  function openVisionDialog(isVideo) {
    consent.dataset.source = isVideo ? "video" : "camera";
    el("video-privacy").hidden = !isVideo;
    el("vision-enable").textContent = isVideo ? "同意并开启全局复核" : "同意并自动复核";
    el("pi-privacy").hidden = isVideo;
    el("vision-title").textContent = isVideo ? "视频主驾视觉复核" : "主驾视觉复核 · 试用";
    consent.showModal();
  }

  videoTrial.onclick = () => {
    if (playbackReview.auto || playbackReview.running) return stopVideoReview();
    if (!qaConfigured || copilotToken) return toast("请先开启共享千问大模型", "warning");
    playbackReview.resume = !video.paused;
    video.pause();
    openVisionDialog(true);
  };
  videoOnce.onclick = () => reviewVideo(state.currentFrameIdx, true);
  if (el("btn-car-vision-toggle")) {
    el("btn-car-vision-toggle").addEventListener("click", () => {
      if (!qaConfigured || copilotToken) {
        toast("请先打开「大模型 · 开」开关后再启用千问双帧视觉复核", "warning");
        return;
      }
      if (state.carMode === "camera") {
        if (trial.hidden) {
          toast("请先等待实时摄像头首帧就绪后再开启视觉复核", "warning");
          return;
        }
        trial.click();
      } else {
        if (el("video-vision").hidden) {
          toast("当前服务端未开启视频视觉复核功能", "warning");
          return;
        }
        videoTrial.click();
      }
    });
  }
  if (el("btn-car-vision-once")) {
    el("btn-car-vision-once").addEventListener("click", () => {
      if (state.carMode === "camera") once.click();
      else videoOnce.click();
    });
  }
  if (el("btn-web-vision-toggle")) {
    el("btn-web-vision-toggle").addEventListener("click", () => {
      if (!qaConfigured || copilotToken) {
        toast("请先打开上方「大模型 · 开」开关以启用千问双帧视觉复核", "warning");
        return;
      }
      if (state.carMode === "camera" && !liveImg.hidden && !trial.hidden) trial.click();
      else if (!el("video-vision").hidden) videoTrial.click();
    });
  }
  function chooseReview(action) {
    if (consent.dataset.source !== "video") return startVision(action);
    consent.close();
    if (action === "once") return reviewVideo(state.currentFrameIdx, true);
    playbackReview.auto = true;
    syncVideoReview();
    showVision("全局复核已开启 · 切换视频后继续检测主驾动作", "idle", "全局巡检中 · 跨片保持", []);
    if (playbackReview.resume) video.play().catch(() => {});
  }

  async function apiFetch(url, opts) {
    if (url === "/api/copilot/analyze" && copilotToken) {
      opts.headers = { ...opts.headers, "X-Cabin-Session": copilotToken };
    }
    const resp = await fetch(url, opts);
    if (resp.status === 401) {
      window.location.reload();
      throw new Error("会话需重新准入");
    }
    return resp;
  }

  function placeAssistantButton(button) {
    if (!button) return;
    const anchor = el(state.terminalMode === "car_screen" ? "btn-run-copilot" : "web-space-nav");
    if (anchor.nextElementSibling !== button) anchor.after(button);
  }

  function applyTerminalMode(mode) {
    if (!mode) return;
    const isCar = requestedMode === "car" || (mode === "car_screen" && requestedMode !== "eval");
    state.terminalMode = isCar ? "car_screen" : "web_full";
    document.body.dataset.terminal = state.terminalMode;
    placeAssistantButton(el("copilot-open"));
    if (el("web-space-nav")) el("web-space-nav").hidden = isCar;
    if (el("car-mode-nav")) el("car-mode-nav").hidden = !isCar;
    if (isCar && state.space !== "demo") {
      state.space = "demo";
      el("space-demo").hidden = false;
      el("space-collab").hidden = true;
    }
  }
  applyTerminalMode(state.terminalMode);

  // 一级空间切换（座舱感知演示台 vs 研发协作与评测台）
  function switchSpace(space) {
    if (state.terminalMode === "car_screen" && space === "collab") {
      return;
    }
    state.space = space;
    document.querySelectorAll("#web-space-nav .space-btn").forEach((btn) => {
      btn.dataset.active = String(btn.dataset.space === space);
    });
    if (space !== "demo") {
      stopVideoReview();
      if (!el("upload-file").files.length) el("upload-driver").value = state.flipSeats ? "1" : "0";
    }
    el("space-demo").hidden = space !== "demo";
    el("space-collab").hidden = space !== "collab";
    if (space === "demo") {
      renderActiveFrame();
    } else {
      video.pause();
      loadTeamBoard();
    }
  }

  document.querySelectorAll("#web-space-nav .space-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSpace(btn.dataset.space));
  });

  // 树莓派车载大屏模式：顶栏一键直切「▶ 基准实测回放」与「● 实时摄像头推理」
  function syncCarModeUI() {
    syncVision();
    const inCam = state.carMode === "camera";
    if (inCam && (playbackReview.auto || playbackReview.running || (consent.open && consent.dataset.source === "video"))) {
      stopVideoReview();
    }
    syncVideoReview();
    document.querySelectorAll("#car-mode-nav [data-car-mode]").forEach((btn) => {
      btn.dataset.active = String(btn.dataset.carMode === state.carMode);
    });
    if (el("clip-strip")) el("clip-strip").hidden = inCam;
    if (el("car-cam-banner")) el("car-cam-banner").hidden = !inCam;
    if (el("timeline-playback-box")) el("timeline-playback-box").hidden = inCam;
    if (el("live-hw-strip")) el("live-hw-strip").hidden = !inCam;
    if (el("btn-car-live-pause")) {
      el("btn-car-live-pause").textContent = state.liveRunning ? "暂停定格" : "继续实时推理";
    }
  }

  function switchCarMode(mode) {
    if (mode === "camera" && !state.captureEnabled) {
      state.carMode = "playback";
      syncCarModeUI();
      if (state.captureCapabilityKnown) {
        toast("仅本地连接树莓派的终端开放实时摄像头抓拍", "warning");
      }
      return;
    }
    state.carMode = mode === "camera" ? "camera" : "playback";
    syncCarModeUI();
    if (state.carMode === "camera") {
      video.pause();
      const camMatch = (state.cameraLabel || "").match(/\/dev\/video\d+/);
      const camNode = camMatch ? camMatch[0] : "/dev/video0";
      el("clip-tag-label").textContent = `树莓派 5 本机摄像头 (${camNode}) · 六模型边缘端实时流`;
      startLiveContinuousLoop();
    } else {
      stopLiveLoop(true);
      exitLiveSnapshotView();
      syncVideoReview();
      if (state.currentClip) {
        el("clip-tag-label").textContent = `${state.currentClip.title} · ${state.currentClip.tag}`;
      }
    }
  }

  function applyCaptureCapability(enabled) {
    state.captureCapabilityKnown = true;
    state.captureEnabled = Boolean(enabled);
    const piTabBtn = document.querySelector('[data-tool-tab="pi"]');
    if (piTabBtn) {
      piTabBtn.hidden = !state.captureEnabled;
      if (!state.captureEnabled && piTabBtn.getAttribute("aria-selected") === "true") {
        switchToolTab("upload");
      }
    }
    const carCamBtn = document.querySelector('#car-mode-nav [data-car-mode="camera"]');
    if (carCamBtn) {
      carCamBtn.hidden = !state.captureEnabled;
    }
    const badge = el("device-badge");
    if (badge) {
      badge.style.cursor = state.captureEnabled ? "pointer" : "default";
      badge.title = state.captureEnabled
        ? "点击切换树莓派实时推理"
        : "当前未接入本地树莓派（仅开放基准回放与视频上传推理）";
    }
    if (!state.captureEnabled && state.carMode === "camera") {
      switchCarMode("playback");
    }
  }

  document.querySelectorAll("#car-mode-nav [data-car-mode]").forEach((btn) => {
    btn.addEventListener("click", () => switchCarMode(btn.dataset.carMode));
  });

  el("device-badge").addEventListener("click", () => {
    if (!state.captureEnabled) {
      return;
    }
    if (state.terminalMode === "car_screen") {
      switchCarMode(state.carMode === "camera" ? "playback" : "camera");
      return;
    }
    switchSpace("collab");
    switchToolTab("pi");
  });

  // 研发中心子工具页签切换
  function switchToolTab(target) {
    document.querySelectorAll("[data-tool-tab]").forEach((t) => {
      t.setAttribute("aria-selected", String(t.dataset.toolTab === target));
    });
    el("tool-panel-upload").hidden = target !== "upload";
    el("tool-panel-eval").hidden = target !== "eval";
    if (el("tool-panel-spec")) el("tool-panel-spec").hidden = target !== "spec";
    el("tool-panel-pi").hidden = target !== "pi";
  }

  document.querySelectorAll("[data-tool-tab]").forEach((tab) => {
    tab.addEventListener("click", () => switchToolTab(tab.dataset.toolTab));
  });

  // 左右席位镜像、实景人体骨架与原片参考角标开关
  el("tog-flip").addEventListener("change", () => {
    endVision();
    resetClipReview();
    state.flipSeats = el("tog-flip").checked;
    stageRenderer.setOptions({ flip: state.flipSeats });
    twinRenderer.setFlip(state.flipSeats);
    renderTimelineHeatmap();
    renderAlertJumpPills();
    if (state.liveEventSource && state.liveRunning) {
      closeLiveEventSource();
      attachLiveEventSource(state.liveRunEpoch);
    }
    renderActiveFrame();
    if (liveImg.hidden) runCopilotAnalysis();
  });

  if (el("tog-skeleton")) {
    stageRenderer.setOptions({ showSkeleton: el("tog-skeleton").checked });
    el("tog-skeleton").addEventListener("change", () => {
      stageRenderer.setOptions({ showSkeleton: el("tog-skeleton").checked });
      renderActiveFrame();
    });
  }

  el("tog-refbox").addEventListener("change", () => {
    stageRenderer.setOptions({ showRefBoxes: el("tog-refbox").checked });
    renderActiveFrame();
  });

  function findFrameIndexByTime(frames, t) {
    if (!frames || !frames.length) return 0;
    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (frames[mid].time <= t + 0.005) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function formatSec(s) {
    return Number(s || 0).toFixed(2).padStart(5, "0") + "s";
  }

  function renderActiveFrame() {
    if (state.liveFrame && !liveImg.hidden) {
      stageRenderer.render(state.liveFrame, state.livePoseSize, true);
      twinRenderer.setFlip(false);
      twinRenderer.setFrame(state.liveFrame, true);
      updateTelemetryUI(state.liveFrame, 0, 1, "实机直推", true);
      return;
    }
    const clip = state.currentClip;
    if (!clip || !clip.frames || !clip.frames.length) {
      stageRenderer.clear();
      return;
    }
    const idx = Math.max(0, Math.min(state.currentFrameIdx, clip.frames.length - 1));
    const frame = clip.frames[idx];
    twinRenderer.setFlip(state.flipSeats);
    stageRenderer.render(frame, clip.pose_size, false);
    twinRenderer.setFrame(frame);
    updateTelemetryUI(frame, idx, clip.frames.length, `${clip.fps} FPS`, false);

    observePlayback(idx);
    const dur = Math.max(clip.duration || video.duration || 1, 0.01);
    const pct = Math.min(100, Math.max(0, (frame.time / dur) * 100));
    el("timeline-playhead").style.left = `${pct.toFixed(2)}%`;
    el("timeline-readout").textContent =
      `帧 ${String(idx + 1).padStart(4, "0")} / ${String(clip.frames.length).padStart(4, "0")} · ${formatSec(frame.time)} / ${formatSec(dur)}`;
  }

  function updateTelemetryUI(frame, idx, totalFrames, fpsLabel, preFlipped = false) {
    const flip = preFlipped ? false : state.flipSeats;
    const drvKey = flip ? "codriver" : "driver";
    const codKey = flip ? "driver" : "codriver";

    const drvPresent = Boolean(frame[`${drvKey}_present`]);
    const codPresent = Boolean(frame[`${codKey}_present`]);
    const drvBelt = frame[`${drvKey}_belt_status`] || "unknown";
    const codBelt = frame[`${codKey}_belt_status`] || "unknown";
    const handAlert = Boolean(frame[`${drvKey}_hand_raised`]);
    const waistWarn = (drvPresent && drvBelt === "waist_only") || (codPresent && codBelt === "waist_only");
    const unfastenedWarn = (drvPresent && drvBelt === "unfastened") || (codPresent && codBelt === "unfastened");

    // 1. 严格仅统计前排双席 (0 / 2, 1 / 2, 2 / 2)
    const frontCount = Number(drvPresent) + Number(codPresent);
    el("kpi-occupants").textContent = `${frontCount} / 2`;
    el("kpi-occupants-sub").textContent = `${drvPresent ? "主驾在位" : "主驾空"} · ${codPresent ? "副驾在位" : "副驾空"}`;

    // 2. 前排安全带稳态
    if (!drvPresent && !codPresent) {
      el("kpi-belt").textContent = "空座待机";
      el("kpi-belt").style.color = "var(--tanwei-color-text-secondary)";
    } else if (unfastenedWarn) {
      el("kpi-belt").textContent = "未系安全带";
      el("kpi-belt").style.color = "var(--tanwei-color-danger)";
    } else if (waistWarn) {
      el("kpi-belt").textContent = "仅系腰带异常";
      el("kpi-belt").style.color = "var(--tanwei-color-aurum-bright)";
    } else if ((drvPresent && drvBelt !== "fastened") || (codPresent && codBelt !== "fastened")) {
      el("kpi-belt").textContent = "安全带待确认";
      el("kpi-belt").style.color = "var(--tanwei-color-text-secondary)";
    } else {
      el("kpi-belt").textContent = "全部规范锁止";
      el("kpi-belt").style.color = "var(--tanwei-color-success)";
    }

    // 3. 主驾握盘态势
    const tiltDeg = Math.abs(twinRenderer.driverFilter.spineDeg || 0).toFixed(2);
    if (handAlert) {
      el("kpi-gesture").textContent = "危险抬手告警";
      el("kpi-gesture").style.color = "var(--tanwei-color-danger)";
      const sidePrefix = frame[`${drvKey}_hand_side`] === "both" ? "双手抬起" : "检测到抬手";
      el("kpi-gesture-sub").textContent = `${sidePrefix} · 倾角 ${tiltDeg}°`;
    } else {
      el("kpi-gesture").textContent = drvPresent ? "未触发抬手告警" : "无人待机";
      el("kpi-gesture").style.color = "var(--tanwei-color-text-primary)";
      el("kpi-gesture-sub").textContent = drvPresent ? `脊柱倾角 ${tiltDeg}°` : "静默巡检";
    }

    if (!preFlipped) {
      const padW = Math.max(3, String(totalFrames).length);
      el("kpi-fps").textContent = fpsLabel;
      el("kpi-frame-sub").textContent = `帧 ${String(idx + 1).padStart(padW, "0")} / ${String(totalFrames).padStart(padW, "0")}`;
    }

    // 视口边框与极简浮标
    const vp = el("viewport-frame");
    const tf = el("twin-frame");
    const banner = el("hud-banner");
    if (handAlert) {
      vp.dataset.alert = "danger";
      tf.dataset.alert = "danger";
      banner.hidden = false;
      banner.dataset.level = "danger";
      banner.textContent = "主驾抬手告警";
    } else if (unfastenedWarn || waistWarn) {
      vp.dataset.alert = "none";
      tf.dataset.alert = "none";
      banner.hidden = false;
      banner.dataset.level = "warning";
      const seatWarnings = [];
      for (const [seat, present, belt] of [["主驾", drvPresent, drvBelt], ["副驾", codPresent, codBelt]]) {
        if (present && belt === "unfastened") seatWarnings.push(seat + "未系安全带");
        if (present && belt === "waist_only") seatWarnings.push(seat + "仅系腰带");
      }
      banner.textContent = seatWarnings.join(" · ");
    } else {
      vp.dataset.alert = "none";
      tf.dataset.alert = "none";
      banner.hidden = true;
    }

    runCopilotAnalysis();
  }

  function activeHandIntervals(clip) {
    return (state.flipSeats ? clip.mirrored_hand_intervals : clip.hand_intervals) || [];
  }

  function renderTimelineHeatmap() {
    const heat = el("timeline-heat");
    heat.innerHTML = "";
    const clip = state.currentClip;
    if (!clip) return;
    const dur = Math.max(clip.duration || 1, 0.01);

    const addSeg = (start, end, kind) => {
      const left = Math.max(0, Math.min(100, (start / dur) * 100));
      const width = Math.max(0.6, Math.min(100 - left, ((end - start) / dur) * 100));
      const div = document.createElement("div");
      div.className = "heat-seg";
      div.dataset.kind = kind;
      div.style.left = `${left.toFixed(2)}%`;
      div.style.width = `${width.toFixed(2)}%`;
      heat.appendChild(div);
    };

    (clip.belt_intervals || []).forEach((iv) => addSeg(iv.start_time, iv.end_time, "belt_warn"));
    activeHandIntervals(clip).forEach((iv) => addSeg(iv.start_time, iv.end_time, "hand_alert"));
    (state.gtIntervals || []).forEach((iv) => addSeg(iv.start, iv.end, "gt_hand"));
    const vMarks = clip.vision_marks && clip.vision_marks[Number(state.flipSeats)];
    if (Array.isArray(vMarks) && clip.frames) {
      vMarks.forEach((mIdx) => {
        const mf = clip.frames[mIdx];
        if (mf) addSeg(Math.max(0, mf.time - 0.12), Math.min(dur, mf.time + 0.30), "vision_mark");
      });
    }
  }

  function renderAlertJumpPills() {
    const box = el("alert-jump-pills");
    box.innerHTML = "";
    const clip = state.currentClip;
    if (!clip) return;
    // 重建完整列表，避免原片的前 24 条事件截断副驾或较晚的系带提醒。
    const hands = activeHandIntervals(clip).map(iv => ({
      time: iv.start_time, end_time: iv.end_time, frame_index: iv.start_index,
      level: "danger", title: "主驾抬手脱离方向盘告警"
    }));
    const belts = (clip.belt_intervals || []).filter(iv => iv.duration >= 0.4).map(iv => ({
      time: iv.start_time, end_time: iv.end_time, frame_index: iv.start_index,
      level: "warning", title: "前排安全带未规范系好"
    }));
    state.playbackEvents = [...hands, ...belts].sort((a, b) => a.time - b.time);
    state.playbackEvents.slice(0, 4).forEach((ev) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "jump-pill";
      btn.dataset.level = ev.level;
      const shortTitle = ev.level === "danger" ? "抬手告警" : "系带提醒";
      btn.textContent = `${shortTitle} ${formatSec(ev.time)} ↗`;
      btn.addEventListener("click", () => {
        exitLiveSnapshotView();
        seekToFrameIndex(ev.frame_index);
      });
      box.appendChild(btn);
    });
    const vMarks = clip.vision_marks && clip.vision_marks[Number(state.flipSeats)];
    if (Array.isArray(vMarks) && clip.frames) {
      vMarks.slice(0, 2).forEach((mIdx) => {
        const mf = clip.frames[mIdx];
        if (!mf) return;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "jump-pill";
        btn.dataset.level = "vision";
        btn.title = "跳转至千问双帧多模态视觉复核候选触发时刻";
        btn.textContent = `◈ 视觉候选 ${formatSec(mf.time)} ↗`;
        btn.addEventListener("click", () => {
          exitLiveSnapshotView();
          seekToFrameIndex(mIdx);
          if (playbackReview.auto && !playbackReview.running) {
            reviewVideo(mIdx, true);
          }
        });
        box.appendChild(btn);
      });
    }
  }

  function seekToFrameIndex(targetIdx) {
    const clip = state.currentClip;
    if (!clip || !clip.frames || !clip.frames.length) return;
    const clamped = Math.max(0, Math.min(targetIdx, clip.frames.length - 1));
    state.currentFrameIdx = clamped;
    video.pause();
    el("btn-play").textContent = "播放";
    video.currentTime = clip.frames[clamped].time;
    renderActiveFrame();
  }

  async function selectClip(clipId) {
    resetCue();
    cueLoading = true;
    resetClipReview();
    exitLiveSnapshotView();
    const reqToken = ++state.selectToken;
    ++summaryRequest;
    state.currentEval = null;
    el("gt-editor").disabled = true;
    el("tog-flip").disabled = false;
    el("ev-current").disabled = true;
    el("gt-saved-hint").textContent = "当前片段真值加载中…";
    el("ev-scope-note").textContent = "正在加载…";
    document.querySelectorAll(".eval-stat-num").forEach(node => { node.textContent = "—"; });
    detailButtons.forEach(btn => { btn.disabled = true; });
    showDetail(null);
    const meta = state.clips.find((c) => c.id === clipId);

    document.querySelectorAll(".clip-chip").forEach((c) => {
      c.dataset.active = String(c.dataset.clipId === clipId);
    });
    if (el("eval-clip-select").value !== clipId) {
      el("eval-clip-select").value = clipId;
    }

    // 毫秒级并行预热：在等待帧序列 JSON 的同时，立即启动 faststart 视频流首帧加载
    video.pause();
    el("btn-play").textContent = "播放";
    if (meta && meta.video_url && video.dataset.clipId !== clipId) {
      video.dataset.clipId = clipId;
      video.src = meta.video_url;
      video.playbackRate = Number(el("speed-select").value || 1);
      video.load();
      el("clip-tag-label").textContent = `${meta.title} · ${meta.tag || "实测片段"}`;
      el("timeline-readout").textContent = "正在同步高帧率感知序列…";
    }

    let payload = state.clipCache[clipId];
    if (!payload) {
      let resp;
      try {
        resp = await apiFetch(`/api/clips/${encodeURIComponent(clipId)}?v=trace1`);
      } catch (_) {
        return;
      }
      if (reqToken !== state.selectToken) return;
      if (!resp.ok) {
        toast("加载视频帧数据失败", "danger");
        return;
      }
      payload = await resp.json();
      state.clipCache[clipId] = payload;
    }
    if (reqToken !== state.selectToken) return;

    state.currentClip = payload;
    cueLoading = false;
    state.currentFrameIdx = 0;
    state.flipSeats = Boolean(payload.default_flip_seats);
    syncVideoReview();
    el("tog-flip").checked = state.flipSeats;
    stageRenderer.resetSmoothing();
    stageRenderer.setOptions({ flip: state.flipSeats });
    twinRenderer.setFlip(state.flipSeats);
    twinRenderer.driverFilter.reset();
    twinRenderer.codriverFilter.reset();

    el("clip-tag-label").textContent = `${payload.title} · ${payload.tag}`;

    if (video.dataset.clipId !== clipId) {
      video.dataset.clipId = clipId;
      video.src = payload.video_url;
      video.playbackRate = Number(el("speed-select").value || 1);
      video.load();
    } else {
      try {
        video.currentTime = 0;
      } catch (_) {}
    }

    state.gtIntervals = [];
    renderGtIntervalPills();
    renderTimelineHeatmap();
    renderAlertJumpPills();
    renderActiveFrame();

    // 评测真值与大模型语音播报走后台非阻塞加载，绝不拖慢视频首帧与数字孪生响应
    loadEvalForClip(clipId);
    runCopilotAnalysis();
  }

  function renderClipSelectors() {
    const strip = el("clip-strip");
    const sel = el("eval-clip-select");
    strip.innerHTML = "";
    sel.innerHTML = "";

    state.clips.forEach((c) => {
      const isVisionShowcase = c.source === "uploaded" || /^up_team_|手机|贴耳|喝水|饮水|托头|进食|吸烟/.test(`${c.id} ${c.title}`);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clip-chip";
      btn.dataset.clipId = c.id;
      btn.dataset.clipGroup = isVisionShowcase ? "vision" : "baseline";
      btn.dataset.active = String(state.currentClip && state.currentClip.id === c.id);
      const dot = c.hand_alert_count > 0
        ? '<span class="clip-chip-dot" title="含危险手势告警区间"></span>'
        : (isVisionShowcase ? '<span class="clip-chip-dot" data-kind="vision" title="含千问多模态视觉复核候选点"></span>' : "");
      const vBadge = isVisionShowcase ? '<span class="clip-vision-tag">视觉</span>' : "";
      btn.innerHTML = `${dot}<span>${escHtml(c.title)}</span>${vBadge}<span style="opacity:0.62;font-family:var(--tanwei-font-mono);">${c.duration}s</span>`;
      btn.addEventListener("click", () => selectClip(c.id));
      strip.appendChild(btn);

      const opt = document.createElement("option");
      opt.value = c.id;
      opt.textContent = `${isVisionShowcase ? "[千问视觉] " : ""}${c.title} (${c.duration}s · ${c.frame_count}帧)`;
      sel.appendChild(opt);
    });
  }

  el("eval-clip-select").addEventListener("change", (e) => {
    if (e.target.value) selectClip(e.target.value);
  });
  el("btn-jump-demo-clip").addEventListener("click", () => {
    switchSpace("demo");
  });

  async function refreshClipList(selectId) {
    const resp = await apiFetch("/api/clips");
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.terminal_mode) {
      applyTerminalMode(data.terminal_mode);
    }
    if (typeof data.capture_enabled === "boolean") {
      applyCaptureCapability(data.capture_enabled);
    }
    state.clips = data.clips || [];
    renderClipSelectors();
    const target = selectId || (state.clips[0] && state.clips[0].id);
    if (target) {
      await selectClip(target);
    }
  }

  // 视频播放时钟同步
  function syncFromVideoClock() {
    const clip = state.currentClip;
    if (clip && clip.frames && clip.frames.length && liveImg.hidden) {
      state.currentFrameIdx = findFrameIndexByTime(clip.frames, video.currentTime);
      renderActiveFrame();
    }
    if (!video.paused && !video.ended) {
      requestAnimationFrame(syncFromVideoClock);
    }
  }

  video.addEventListener("loadedmetadata", () => {
    if (video.paused && video.currentTime === 0) {
      try {
        video.currentTime = 0.02;
      } catch (_) {}
    }
  });
  video.addEventListener("loadeddata", () => renderActiveFrame());
  video.addEventListener("timeupdate", () => {
    if (video.paused) syncFromVideoClock();
  });
  video.addEventListener("waiting", () => {
    if (!video.paused) el("btn-play").textContent = "缓冲中…";
  });
  video.addEventListener("playing", () => {
    el("btn-play").textContent = "暂停";
    requestAnimationFrame(syncFromVideoClock);
  });
  video.addEventListener("play", () => {
    el("btn-play").textContent = "暂停";
    requestAnimationFrame(syncFromVideoClock);
  });
  video.addEventListener("pause", () => {
    el("btn-play").textContent = "播放";
  });
  video.addEventListener("ended", () => {
    el("btn-play").textContent = "播放";
  });
  window.addEventListener("resize", () => renderActiveFrame());

  el("btn-play").addEventListener("click", () => {
    exitLiveSnapshotView();
    if (video.paused) {
      el("btn-play").textContent = video.readyState >= 2 ? "暂停" : "缓冲中…";
      const p = video.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    } else {
      video.pause();
    }
  });
  el("btn-prev-frame").addEventListener("click", () => {
    exitLiveSnapshotView();
    seekToFrameIndex(state.currentFrameIdx - 1);
  });
  el("btn-next-frame").addEventListener("click", () => {
    exitLiveSnapshotView();
    seekToFrameIndex(state.currentFrameIdx + 1);
  });
  el("speed-select").addEventListener("change", (e) => {
    video.playbackRate = Number(e.target.value || 1);
  });
  el("btn-next-alert").addEventListener("click", () => {
    const clip = state.currentClip;
    if (!clip) return;
    const evs = state.playbackEvents;
    if (!evs.length) {
      const vMarks = clip.vision_marks && clip.vision_marks[Number(state.flipSeats)];
      if (Array.isArray(vMarks) && vMarks.length) {
        const nextMark = vMarks.find((idx) => idx > state.currentFrameIdx) ?? vMarks[0];
        exitLiveSnapshotView();
        seekToFrameIndex(nextMark);
        if (playbackReview.auto && !playbackReview.running) reviewVideo(nextMark, true);
        return;
      }
      toast("当前片段全程平稳无告警区间", "info");
      return;
    }
    const next = evs.find(e => e.frame_index > state.currentFrameIdx) || evs[0];
    exitLiveSnapshotView();
    seekToFrameIndex(next.frame_index);
    runCopilotAnalysis();
  });

  window.addEventListener("keydown", (e) => {
    if (state.space !== "demo") return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekToFrameIndex(state.currentFrameIdx - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekToFrameIndex(state.currentFrameIdx + 1);
    } else if (e.key === " ") {
      e.preventDefault();
      if (video.paused) video.play();
      else video.pause();
    }
  });

  const track = el("timeline-track");
  let draggingTimeline = false;
  function scrubByClientX(clientX) {
    const clip = state.currentClip;
    if (!clip || !clip.frames || !clip.frames.length) return;
    exitLiveSnapshotView();
    const rect = track.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(rect.width, 1)));
    const targetTime = ratio * (clip.duration || video.duration || 1);
    const idx = findFrameIndexByTime(clip.frames, targetTime);
    seekToFrameIndex(idx);
  }
  track.addEventListener("pointerdown", (e) => {
    draggingTimeline = true;
    track.setPointerCapture(e.pointerId);
    scrubByClientX(e.clientX);
  });
  track.addEventListener("pointermove", (e) => {
    if (draggingTimeline) scrubByClientX(e.clientX);
  });
  track.addEventListener("pointerup", () => {
    draggingTimeline = false;
  });

  // 大模型组端云协同主动关怀、全息浮层介入与多轮问答复盘
  let analysisRequest = 0;
  let cueLoading = false;
  let cueState;
  let stageBriefSeq = 0;
  let carInlineSeq = 0;
  let carInlinePinned = false;
  let lastBroadcastText = "";

  function syncStageCopilotButtons(disabled) {
    askButton.disabled = disabled;
    if (el("btn-stage-open-qa")) el("btn-stage-open-qa").disabled = disabled;
    if (el("btn-stage-ai-brief")) el("btn-stage-ai-brief").disabled = disabled;
    if (el("btn-car-open-full-qa")) el("btn-car-open-full-qa").disabled = disabled;
    document.querySelectorAll(".car-ask-btn[data-car-ask-mode], .web-demo-chip").forEach((b) => {
      b.disabled = disabled;
    });
  }

  function syncCopilotDashboards({ route = "local", cloudText = "", guardText = "", timing = "", readout = "", forceReadout = false }) {
    const deck = el("car-copilot-deck");
    const strip = el("car-route-strip");
    if (deck) deck.dataset.route = route;
    if (strip) strip.dataset.route = route;
    if (cloudText && el("car-route-cloud")) el("car-route-cloud").textContent = cloudText;
    if (guardText && el("car-route-guard")) el("car-route-guard").textContent = guardText;
    if (timing && el("car-copilot-timing")) el("car-copilot-timing").textContent = timing;
    if (readout && el("car-copilot-readout") && (forceReadout || !carInlinePinned)) {
      el("car-copilot-readout").textContent = readout;
    }
    const webLlm = el("web-tier-llm");
    if (webLlm) {
      webLlm.dataset.route = route;
      const pill = el("web-llm-pill");
      if (pill) {
        pill.dataset.tone = route === "qwen" ? "teal" : (route === "cpa" || route === "fallback" ? "gold" : "");
        if (timing && route !== "local") pill.textContent = timing;
        else if (cloudText) pill.textContent = cloudText.replace(/^②\s*/, "");
      }
      if (readout && forceReadout && el("web-llm-desc")) {
        el("web-llm-desc").textContent = readout;
      }
    }
  }

  function speakOnDemand(text) {
    if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) {
      toast("当前浏览器环境不支持 Web Speech 语音合成", "warning");
      return;
    }
    if (window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      if (el("btn-stage-tts")) el("btn-stage-tts").textContent = "▸ 播报";
      return;
    }
    const content = (text || lastBroadcastText || el("copilot-label")?.textContent || "").trim();
    if (!content) return;
    const utter = new SpeechSynthesisUtterance(content);
    utter.lang = "zh-CN";
    if (el("btn-stage-tts")) el("btn-stage-tts").textContent = "■ 停止";
    utter.onend = utter.onerror = () => {
      if (el("btn-stage-tts")) el("btn-stage-tts").textContent = "▸ 播报";
    };
    window.speechSynthesis.speak(utter);
  }

  function showTwinHud({ stateName = "ok", model = "Qwen3.7-Flash 主动介入", verify = "事实一致性核验 ✓", latency = "", text = "" }) {
    const hud = el("twin-ai-hud");
    if (!hud) return;
    hud.hidden = false;
    hud.dataset.state = stateName;
    if (el("twin-ai-model")) el("twin-ai-model").textContent = model;
    if (el("twin-ai-verify")) {
      el("twin-ai-verify").hidden = !verify;
      el("twin-ai-verify").textContent = verify;
    }
    if (el("twin-ai-latency")) el("twin-ai-latency").textContent = latency;
    if (el("twin-ai-text")) el("twin-ai-text").textContent = text;
    if (text && stateName !== "loading") {
      lastBroadcastText = text;
    }
    const isCpa = /CPA/.test(model) || /CPA/.test(latency);
    const route = stateName === "ok" ? (isCpa ? "cpa" : "qwen") : (stateName === "fallback" ? "fallback" : "qwen");
    carInlinePinned = stateName !== "idle";
    syncCopilotDashboards({
      route,
      cloudText: stateName === "loading" ? "② 云端研判中…" : (stateName === "ok" ? `② ${isCpa ? "CPA 备用" : "Qwen3.7"}` : "② 云端回退"),
      guardText: stateName === "ok" ? "③ 事实核验 ✓" : "③ 本地兜底 ✓",
      timing: latency || (stateName === "loading" ? "请求中…" : ""),
      readout: text ? `${model}：${text}` : "",
      forceReadout: true
    });
  }

  function hideTwinHud() {
    ++stageBriefSeq;
    const hud = el("twin-ai-hud");
    if (hud) {
      hud.hidden = true;
      hud.dataset.state = "idle";
    }
  }

  function resetCue() {
    if (panel.open) panel.close();
    ++carInlineSeq;
    carInlinePinned = false;
    clearIntervention();
    syncStageCopilotButtons(true);
    ++analysisRequest;
    clearTimeout(cueState?.retryTimer);
    cueState = null;
    window.speechSynthesis?.cancel();
    if (el("btn-stage-tts")) el("btn-stage-tts").textContent = "▸ 播报";
    if (el("voice-strip")) el("voice-strip").dataset.risk = "normal";
    for (const id of ["copilot-label", "copilot-voice", "copilot-provider"]) el(id).textContent = "";
  }

  // Keep independent belt episodes. An unknown observation ends the old episode.
  function observeCue(f, driver, passenger) {
    const kinds = [];
    if (f[driver + "_present"] && f[driver + "_hand_raised"]) kinds.push("hand");
    for (const [seat, raw] of [["driver", driver], ["codriver", passenger]]) {
      const belt = f[raw + "_belt_status"];
      if (f[raw + "_present"] && (belt === "unfastened" || belt === "waist_only")) {
        kinds.push(seat + "_" + belt);
      }
    }
    const { active, events } = cueState;
    for (const [kind, event] of active) {
      if (!kinds.includes(kind)) {
        event.end = f.time;
        active.delete(kind);
      }
    }
    for (const kind of kinds) {
      if (active.has(kind)) continue;
      const event = { kind, start: f.time };
      active.set(kind, event);
      events.push(event);
    }
    return kinds.map(kind => kind + "@" + active.get(kind).start).join("|");
  }

  function nextCue(manual) {
    const live = !liveImg.hidden;
    const frames = state.currentClip?.frames;
    const index = live ? state.liveSeq : state.currentFrameIdx;
    const f = live ? state.liveFrame : frames?.[index];
    if (!f || (!live && cueLoading)) return;
    const source = (live ? "live" + state.liveRunEpoch : "clip" + state.selectToken) + ":" + state.flipSeats;
    if (source !== cueState?.source || index < cueState.index || f.time < cueState.time) {
      resetCue();
      cueState = { source, index: -1, active: new Map(), events: [], visionRefs: new Set(), risk: "" };
    }
    const s = cueState;
    const flip = !live && state.flipSeats;
    const d = flip ? "codriver" : "driver";
    const p = flip ? "driver" : "codriver";
    if (!live) {
      for (let i = s.index + 1; i < index; ++i) observeCue(frames[i], d, p);
    }
    const risk = observeCue(f, d, p);
    s.index = index;
    s.time = f.time;
    const key = [risk, f[d + "_present"], f[p + "_present"], f[d + "_belt_status"],
      f[p + "_belt_status"], f[d + "_hand_side"], f[p + "_babyseat_present"]].join(":");
    if (!manual && key === s.key) return;
    clearTimeout(s.retryTimer);
    if (risk !== s.risk) {
      carInlinePinned = false;
      if (!s.visualAlert) clearIntervention();
      window.speechSynthesis?.cancel();
      if (el("btn-stage-tts")) el("btn-stage-tts").textContent = "▸ 播报";
    }
    // An ending episode can change the risk set without starting a new alert.
    s.pendingAlert = [...s.active.values()].some(e => !s.announced?.has(e));
    s.risk = risk;
    s.key = key;
    return { alert: s.pendingAlert, manual, events: s.events.slice(-5).map(e => ({ ...e })) };
  }

  async function runCopilotAnalysis(event, attempt = 0) {
    const cue = nextCue(event?.type === "click");
    if (!cue) return;
    const request = ++analysisRequest;
    const requestedToken = copilotToken;
    const started = performance.now();
    const live = !liveImg.hidden && state.liveFrame;
    const frame = live
      ? state.liveFrame
      : (state.currentClip && state.currentClip.frames && state.currentClip.frames[state.currentFrameIdx]);
    if (!frame) return;
    let res;
    try {
      const resp = await apiFetch("/api/copilot/analyze", {
        signal: AbortSignal.timeout(4000),
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "local",
          frame,
          flip_seats: live ? false : state.flipSeats,
          ...(Number.isFinite(frame.time) ? { recent_events: cue.events } : {
          recent_events: live ? [] : state.playbackEvents.slice(0, 24)
          })
        })
      });
      if (!resp.ok) throw Error("local analysis unavailable");
      res = await resp.json();
    } catch (_) {
      if (request !== analysisRequest || !cueState) return;
      // Retry only the free local state request, never an explanation or a paid question.
      const delays = [450, 1200, 3000];
      if (attempt < delays.length) {
        el("copilot-provider").textContent = "本地分析暂不可用，正在重试";
        cueState.retryTimer = setTimeout(() => {
          if (request !== analysisRequest || !cueState) return;
          cueState.key = null;
          runCopilotAnalysis(undefined, attempt + 1);
        }, delays[attempt]);
      } else {
        el("copilot-provider").textContent = "本地分析暂不可用，请手动重试";
      }
      return;
    }
    try {
      if (request !== analysisRequest) return;
      const riskLevel = res.risk_level || "normal";
      if (el("voice-strip")) el("voice-strip").dataset.risk = riskLevel;
      el("copilot-label").textContent = res.risk_label || "态势平稳";
      el("copilot-label").style.color =
        riskLevel === "danger"
          ? "var(--tanwei-color-danger)"
          : (riskLevel === "warning" ? "var(--tanwei-color-aurum-bright)" : "var(--tanwei-color-success)");
      if (requestedToken === copilotToken) {
        if (res.session_expired) switchCredential("offline", "", "个人连接已失效，请重新设置");
        else configureAssistant(res.demo_mode, res.qa_configured, res.timeline_enabled, res.brief_enabled, res.model_label, res.fallback_label);
      }
      const provBadge = el("copilot-provider");
      const localElapsed = durationText(performance.now() - started);
      provBadge.dataset.tier = "local";
      provBadge.textContent = "本地规则 · 请求 " + localElapsed;
      provBadge.title = "当前提醒由本地规则生成，耗时包含网络往返";
      if (el("web-edge-latency")) el("web-edge-latency").textContent = "本地规则 · " + localElapsed;
      if (el("web-edge-desc")) {
        const reasonSummary = (res.reasons || []).slice(0, 3).join(" · ");
        el("web-edge-desc").textContent = reasonSummary
          ? `${res.risk_label || "态势平稳"}：${reasonSummary}`
          : "在位检出 · 安全带 7 帧加权三态锁止 · 0.25s 离盘门控与刚体防抖骨骼实时运行中。";
      }
      if (!carInlinePinned) {
        const llmOn = Boolean(res.qa_configured && copilotToken !== "offline");
        const localReadout = [
          res.risk_label || "座舱态势平稳",
          res.voice_prompt ? `播报“${res.voice_prompt}”` : ((res.reasons || [])[0] || "双席姿态与安全带伴随监测正常"),
          (res.actions || [])[0] || "可点下方按钮免弹窗实时追问"
        ].filter(Boolean).join(" · ");
        syncCopilotDashboards({
          route: "local",
          cloudText: llmOn ? `② ${(res.model_label || "Qwen3.7").split("·").pop().trim()} 待命` : "② 云模型已关",
          guardText: "③ 本地规则直出",
          timing: "本地 " + localElapsed,
          readout: localReadout
        });
      }
      const voice = el("copilot-voice");
      voice.dataset.idleHint = (!frame.driver_present && !frame.codriver_present)
        ? "前排空座低功耗巡检中 · 乘员入座或触发告警时自动介入"
        : "双席姿态与安全带伴随监测正常 · 点击右侧「✨ AI 解读」或「AI 问答与复盘」交互";
      voice.textContent = res.voice_prompt ? `“${res.voice_prompt}”` : "";
      lastBroadcastText = res.voice_prompt || `${res.risk_label || "座舱态势平稳"}，${(res.reasons || []).join("，")}`;
      // Only the latest local response consumes the pending announcement.
      cueState.announced = new Set(cueState.active.values());
      voice.title = (res.reasons || []).join(" · ");
      if (cue.alert && !cue.manual && res.voice_prompt && window.speechSynthesis && window.SpeechSynthesisUtterance) {
        const speech = new SpeechSynthesisUtterance(res.voice_prompt);
        speech.lang = "zh-CN";
        window.speechSynthesis.speak(speech);
      }
      if (requestedToken === copilotToken && res.brief_enabled && res.qa_configured && cue.alert && !cue.manual &&
          res.risk_level !== "normal" && autoRemaining > 0) {
        scheduleIntervention(frame, cue, live);
      }
      // A later explanation may update the card, never speak the same warning twice.
      if (!cue.manual && !(cue.alert && res.cloud_enabled)) return;
      const reply = await apiFetch("/api/copilot/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame, flip_seats: live ? false : state.flipSeats,
          recent_events: cue.events, mode: cue.manual ? "manual" : "auto" })
      });
      if (!reply.ok) return;
      const detail = await reply.json();
      if (request !== analysisRequest) return;
      if (detail.source === "model") {
        el("copilot-provider").textContent = detail.provider;
        voice.textContent = detail.voice_prompt;
      }
      voice.title = detail.reasons.join(" · ");
      if (cue.manual && detail.review.length) {
        voice.textContent = "";
        detail.evidence.forEach((event, i) => {
          const link = document.createElement(live ? "span" : "button");
          link.textContent = detail.review[i].split(" · ")[0] + " " + formatSec(event.start);
          link.title = detail.review[i];
          if (!live) {
            link.type = "button";
            link.className = "jump-pill";
            link.onclick = () => seekToFrameIndex(findFrameIndexByTime(state.currentClip.frames, event.start));
          }
          voice.appendChild(link);
        });
      }
    } catch (_) {}
  }
  el("btn-run-copilot").addEventListener("click", runCopilotAnalysis);

  // Tab-local opt-in. Never replace the fixed warning or use the speech channel.
  let autoRemaining = 0, interventionSeq = 0;
  const explainedEpisodes = new WeakSet();
  const note = document.createElement("span");
  note.id = "copilot-intervention";
  note.hidden = true;
  el("copilot-voice").after(note);

  function clearIntervention() {
    ++interventionSeq;
    clearTimeout(cueState?.handTimer);
    if (cueState) cueState.visualAlert = false;
    note.hidden = true;
    note.textContent = "";
    hideTwinHud();
  }

  // Each completed pair is one historical point, even when it matches two labels.
  function visualEvidence(refs, clipId) {
    return refs ? { client_id: CLIENT_ID, vision_refs: [...refs], clip_id: clipId } : {};
  }

  function recordVisualReview(v) {
    if (v?.state !== "match" || !v.ref || !cueState || !state.liveRunning) return;
    const refs = cueState.visionRefs;
    if (refs.has(v.ref)) return;
    refs.add(v.ref);
    if (refs.size > 200) refs.delete(refs.values().next().value);
    if (panel.open) el("assistant-sync-now").textContent = "有新复核 · 同步";
    if (autoRemaining <= 0 || !qaConfigured || copilotToken || demoMode !== "unified") return;
    // A coincident raised arm should not consume the same explanation twice.
    const hand = cueState.active.get("hand");
    if (hand) explainedEpisodes.add(hand);
    clearTimeout(cueState.handTimer);
    requestIntervention(state.liveFrame, { events: [], visual: v }, true);
  }

  function scheduleIntervention(frame, cue, live) {
    const hand = cueState.active.get("hand");
    if (!(live ? visionMode : playbackReview.auto || playbackReview.running) || !hand || cueState.active.size !== 1) {
      requestIntervention(frame, cue, live);
      return;
    }
    // The fixed local warning is immediate. Let a pending visual result use the
    // same opt-in slot before spending it on a generic raised-hand explanation.
    const current = cueState;
    const deadline = performance.now() + 14000;
    function check() {
      if (cueState !== current || (live && !state.liveRunning) || current.active.get("hand") !== hand ||
          autoRemaining <= 0 || explainedEpisodes.has(hand)) return;
      if ((visionBusy || playbackReview.running) && performance.now() < deadline) {
        current.handTimer = setTimeout(check, 300);
      } else {
        requestIntervention(frame, cue, live);
      }
    }
    clearTimeout(current.handTimer);
    current.handTimer = setTimeout(check, 900);
  }

  async function requestIntervention(frame, cue, live) {
    const v = cue.visual;
    if (!v) {
      const active = [...cueState.active.values()];
      if (!active.some(e => !explainedEpisodes.has(e))) return;
      active.forEach(e => explainedEpisodes.add(e));
    }
    cueState.visualAlert = Boolean(v);
    const seq = ++interventionSeq;
    const started = performance.now();
    if (autoRemaining < 99) --autoRemaining;
    updateAutoBudget();
    note.hidden = false;
    note.textContent = `⚡ 正在请求 ${modelLabel} 主动介入核对本次提醒…`;
    showTwinHud({
      stateName: "loading",
      model: `${modelLabel} 正在主动介入研判…`,
      verify: v ? "引用主驾复核 #" + v.seq : "本地告警已瞬时触发 (<2ms)",
      latency: formatSec(frame.time),
      text: v ? "正在解读疑似" + v.labels.join("、") + "，无需再次上传图片。" : "正在结合当前双席姿态、安全带三态与近期时间轴证据生成安全处置建议…"
    });
    try {
      const resp = await apiFetch("/api/copilot/analyze", {
        signal: AbortSignal.timeout(20000),
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify({mode:"intervene", opt_in:true, frame,
          ...(v ? {visual_alert: true, ...visualEvidence([v.ref], live ? undefined : state.currentClip?.id)} : {}),
          flip_seats: !live && state.flipSeats, recent_events:cue.events})
      });
      if (!resp.ok) throw Error("intervention");
      const result = await resp.json();
      const a = result.intervention;
      if (seq !== interventionSeq) return;
      const timing = receipt(result, started);
      const okModel = a?.source === "model" && a.validation === "ok";
      const usedLabel = responseModel(result);
      if (v) {
        const text = a?.visual && a.text ? a.text : "疑似" + v.labels.join("、") + "，请结合实际画面核实。";
        const title = okModel ? usedLabel + " 主动解读" : "视觉复核 · 本地解读";
        note.textContent = title + " · " + text;
        note.title = note.textContent;
        showTwinHud({ stateName: okModel ? "ok" : "fallback", model: title,
          verify: "采样时刻", latency: attemptTimes(result) || timing, text });
        return;
      }
      const fallbackTxt = (result.validation_detail || fallbackReason(a?.validation)) + " · 保留本地提醒";
      note.textContent = (okModel
        ? `✨ ${usedLabel} · ${formatSec(frame.time)} 告警解读 · ${a.text}`
        : fallbackTxt) + " · " + timing;
      note.title = note.textContent;
      if (okModel) {
        if (el("copilot-provider")) {
          el("copilot-provider").dataset.tier = "cloud";
          el("copilot-provider").textContent = usedLabel + " · " + durationText(result.model_elapsed_ms ?? performance.now() - started);
          el("copilot-provider").title = timing;
        }
        showTwinHud({
          stateName: "ok",
          model: `${usedLabel} 主动安全介入`,
          verify: "已核对",
          latency: attemptTimes(result) || timing,
          text: a.text
        });
      } else {
        showTwinHud({
          stateName: "fallback",
          model: "本地规则",
          verify: "保留提醒",
          latency: attemptTimes(result) || timing,
          text: `${fallbackTxt}：${el("copilot-voice")?.textContent?.replace(/[“”]/g, "") || el("copilot-label")?.textContent || "请留意当前座舱告警"}`
        });
      }
    } catch (_) {
      if (seq === interventionSeq) {
        const timing = receipt({}, started);
        if (v) {
          note.textContent = "主驾疑似" + v.labels.join("、") + "，解读暂不可用。";
          showTwinHud({stateName: "fallback", model: "视觉复核", verify: "仅代表采样时刻",
            latency: timing, text: note.textContent});
          return;
        }
        note.textContent = "解读暂不可用 · 保留本地提醒";
        showTwinHud({
          stateName: "fallback",
          model: "云端连接超时 · 本地规则兜底",
          verify: "零中断保留本地告警",
          latency: timing,
          text: `解读暂不可用 · 保留本地提醒：${el("copilot-voice")?.textContent?.replace(/[“”]/g, "") || el("copilot-label")?.textContent || ""}`
        });
      }
    }
  }

  async function triggerStageAiBrief() {
    const live = !liveImg.hidden;
    const frame = live ? state.liveFrame : state.currentClip?.frames?.[state.currentFrameIdx];
    if (!frame || !cueState) return;
    if (!qaConfigured || copilotToken === "offline") {
      askButton.click();
      return;
    }
    const seq = ++stageBriefSeq;
    const started = performance.now();
    const events = cueState.events.slice(-5).map(e => ({ ...e }));
    const flip = !live && state.flipSeats;
    const dRole = flip ? "codriver" : "driver";
    const pRole = flip ? "driver" : "codriver";
    const hasActiveRisk = Boolean(
      (frame[dRole + "_present"] && frame[dRole + "_hand_raised"]) ||
      (frame[dRole + "_present"] && ["unfastened", "waist_only"].includes(frame[dRole + "_belt_status"])) ||
      (frame[pRole + "_present"] && ["unfastened", "waist_only"].includes(frame[pRole + "_belt_status"]))
    );
    showTwinHud({
      stateName: "loading",
      model: `${modelLabel} 正在现场解读…`,
      verify: hasActiveRisk ? "正在核验并发风险优先级" : "正在汇总当前态势与历史事件",
      latency: Number.isFinite(frame.time) ? formatSec(frame.time) : "",
      text: "正在向云端大模型提交结构化座舱遥测并执行零幻觉证据一致性校验…"
    });
    const reqBody = hasActiveRisk || !events.length
      ? { mode: "brief", question: "当前有哪些提醒？为什么需要关注？", frame, flip_seats: flip, recent_events: events, timeline: timelineEnabled ? cueState.events.map(e => ({ ...e })) : undefined }
      : { mode: "qa", question: "刚才发生了什么？当前状态如何？", frame, flip_seats: flip, recent_events: events, timeline: timelineEnabled ? cueState.events.map(e => ({ ...e })) : undefined };
    try {
      const resp = await apiFetch("/api/copilot/analyze", {
        signal: AbortSignal.timeout(20000),
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...reqBody, ...visualEvidence(live ? cueState.visionRefs : videoReferences(), live ? undefined : state.currentClip?.id) })
      });
      if (!resp.ok) throw Error("brief");
      const result = await resp.json();
      if (seq !== stageBriefSeq) return;
      const timing = receipt(result, started);
      const a = result.assistant || {};
      const isModel = a.source === "model" && a.validation === "ok";
      const usedLabel = responseModel(result);
      showTwinHud({
        stateName: isModel ? "ok" : "fallback",
        model: isModel ? `${usedLabel} 现场深度研判` : (hasActiveRisk ? "端云容灾 · 本地事实解读" : "本地实时态势摘要"),
        verify: isModel ? "已核对" : "本地依据",
        latency: attemptTimes(result) || timing,
        text: a.answer || el("copilot-label")?.textContent || "当前座舱态势平稳。"
      });
    } catch (_) {
      if (seq === stageBriefSeq) {
        const timing = receipt({}, started);
        showTwinHud({
          stateName: "fallback",
          model: "本地规则即时摘要",
          verify: "离线零中断兜底",
          latency: timing,
          text: el("copilot-voice")?.textContent?.replace(/[“”]/g, "") || "当前暂无法连接云端解读，本地监测持续保护中。"
        });
      }
    }
  }

  async function askCarConsoleInline(qMode, qText = "") {
    const live = !liveImg.hidden;
    const frame = live ? state.liveFrame : state.currentClip?.frames?.[state.currentFrameIdx];
    if (!frame || !cueState) return;
    const seq = ++carInlineSeq;
    const started = performance.now();
    carInlinePinned = true;
    const labelQ = qText || (qMode === "review" ? "刚才发生了什么？" : "当前风险优先级");
    const flip = !live && state.flipSeats;
    const events = cueState.events.slice(-5).map((e) => ({ ...e }));
    const llmOn = Boolean(qaConfigured && copilotToken !== "offline");
    syncCopilotDashboards({
      route: llmOn ? "qwen" : "local",
      cloudText: llmOn ? "② 云端解析中…" : "② 纯本地核算",
      guardText: "③ 检索证据中",
      timing: "处理中…",
      readout: `[问：${labelQ}] 正在核对前排双席遥测与历史事件时间轴…`,
      forceReadout: true
    });
    try {
      const resp = await apiFetch("/api/copilot/analyze", {
        signal: AbortSignal.timeout(20000),
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: qMode,
          question: qText,
          frame,
          flip_seats: flip,
          recent_events: events,
          timeline: timelineEnabled ? cueState.events.map((e) => ({ ...e })) : undefined,
          ...visualEvidence(live ? cueState.visionRefs : videoReferences(), live ? undefined : state.currentClip?.id)
        })
      });
      if (!resp.ok) throw Error("inline-qa");
      const result = await resp.json();
      if (seq !== carInlineSeq) return;
      const timing = receipt(result, started);
      const a = result.assistant || {};
      const okModel = a.source === "model" && a.validation === "ok";
      const isLocalFast = a.validation === "local";
      const used = responseModel(result);
      const isCpa = Boolean(result.fallback_reason) || /CPA/.test(used);
      const route = okModel ? (isCpa ? "cpa" : "qwen") : (isLocalFast || !llmOn ? "local" : "fallback");
      const ans = a.answer || el("copilot-label")?.textContent || "当前座舱态势平稳。";
      lastBroadcastText = ans;
      syncCopilotDashboards({
        route,
        cloudText: okModel ? `② ${used}` : (isLocalFast ? "② 本地事实直答" : "② 自动回退"),
        guardText: okModel ? "③ 事实核验 ✓" : "③ 本地依据 ✓",
        timing: attemptTimes(result) || timing.replace(/^总耗时\s*/, ""),
        readout: `[${labelQ}] ${ans}`,
        forceReadout: true
      });
    } catch (_) {
      if (seq === carInlineSeq) {
        syncCopilotDashboards({
          route: "fallback",
          cloudText: "② 连接超时",
          guardText: "③ 本地兜底 ✓",
          timing: durationText(performance.now() - started),
          readout: `[${labelQ}] 云端暂未响应，当前本地判定：${el("copilot-label")?.textContent || "态势平稳"}`,
          forceReadout: true
        });
      }
    }
  }

  // This panel reads a snapshot. Its responses never update the alert or TTS.
  const askButton = document.createElement("button");
  askButton.id = "copilot-open";
  askButton.className = "ctrl-btn";
  askButton.textContent = "问答与复盘";
  askButton.disabled = true;
  askButton.dataset.accent = "aurum";
  askButton.setAttribute("aria-haspopup", "dialog");
  placeAssistantButton(askButton);

  if (el("btn-stage-open-qa")) el("btn-stage-open-qa").addEventListener("click", () => askButton.click());
  if (el("btn-car-open-full-qa")) el("btn-car-open-full-qa").addEventListener("click", () => askButton.click());
  document.querySelectorAll(".car-ask-btn[data-car-ask-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      askCarConsoleInline(btn.dataset.carAskMode || "review", btn.dataset.carAskQ || "");
    });
  });
  if (el("btn-stage-ai-brief")) el("btn-stage-ai-brief").addEventListener("click", triggerStageAiBrief);
  if (el("btn-stage-tts")) el("btn-stage-tts").addEventListener("click", () => speakOnDemand());
  if (el("btn-hud-speak")) el("btn-hud-speak").addEventListener("click", () => speakOnDemand(el("twin-ai-text")?.textContent));
  if (el("btn-hud-followup")) el("btn-hud-followup").addEventListener("click", () => askButton.click());
  if (el("btn-hud-close")) el("btn-hud-close").addEventListener("click", hideTwinHud);

  const panel = document.createElement("dialog");
  panel.id = "cabin-assistant";
  panel.setAttribute("aria-labelledby", "assistant-name");
  panel.innerHTML = `
    <header>
      <svg class="assistant-mark" viewBox="0 0 44 44" width="40" height="40" aria-hidden="true">
        <path d="M4 17V9a5 5 0 0 1 5-5h8m10 0h8a5 5 0 0 1 5 5v8M4 27v8a5 5 0 0 0 5 5h8m10 0h8a5 5 0 0 0 5-5v-8" stroke="currentColor" stroke-width="1.6" fill="none"/>
        <path d="M10 20v4m6-9v14m6-19v24m6-17v10m6-7v4" stroke="currentColor" stroke-width="2.8" stroke-linecap="round"/>
      </svg>
      <div><h2 id="assistant-name">座舱 AI 问答与多轮复盘</h2><small id="assistant-source"></small></div>
      <span id="assistant-status" role="status"></span>
      <button class="ctrl-btn" id="assistant-sync-now" type="button" title="抓取最新一帧画面与事件快照">↻ 同步最新帧</button>
      <button class="ctrl-btn" id="assistant-close" type="button">关闭</button>
    </header>
    <div class="assistant-content">
    <nav aria-label="选择复盘数据">
      <button class="ctrl-btn" id="assistant-video" type="button">当前画面</button>
      <button class="ctrl-btn" id="assistant-sample" type="button" hidden>⚡ 双重告警示例 · 模拟</button>
      <div id="assistant-auto" hidden>
        <label for="assistant-budget">新告警主动介入</label>
        <select id="assistant-budget">
          <option value="0">关闭</option>
          <option value="1">仅 1 次</option>
          <option value="3">最多 3 次</option>
          <option value="5">最多 5 次</option>
          <option value="99">持续开启</option>
        </select>
        <small id="assistant-balance"></small>
      </div>
      <button class="ctrl-btn" id="assistant-cloud" type="button" role="switch" aria-label="本页云模型" aria-checked="false" hidden>大模型 · 关</button>
      <button class="ctrl-btn" id="assistant-clear" type="button" hidden>清空对话</button>
    </nav>
    <div id="assistant-grid">
      <section>
        <b class="assistant-kicker">端云协同链路与本地证据快照</b>
        <div id="assistant-pipeline" class="assistant-pipeline" data-route="local">
          <div class="pipeline-step" data-tier="edge"><b>① 本地六模型</b><span>&lt;2ms 实时感知</span></div>
          <div class="pipeline-step" data-tier="qwen"><b id="pipeline-cloud-name">② Qwen3.7</b><span>语义解析与研判</span></div>
          <div class="pipeline-step" data-tier="guard"><b>③ 证据核验</b><span>CPA容灾·零幻觉</span></div>
        </div>
        <div id="assistant-seat-cards" class="assistant-seat-cards"></div>
        <p id="assistant-label"></p>
        <small>当前判定依据</small><p id="assistant-facts"></p>
        <small>安全处置建议</small><p id="assistant-actions"></p>
      </section>
      <section id="assistant-reply" aria-live="polite">
        <div id="assistant-chat-stream" class="assistant-chat-stream"></div>
        <div id="assistant-active-card" class="assistant-active-card" data-loading="false">
          <p id="assistant-question"></p>
          <div id="assistant-meta">
            <b id="assistant-origin"></b>
            <span class="assistant-meta-right">
              <small id="assistant-time"></small>
              <button type="button" id="assistant-speak-ans" class="assistant-mini-btn" title="语音播报本条回答">▸ 播报</button>
            </span>
          </div>
          <p id="assistant-answer"></p>
          <small id="assistant-hint"></small>
          <div id="assistant-links"></div>
          <div id="assistant-followups" class="assistant-followups" hidden></div>
        </div>
      </section>
    </div>
    <footer>
      <button class="ctrl-btn" id="assistant-brief" type="button" hidden>✨ AI 解读</button>
      <button class="ctrl-btn" id="assistant-review" type="button">刚才发生了什么？</button>
      <button class="ctrl-btn" id="assistant-explain" type="button">风险原因与优先级</button>
      <button class="ctrl-btn" type="button" data-ask="主驾抬手几次？">主驾抬手几次？</button>
      <button class="ctrl-btn" type="button" data-ask="副驾情况如何？">副驾情况如何？</button>
      <button class="ctrl-btn" id="assistant-summary" type="button" hidden>完整复盘</button>
    </footer>
    <form id="assistant-form">
      <input id="assistant-input" maxlength="300" autocomplete="off" aria-label="输入问题"
        placeholder="支持多轮追问，例如：刚才谁没系安全带？ / 那副驾呢？ / 哪次持续最久？" required>
      <button class="ctrl-btn" type="submit">提问</button>
    </form>
    <small id="assistant-fallback" hidden></small>
    <div class="assistant-options">
    <details hidden id="assistant-history">
      <summary>本轮对话</summary>
      <div id="assistant-turns"></div>
    </details>
    <details hidden id="assistant-stats">
      <summary>本页端云调用统计</summary>
      <output id="assistant-counts"></output>
      <small>实时统计本地规则直答、云端大模型采用、容灾回退与隐私拦截次数及平均响应延迟。</small>
      <button class="ctrl-btn" id="assistant-export" type="button">导出统计 JSON</button>
      <button class="ctrl-btn" id="assistant-reset-stats" type="button">重置统计</button>
    </details>
    <details id="assistant-connection">
      <summary>临时换用其他个人密钥（可选 · 服务端已内置双模型，无需填写）</summary>
      <small id="assistant-builtin-tip" style="color:#81e3d3;margin-bottom:6px;" hidden>✓ 当前服务端已内置 Qwen3.7-Flash + CPA 双模型密钥，默认直接可用，无需在此填写。</small>
      <div class="connect-row" id="assistant-key-row">
        <select id="assistant-provider" aria-label="模型服务">
          <option value="qwen">百炼 · Qwen3.7-Flash</option>
          <option value="cpa">CPA · gpt-6-luna</option>
        </select>
        <input type="password" autocomplete="off" spellcheck="false" maxlength="512"
               id="assistant-secret" aria-label="个人 API Key" placeholder="粘贴所选服务的 API Key">
        <button class="ctrl-btn" id="assistant-connect" type="button">本页使用</button>
      </div>
      <small id="assistant-key-info"></small>
      <div class="connect-row">
        <button class="ctrl-btn" id="assistant-disconnect" type="button">清除并转为本地</button>
        <small id="assistant-key-feedback" role="status"></small>
      </div>
    </details>
    </div>
    <small id="assistant-notice"></small>
    </div>`;
  document.body.append(panel);
  if (el("assistant-speak-ans")) {
    el("assistant-speak-ans").onclick = () => speakOnDemand(el("assistant-answer")?.textContent);
  }
  for (const detail of panel.querySelectorAll(".assistant-options details")) {
    detail.addEventListener("toggle", () => {
      if (!detail.open || !panel.open) return;
      for (const other of panel.querySelectorAll(".assistant-options details")) {
        if (other !== detail) other.open = false;
      }
      detail.scrollIntoView({block:"nearest"});
    });
  }

  let assistantSeq = 0;
  let snapshot, sample, focus, previousIntent, demoMode, qaConfigured, timelineEnabled;
  let lastCompletedTurn = null;
  let modelLabel = "云模型";
  let sharedModel = null;
  const cloudSwitch = el("assistant-cloud");
  const contextTurns = [];

  function renderSeatCards(frame, flip) {
    const box = el("assistant-seat-cards");
    if (!box || !frame) return;
    const dKey = flip ? "codriver" : "driver";
    const pKey = flip ? "driver" : "codriver";
    const beltText = { fastened: "安全带已系好", unfastened: "未系安全带", waist_only: "仅系腰带异常", normal: "安全带已系好", unknown: "系带待确认" };
    const sideText = { left: "左手抬起", right: "右手抬起", both: "双手抬起" };
    const cards = [
      { title: "主驾席", present: frame[dKey + "_present"], belt: frame[dKey + "_belt_status"], hand: Boolean(frame[dKey + "_hand_raised"]), side: frame[dKey + "_hand_side"], isDriver: true },
      { title: "副驾席", present: frame[pKey + "_present"], belt: frame[pKey + "_belt_status"], hand: false, side: null, isDriver: false }
    ];
    box.replaceChildren(...cards.map(c => {
      const card = document.createElement("div");
      const badBelt = c.present && (c.belt === "unfastened" || c.belt === "waist_only");
      const tone = !c.present ? "empty" : (c.hand ? "danger" : (badBelt ? "warning" : "ok"));
      card.className = "seat-mini-card";
      card.dataset.tone = tone;
      const head = document.createElement("div");
      head.className = "seat-mini-head";
      const nameEl = document.createElement("span");
      nameEl.textContent = c.title;
      const pill = document.createElement("span");
      pill.className = "seat-mini-pill";
      pill.textContent = !c.present ? "空座" : (c.hand ? (sideText[c.side] || "抬手告警") : (badBelt ? (beltText[c.belt] || "系带异常") : "正常在位"));
      head.append(nameEl, pill);
      const sub = document.createElement("div");
      sub.className = "seat-mini-sub";
      if (!c.present) {
        sub.textContent = "当前未检测到乘员";
      } else {
        const bTxt = beltText[c.belt] || "系带待确认";
        const hTxt = c.isDriver ? (c.hand ? `${sideText[c.side] || "手部抬起"}告警中` : "握姿平稳") : "分区追踪正常";
        sub.textContent = `${bTxt} · ${hTxt}`;
      }
      card.append(head, sub);
      return card;
    }));
  }

  function updatePipelineRoute(result, a) {
    const pipe = el("assistant-pipeline");
    if (!pipe) return;
    if (el("pipeline-cloud-name")) {
      const attempted = result.model_attempts?.map(a => a.provider === "cpa" ? "CPA" : "千问");
      el("pipeline-cloud-name").textContent = "② " + (attempted?.length ? attempted.join(" → ") :
        a?.source === "model" ? responseModel(result) : "未调用云模型");
    }
    if (!a || a.validation === "local" || a.validation === "private_input" || a.source === "rules") {
      pipe.dataset.route = (demoMode === "unified" && a && a.validation !== "local" && a.validation !== "private_input") ? "fallback" : "local";
    } else if (result.fallback_reason || String(result.model_label || modelLabel).includes("CPA")) {
      pipe.dataset.route = "cpa";
    } else {
      pipe.dataset.route = "qwen";
    }
  }

  function buildFollowupSuggestions(result, a, input) {
    const evs = result?.evidence || input?.timeline || input?.recent_events || [];
    const hasHand = evs.some(e => e.kind === "hand") || Boolean(input?.frame?.driver_hand_raised);
    const hasBelt = evs.some(e => e.kind && e.kind !== "hand" && e.kind !== "vision");
    const suggestions = [];
    if (input?.visionRefs?.length) {
      suggestions.push("主驾有哪些视觉复核记录？", "最近一次视觉复核是什么时候？");
      if (a.focus?.startsWith("vision:")) suggestions.push("持续了多久？", "有什么建议？");
    }
    if (a.focus === "hand") {
      if (a.intent === "count") {
        suggestions.push("哪次持续最久？", "抬手总共多久？", "抬手中间停过吗？");
      } else if (a.intent === "duration") {
        suggestions.push("第一次和第二次差多久？", "现在比刚才好了吗？");
      } else {
        suggestions.push("主驾抬手几次？", "哪次持续最久？");
      }
      suggestions.push("那副驾当时怎么样？");
    } else if (String(a.focus || "").startsWith("codriver")) {
      suggestions.push("那主驾呢？", hasBelt ? "副驾仅系腰带几次？" : "刚才谁没系安全带？", "从头到当前，完整复盘所有事件");
    } else if (a.intent === "explain" || (hasHand && hasBelt)) {
      suggestions.push("两项风险应该先处理哪个？", "主驾抬手几次？", "那副驾呢？");
    } else {
      if (hasHand) suggestions.push("主驾抬手几次？", "哪次持续最久？");
      if (hasBelt) suggestions.push("刚才谁没系安全带？");
      suggestions.push("当前有哪些安全风险？", "那副驾呢？");
    }
    suggestions.push("主驾在打电话吗？");
    const curQ = (el("assistant-question")?.textContent || "").trim();
    return [...new Set(suggestions)].filter(q => q !== curQ).slice(0, 4);
  }

  function renderFollowupChips(result, input) {
    const box = el("assistant-followups");
    if (!box) return;
    const a = result?.assistant;
    if (!a || !(demoMode === "unified" || demoMode === "mock")) {
      box.hidden = true;
      box.replaceChildren();
      return;
    }
    const items = buildFollowupSuggestions(result, a, input);
    if (!items.length) {
      box.hidden = true;
      box.replaceChildren();
      return;
    }
    box.hidden = false;
    const lbl = document.createElement("span");
    lbl.className = "followup-label";
    lbl.textContent = "继续追问：";
    const btns = items.map(q => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ctrl-btn followup-chip";
      b.textContent = q === "主驾在打电话吗？" ? "主驾在打电话吗？（边界拒答）" : q;
      b.onclick = () => ask("qa", q);
      return b;
    });
    box.replaceChildren(lbl, ...btns);
  }

  function pushTurnToVisibleStream(turnObj) {
    const stream = el("assistant-chat-stream");
    if (!stream || !turnObj || !turnObj.question || !turnObj.answer) return;
    const item = document.createElement("div");
    item.className = "chat-prev-turn";
    const qRow = document.createElement("div");
    qRow.className = "chat-prev-q";
    const qTxt = document.createElement("span");
    qTxt.textContent = "Q: " + turnObj.question;
    const metaTxt = document.createElement("span");
    metaTxt.className = "chat-prev-meta";
    metaTxt.textContent = [turnObj.origin, turnObj.time].filter(Boolean).join(" · ");
    qRow.append(qTxt, metaTxt);
    const aRow = document.createElement("div");
    aRow.className = "chat-prev-a";
    aRow.textContent = turnObj.answer;
    item.append(qRow, aRow);
    stream.append(item);
    while (stream.children.length > 6) {
      stream.firstElementChild.remove();
    }
  }

  function emptyStats() {
    return {local:0, accepted:0, fallback:0, blocked:0, serviceErrors:0, timed:0, modelMs:0};
  }
  let stats = emptyStats();
  function renderStats() {
    const average = stats.timed ? durationText(stats.modelMs / stats.timed) : "暂无";
    el("assistant-counts").textContent = [
      "纯本地 " + stats.local + " 次　模型采用 " + stats.accepted + " 次　回退 " + stats.fallback + " 次",
      "隐私拦截 " + stats.blocked + " 次　服务异常 " + stats.serviceErrors + " 次　模型请求平均耗时 " + average
    ].join("\n");
  }
  el("assistant-reset-stats").onclick = () => { stats = emptyStats(); renderStats(); };
  el("assistant-export").onclick = () => {
    const link = document.createElement("a");
    const data = {scope:"本页端云问答与主动介入运行统计", ...stats};
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type:"application/json"}));
    link.download = "cabin-session.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  // Only a short-lived opaque handle stays in this tab. Never save the key in browser storage.
  const secret = el("assistant-secret");
  const provider = el("assistant-provider");
  const keyFeedback = el("assistant-key-feedback");
  let credentialTimer;
  const canEnterKey = location.protocol === "https:" || ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  el("assistant-key-row").hidden = !canEnterKey;
  function keyInfo() {
    secret.value = "";
    const destination = provider.value === "cpa" ? "api.twzz.top" : "dashscope.aliyuncs.com";
    el("assistant-key-info").textContent = canEnterKey
      ? "密钥仅由后端内存会话暂存 15 分钟，定向用于 " + destination + "，浏览器端零留存。"
      : "明文局域网页面不接收密钥。请使用 HTTPS 或设备本机的 127.0.0.1 页面。";
  }
  keyInfo();
  provider.onchange = keyInfo;
  function clearToken(token) {
    if (!token || token === "offline") return;
    fetch("/api/copilot/session", {method:"POST", keepalive:true, redirect:"error",
      headers:{"Content-Type":"application/json","X-Cabin-Session":token},
      body:JSON.stringify({action:"clear"})}).catch(() => {});
  }
  function switchCredential(token, label, message) {
    endVision();
    clearTimeout(credentialTimer);
    // Ignore any outstanding answer billed to the previous credentials.
    ++assistantSeq;
    copilotToken = token;
    secret.value = "";
    autoRemaining = 0;
    clearIntervention();
    configureAssistant("unified", token !== "offline", true, true, label, token ? "" : sharedModel?.backup);
    el("assistant-form").hidden = false;
    el("assistant-clear").hidden = false;
    modelStatus(token === "offline" ? "本地规则" : label + " · 已就绪");
    keyFeedback.textContent = message;
    el("assistant-notice").textContent = token === "offline" ? "当前仅使用本地毫秒级规则引擎。" :
      "文字解读仅发送脱敏状态与近 5 条事件。主驾视觉复核需另行同意上传局部图。";
    if (panel.open && snapshot) {
      // Rebuild the free summary so an old response cannot be attributed to a new model.
      lastCompletedTurn = null;
      if (el("assistant-chat-stream")) el("assistant-chat-stream").replaceChildren();
      ask("review");
    }
  }
  function toggleCloudModel() {
    if (copilotToken === "offline" && sharedModel) {
      switchCredential("", sharedModel.label, "已开启云端大模型，主动介入可按需点亮。");
      toast(`已开启云端大模型（${sharedModel.label}）`, "success");
    } else {
      clearToken(copilotToken);
      switchCredential("offline", "", "已关闭云端大模型，当前仅使用本地毫秒级规则。");
      toast("已关闭云端大模型，当前切换为纯本地规则引擎", "info");
    }
  }
  cloudSwitch.onclick = toggleCloudModel;
  if (el("btn-stage-llm-switch")) {
    el("btn-stage-llm-switch").addEventListener("click", toggleCloudModel);
  }
  el("assistant-disconnect").onclick = () => {
    clearToken(copilotToken);
    switchCredential("offline", "", "已停用本页云模型");
  };
  el("assistant-connect").onclick = async () => {
    if (!canEnterKey) return;
    if (!secret.value.trim()) {
      keyFeedback.textContent = "请填写对应服务的 API Key";
      return;
    }
    const body = JSON.stringify({provider:provider.value, key:secret.value.trim()});
    secret.value = "";
    const controls = [provider, el("assistant-connect"), el("assistant-disconnect"), cloudSwitch];
    controls.forEach(btn => btn.disabled = true);
    try {
      const resp = await apiFetch("/api/copilot/session", {method:"POST", redirect:"error",
        signal:AbortSignal.timeout(6000), body,
        headers:{"Content-Type":"application/json","X-Cabin-Session":copilotToken}});
      if (!resp.ok) throw Error();
      const result = await resp.json();
      switchCredential(result.token, result.model_label, "仅本页生效，15 分钟后自动销毁。");
      credentialTimer = setTimeout(() => {
        clearToken(copilotToken);
        switchCredential("offline", "", "个人连接已过期");
      }, result.ttl * 1000);
    } catch (_) {
      clearToken(copilotToken);
      switchCredential("offline", "", "未能启用，请检查连接和密钥格式");
    } finally {
      controls.forEach(btn => btn.disabled = false);
    }
  };
  window.addEventListener("pagehide", () => {
    secret.value = "";
    if (copilotToken && copilotToken !== "offline") {
      clearToken(copilotToken);
      switchCredential("offline", "", "个人连接已清除");
    }
  });
  function privateQuestion(value) {
    const text = value.normalize("NFKC").replace(/[\s\u200b-\u200f\ufeff]/g, "");
    return /sk-.|(?:\p{Nd}[-()]*){7}|[^\s@]+@[^\s@]+\.[^\s@]+|https?:\/\/|www\.|bearer/iu.test(text) ||
      /(?:api[_-]?key|密码|口令|密钥|身份证|手机号|车牌号|家庭住址)[:=是]|[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{5,6}/i.test(text);
  }
  function modelStatus(text, state = "") {
    const badge = el("assistant-status");
    badge.textContent = text;
    badge.dataset.state = state;
  }
  function durationText(ms) {
    return ms < 1 ? "<1 ms" : ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " 秒";
  }
  function responseModel(result) {
    const label = result.model_label || modelLabel;
    return result.fallback_reason ? "CPA 备用" : label;
  }
  function attemptTimes(result) {
    return (result.model_attempts || []).map(a =>
      (a.provider === "cpa" ? "CPA" : "千问") + " " + durationText(a.ms)).join(" → ");
  }
  function receipt(result, started) {
    let text = "总耗时 " + durationText(performance.now() - started);
    const a = result.assistant || result.intervention;
    const timed = Number.isFinite(result.model_elapsed_ms);
    if (!a) stats.serviceErrors++;
    else if (a.validation === "private_input") stats.blocked++;
    else if (a.validation === "local") stats.local++;
    else if (demoMode === "unified") {
      const ok = a.source === "model" && a.validation === "ok";
      if (ok) stats.accepted++;
      else stats.fallback++;
      modelStatus(responseModel(result) + " · " + (ok ? "云端核验通过" : "已自动回退本地"), ok ? "ok" : "error");
      if (timed) {
        stats.timed++;
        stats.modelMs += result.model_elapsed_ms;
        text += " · " + (attemptTimes(result) || "模型 " + durationText(result.model_elapsed_ms));
      }
    }
    renderStats();
    return text;
  }
  function updateAutoBudget() {
    if (!autoRemaining) el("assistant-budget").value = "0";
    else if ([1, 3, 5, 99].includes(autoRemaining)) el("assistant-budget").value = String(autoRemaining);
    el("assistant-balance").textContent = autoRemaining >= 99
      ? "持续守护中"
      : (autoRemaining ? `剩余 ${autoRemaining} 次` : "新告警触发时自动介入");
    const stageToggle = el("btn-stage-auto-ai");
    if (stageToggle) {
      const canAuto = Boolean(qaConfigured && demoMode === "unified" && copilotToken !== "offline");
      stageToggle.hidden = !(sharedModel || canAuto);
      stageToggle.disabled = !canAuto;
      const active = canAuto && autoRemaining > 0;
      stageToggle.setAttribute("aria-pressed", String(active));
      stageToggle.textContent = active
        ? (autoRemaining >= 99 ? "⚡ 主动介入 · 开" : `⚡ 主动介入 · ${autoRemaining}次`)
        : "⚡ 主动介入 · 关";
    }
    syncFullArmButton();
  }
  el("assistant-budget").onchange = event => {
    clearIntervention();
    autoRemaining = Number(event.target.value);
    // Only episodes that start after the user's opt-in are eligible.
    for (const active of cueState?.active.values() || []) explainedEpisodes.add(active);
    updateAutoBudget();
  };
  if (el("btn-stage-auto-ai")) {
    el("btn-stage-auto-ai").addEventListener("click", () => {
      if (!qaConfigured || copilotToken === "offline") {
        toast("请先打开左侧「大模型 · 开」开关后再启用主动介入", "warning");
        return;
      }
      clearIntervention();
      if (autoRemaining > 0) {
        autoRemaining = 0;
        el("assistant-budget").value = "0";
        updateAutoBudget();
        toast("已关闭新告警大模型主动介入", "info");
      } else {
        autoRemaining = 99;
        el("assistant-budget").value = "99";
        for (const active of cueState?.active.values() || []) explainedEpisodes.add(active);
        updateAutoBudget();
        toast("已开启大模型主动介入：新告警或视觉复核命中后，在孪生舱显示解读", "success");
      }
    });
  }
  function configureAssistant(mode, configured, timeline, brief, label = "云模型", backup = "") {
    if (!copilotToken) sharedModel = mode === "unified" && configured ? {label, backup} : null;
    const hasModelSwitch = Boolean(sharedModel || (copilotToken && copilotToken !== "offline"));
    cloudSwitch.hidden = !hasModelSwitch;
    cloudSwitch.setAttribute("aria-checked", String(Boolean(configured)));
    cloudSwitch.textContent = configured ? "大模型 · 开" : "大模型 · 关";
    const stageLlmBtn = el("btn-stage-llm-switch");
    if (stageLlmBtn) {
      stageLlmBtn.hidden = !hasModelSwitch;
      stageLlmBtn.setAttribute("aria-checked", String(Boolean(configured)));
      stageLlmBtn.textContent = configured ? "大模型 · 开" : "大模型 · 关";
    }
    if (el("assistant-builtin-tip")) {
      el("assistant-builtin-tip").hidden = !sharedModel;
    }
    const btnText = mode === "mock" ? "问答与复盘 · 模拟" : configured ? "AI 问答与复盘" : "问答与复盘";
    askButton.textContent = btnText;
    if (el("btn-stage-open-qa")) el("btn-stage-open-qa").textContent = btnText;
    el("assistant-fallback").hidden = !backup;
    el("assistant-fallback").textContent = backup
      ? `端云高可用容灾链路：${label} 主研判 → 异常时自动切换 ${backup} → 离线本地规则兜底。` : "";
    if (mode !== demoMode || configured !== qaConfigured || label !== modelLabel || !el("assistant-status").textContent) {
      modelLabel = label;
      modelStatus(mode === "mock" ? "离线模拟" : configured ? modelLabel + " · 在线就绪" :
        mode === "unified" && copilotToken !== "offline" ? "本地规则 · 模型未配置" : "本地规则", configured ? "ok" : "");
    }
    demoMode = mode;
    timelineEnabled = Boolean(timeline);
    qaConfigured = configured;
    if (!configured && (playbackReview.auto || playbackReview.running)) stopVideoReview();
    syncVision();
    el("assistant-stats").hidden = mode !== "unified";
    el("assistant-auto").hidden = el("assistant-brief").hidden = !(brief && configured);
    if (!brief || !configured) autoRemaining = 0;
    updateAutoBudget();
    syncStageCopilotButtons(false);
    if (el("web-llm-pill") && (!carInlinePinned || !configured)) {
      el("web-llm-pill").dataset.tone = configured ? "teal" : "";
      el("web-llm-pill").textContent = configured ? `${label} 在线` : "纯本地规则";
    }
    refreshVisionDashboards();
  }

  function fallbackReason(status) {
    if (/^http_\d{3}$/.test(status)) return "模型请求返回 HTTP " + status.slice(5);
    return ({
      budget_exhausted: "服务端调用额度已用完", budget_unavailable: "无法核对服务端额度",
      timeout: "模型请求超时", network: "模型网络连接失败", busy: "模型请求繁忙",
      tls: "模型服务 TLS 连接中断，请检查代理路由", dns: "模型服务域名解析失败",
      certificate: "模型服务 HTTPS 证书校验失败",
      invalid_plan: "意图或引用校验未通过", invalid_endpoint: "模型地址无效",
      invalid_explanation: "解释与座舱事实不一致", mismatch_risk_level: "风险等级不一致",
      wrong_model: "返回模型不匹配", unfinished: "模型输出未完成",
      invalid_envelope: "模型响应解析失败", oversize: "响应过长",
      invalid_question: "问题格式无效"
    })[status] || "模型不可用";
  }

  function showAssistantResult(result, input, synthetic) {
    const a = result.assistant;
    const current = result.reasons.slice(0, result.reasons.length - result.review.length);
    renderSeatCards(input.frame, input.flip_seats);
    updatePipelineRoute(result, a);
    el("assistant-label").textContent = result.risk_label;
    el("assistant-label").style.color = {danger:"#ff8f86", warning:"#ffd18e", normal:"#a7d9cf"}[result.risk_level];
    el("assistant-facts").textContent = current.join("\n") +
      (result.visual_count ? "。另有 " + result.visual_count + " 条主驾视觉复核记录" : "");
    el("assistant-actions").textContent = result.actions.join("\n") || "维持静默伴随巡检";
    el("assistant-origin").textContent = a.generated ? responseModel(result) + " 解读 · 事实已核对" :
      a.source === "model" ? responseModel(result) + " 解析 · 本地核对" :
      a.source === "simulation" ? "模拟问答 · 已核对事件引用" :
      a.validation === "private_input" ? "含疑似隐私信息 · 未发送" :
      demoMode === "unified" && a.validation !== "local" ?
        (result.validation_detail || fallbackReason(a.validation)) + " · 本地规则" :
      a.validation === "local" ? "本地事实核算" : "模拟解析不可用 · 本地摘要";
    const noHandHistory = demoMode === "unified" && a.intent === "review" &&
      a.focus === "hand" && !a.evidence_ids.length;
    if (result.visual_count) el("assistant-origin").textContent += " · 引用千问视觉记录";
    el("assistant-answer").textContent = noHandHistory ?
      "可见记录中没有抬手事件，无法复盘刚才的动作。" + a.answer : a.answer;
    lastBroadcastText = el("assistant-answer").textContent;
    if (!a.insufficient_evidence) {
      focus = a.focus;
      previousIntent = a.intent;
      if (timelineEnabled) {
        if (focus === "all" && !a.selection?.length) contextTurns.length = 0;
        contextTurns.push({focus, intent: a.intent, selection: a.selection || []});
        if (contextTurns.length > 4) contextTurns.shift();
      }
    }
    const canSeek = !synthetic && !input.live;
    el("assistant-hint").textContent = !a.evidence_ids.length ? "" :
      canSeek ? `关联 ${a.evidence_ids.length} 条时间轴证据 · 点击可跳回原片对应时刻` : `关联 ${a.evidence_ids.length} 条实时事件时间戳`;
    const cited = new Set(a.evidence_ids);
    for (const [i, event] of result.evidence.entries()) {
      if (!cited.has(event.id)) continue;
      const link = document.createElement(canSeek ? "button" : "span");
      const label = result.review[i].split(" · ")[0];
      link.textContent = (canSeek ? "▶ " : "") + label + " " + formatSec(event.start) +
        (event.kind === "vision" ? " · #" + event.seq + " 采样" : event.state === "ended" ? " · 已结束" : " · 进行中");
      if (canSeek) {
        link.type = "button";
        link.className = "ctrl-btn";
        link.onclick = () => {
          panel.close();
          seekToFrameIndex(event.kind === "vision" ? event.seq - 1 : findFrameIndexByTime(state.currentClip.frames, event.start));
          if (event.kind === "vision") displayVideoResult(event);
        };
      }
      el("assistant-links").append(link);
    }
    renderFollowupChips(result, input);
  }

  async function ask(mode, question = "") {
    if (lastCompletedTurn) {
      pushTurnToVisibleStream(lastCompletedTurn);
      lastCompletedTurn = null;
    }
    const seq = ++assistantSeq;
    const started = performance.now();
    if (el("assistant-active-card")) el("assistant-active-card").dataset.loading = "true";
    if (el("assistant-followups")) el("assistant-followups").hidden = true;
    el("assistant-time").textContent = "处理中…";
    const synthetic = el("assistant-sample").getAttribute("aria-pressed") === "true";
    const displayQ = question || (mode === "review" ? "刚才发生了什么？" : mode === "brief" ? "当前有哪些提醒？为什么需要关注？" : "当前有哪些风险，需要先关注什么？");
    el("assistant-question").textContent = mode === "qa" ? `正在解析：${question}` : displayQ;
    el("assistant-links").replaceChildren();
    el("assistant-hint").textContent = "";
    const unified = demoMode === "unified";
    el("assistant-origin").textContent = demoMode === "mock" ? "模拟问答" :
      mode === "brief" ? `正在请求 ${modelLabel} 深度解读…` : unified && mode === "qa" ? `正在解析意图与核对证据…` : "本地实时核算";
    const submit = el("assistant-form").querySelector("button");
    const controls = panel.querySelectorAll("footer button,form button,#assistant-clear,.followup-chip");
    controls.forEach(btn => btn.disabled = true);
    submit.textContent = "处理中";
    el("assistant-answer").textContent = "正在检索前排双席遥测与历史事件时间轴…";
    requestAnimationFrame(() => {
      const replyPane = el("assistant-reply");
      if (replyPane) replyPane.scrollTop = replyPane.scrollHeight;
    });
    try {
      if (mode === "qa" && privateQuestion(question)) {
        el("assistant-question").textContent = "已隐藏问题";
        el("assistant-origin").textContent = "隐私保护 · 未发送";
        el("assistant-answer").textContent = "疑似包含个人信息或凭据，已在本地拦截，请移除敏感内容后再提问。";
        el("assistant-time").textContent = receipt({assistant:{validation:"private_input"}}, started);
        return;
      }
      const signal = AbortSignal.timeout(20000);
      if (synthetic && !sample) {
        // Keep synthetic evidence separate from live frames, alarms and speech.
        sample = {
          frame: {time:3.2, driver_present:true, driver_hand_raised:true,
            driver_hand_side:"left", driver_belt_status:"fastened",
            codriver_present:true, codriver_belt_status:"waist_only"},
          recent_events: [{kind:"codriver_waist_only", start:0},
            {kind:"hand", start:0.5, end:0.7}, {kind:"hand", start:1, end:1.8},
            {kind:"hand", start:3}]
        };
      }
      if (!panel.open || seq !== assistantSeq) return;
      const input = synthetic ? sample : snapshot;
      renderSeatCards(input.frame, input.flip_seats);
      const response = await apiFetch("/api/copilot/analyze", {
        signal,
        method: "POST", headers: {"Content-Type":"application/json"},
        body: JSON.stringify({ frame: input.frame, recent_events: input.recent_events,
          ...visualEvidence(input.visionRefs, input.clipId),
          timeline: timelineEnabled ? input.timeline || input.recent_events : undefined,
          turns: timelineEnabled ? contextTurns : undefined,
          flip_seats: input.flip_seats, mode, question, previous_focus: focus,
          previous_intent: unified ? previousIntent : undefined })
      });
      if (!response.ok) throw Error("assistant");
      const result = await response.json();
      if (!panel.open || seq !== assistantSeq) return;
      if (mode === "qa") el("assistant-question").textContent =
        result.assistant.validation === "private_input" ? "已隐藏问题" : question;
      if (result.session_expired) {
        switchCredential("offline", "", "个人连接已失效，请重新设置");
        return;
      }
      showAssistantResult(result, input, synthetic);
      el("assistant-time").textContent = receipt(result, started);
      if (result.assistant.validation !== "private_input") {
        lastCompletedTurn = {
          question: el("assistant-question").textContent,
          origin: el("assistant-origin").textContent,
          time: el("assistant-time").textContent,
          answer: el("assistant-answer").textContent
        };
      }
      if (unified && result.assistant.validation !== "private_input") {
        const turns = el("assistant-turns");
        const turn = document.createElement("p");
        const title = document.createElement("strong");
        title.textContent = el("assistant-question").textContent;
        const meta = document.createElement("small");
        meta.textContent = el("assistant-origin").textContent + " · " + el("assistant-time").textContent;
        turn.append(title, el("assistant-answer").textContent, meta);
        turns.prepend(turn);
        if (turns.children.length > 8) turns.lastElementChild.remove();
        el("assistant-history").hidden = turns.children.length < 2;
        el("assistant-history").querySelector("summary").textContent = "本轮对话记录 · 共 " + turns.children.length + " 条";
        turns.scrollTop = 0;
      }
      requestAnimationFrame(() => {
        const card = el("assistant-active-card");
        if (card && panel.open) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    } catch (_) {
      if (seq === assistantSeq) {
        if (mode === "qa") el("assistant-question").textContent = "提问未完成";
        el("assistant-origin").textContent = "本机服务未响应";
        el("assistant-time").textContent = receipt({}, started);
        el("assistant-answer").textContent = "暂时无法读取记录，请重试。";
      }
    } finally {
      if (seq === assistantSeq) {
        if (el("assistant-active-card")) el("assistant-active-card").dataset.loading = "false";
        controls.forEach(btn => btn.disabled = false);
        submit.textContent = "提问";
      }
    }
  }

  function clearConversation() {
    focus = null;
    previousIntent = null;
    lastCompletedTurn = null;
    contextTurns.length = 0;
    if (el("assistant-chat-stream")) el("assistant-chat-stream").replaceChildren();
    if (el("assistant-followups")) {
      el("assistant-followups").hidden = true;
      el("assistant-followups").replaceChildren();
    }
    el("assistant-history").hidden = true;
    el("assistant-history").open = false;
    el("assistant-turns").replaceChildren();
    el("assistant-input").value = "";
  }
  el("assistant-clear").onclick = () => {
    clearConversation();
    for (const id of ["question","origin","time","hint","links"]) el("assistant-" + id).replaceChildren();
    el("assistant-answer").textContent = "对话已清空。可点击下方预设问题或直接输入多轮追问。";
    el("assistant-input").focus();
  };
  function captureAssistantSnapshot() {
    const live = !liveImg.hidden;
    const frame = live ? state.liveFrame : state.currentClip?.frames?.[state.currentFrameIdx];
    if (!frame || !cueState) return false;
    el("assistant-sync-now").textContent = "↻ 同步最新帧";
    snapshot = {
      frame,
      live,
      title: state.currentClip?.title,
      visionRefs: live ? [...cueState.visionRefs] : videoReferences(),
      clipId: live ? undefined : state.currentClip?.id,
      flip_seats: !live && state.flipSeats,
      recent_events: cueState.events.slice(-5).map(e => ({ ...e })),
      timeline: timelineEnabled ? cueState.events.map(e => ({ ...e })) : undefined
    };
    return true;
  }
  function selectEvidence(synthetic, initMode = "", initQuestion = "") {
    clearConversation();
    el("assistant-video").textContent = snapshot.live ? "摄像头快照" : "视频回放";
    el("assistant-video").setAttribute("aria-pressed", String(!synthetic));
    el("assistant-sample").setAttribute("aria-pressed", String(synthetic));
    el("assistant-source").textContent = synthetic ? "复合风险演示快照 · 主驾左手抬起 + 副驾仅系腰带（独立沙盒，不影响原片）" :
      (snapshot.live ? "实时摄像头快照" : snapshot.title) + " · 截至 " + formatSec(snapshot.frame.time);
    for (const key of ["label","facts","actions"]) el("assistant-" + key).textContent = "—";
    const targetFrame = synthetic ? (sample?.frame || { driver_present: true, driver_hand_raised: true, driver_hand_side: "left", driver_belt_status: "fastened", codriver_present: true, codriver_belt_status: "waist_only" }) : snapshot.frame;
    renderSeatCards(targetFrame, synthetic ? false : snapshot.flip_seats);
    if (initMode) {
      ask(initMode, initQuestion);
    } else {
      ask(synthetic ? ((qaConfigured && copilotToken !== "offline") ? "brief" : "explain") : "review");
    }
  }

  if (el("assistant-sync-now")) {
    el("assistant-sync-now").onclick = () => {
      if (captureAssistantSnapshot()) {
        selectEvidence(false);
        toast("已同步至最新座舱帧与历史事件时间轴", "success");
      }
    };
  }

  function openAssistantDialog(initMode = "", initQuestion = "") {
    const live = !liveImg.hidden;
    if (!cueState || cueLoading || !captureAssistantSnapshot()) return;
    if (!live) video.pause();
    const simulated = demoMode === "mock";
    const unified = demoMode === "unified";
    el("assistant-sample").hidden = !demoMode;
    el("assistant-summary").hidden = !timelineEnabled;
    el("assistant-notice").textContent = (unified && !timelineEnabled ? "旧版服务，请重启以加载新版复盘和计时。 " : "") + (unified ?
      (qaConfigured ? "文字解读仅上传结构化检测摘要，固定告警由本地处理。主驾视觉复核需另行同意上传局部图。" :
        "本地规则问答 · 未配置云端模型连接。") : simulated ?
      "离线模拟：关键词匹配问题，按遥测组句，未接入真实模型。" :
      "本地规则模式，提供实时复盘与综合解释。") + (timelineEnabled ?
        " 本地支持全时段事件统计，云端上下文取最近 5 条告警。" :
        " 仅使用当前画面及最近 5 条事件。");
    el("assistant-form").hidden = !(simulated || unified);
    el("assistant-clear").hidden = !(simulated || unified);
    panel.querySelectorAll("[data-ask]").forEach(btn => btn.hidden = !(simulated || unified));
    renderStats();
    for (const detail of panel.querySelectorAll("details")) detail.open = false;
    if (!panel.open) panel.showModal();
    panel.querySelector(".assistant-content").scrollTop = 0;
    selectEvidence(false, initMode, initQuestion);
  }

  askButton.onclick = () => openAssistantDialog();
  document.querySelectorAll(".web-demo-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      openAssistantDialog(chip.dataset.webQMode || "review", chip.dataset.webQ || "");
    });
  });
  if (el("btn-web-full-arm")) {
    el("btn-web-full-arm").addEventListener("click", () => {
      if (copilotToken === "offline" && sharedModel) {
        switchCredential("", sharedModel.label, "已开启云端大模型，主动介入已就绪。");
      }
      if (!qaConfigured || copilotToken === "offline") {
        toast("当前服务端未配置共享云端大模型，保持本地规则守护", "warning");
        return;
      }
      if (autoRemaining <= 0) {
        autoRemaining = 99;
        el("assistant-budget").value = "99";
        for (const active of cueState?.active.values() || []) explainedEpisodes.add(active);
        updateAutoBudget();
      }
      if (!el("video-vision").hidden && !playbackReview.auto) {
        videoTrial.click();
      } else if (state.carMode === "camera" && !trial.hidden && visionMode !== "auto") {
        trial.click();
      } else {
        syncFullArmButton();
        toast("主动告警介入与全局千问双帧视觉复核均已处于开启状态", "success");
      }
    });
  }
  el("assistant-close").onclick = () => panel.close();
  panel.onclose = () => { ++assistantSeq; snapshot = null; secret.value = ""; };
  panel.onkeydown = event => event.stopPropagation();
  el("assistant-video").onclick = () => selectEvidence(false);
  el("assistant-sample").onclick = () => selectEvidence(true);
  el("assistant-review").onclick = () => ask("review");
  el("assistant-explain").onclick = () => ask("explain");
  el("assistant-brief").onclick = () => ask("brief", "当前有哪些提醒？为什么需要关注？");
  el("assistant-summary").onclick = () => ask("qa", "从头到当前，完整复盘所有事件");
  panel.querySelectorAll("[data-ask]").forEach(btn => btn.onclick = () => ask("qa", btn.dataset.ask || btn.textContent));
  el("assistant-form").onsubmit = event => {
    event.preventDefault();
    const input = el("assistant-input");
    if (input.value.trim()) ask("qa", input.value.trim());
    input.value = "";
  };

  // =========================================================================
  // 极简分板块切换协作面板（每个人点选自己的板块：只看目前进度 · 下一步计划 · 历次更新）
  // =========================================================================
  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function postTeamAction(payload, okMsg) {
    try {
      const resp = await apiFetch("/api/team/board", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (!resp.ok) {
        toast(data.error || "保存失败", "warning");
        return false;
      }
      state.teamGroups = data.groups || state.teamGroups;
      renderTeamBoard();
      if (okMsg) toast(okMsg, "success");
      return true;
    } catch (_) {
      toast("网络异常，请稍后重试", "danger");
      return false;
    }
  }

  async function loadTeamBoard() {
    try {
      const resp = await apiFetch("/api/team/board");
      if (!resp.ok) return;
      const data = await resp.json();
      state.teamGroups = data.groups || [];
      if (!state.teamGroups.some((x) => x.id === state.activeModuleId) && state.teamGroups[0]) {
        state.activeModuleId = state.teamGroups[0].id;
      }
      renderTeamBoard();
    } catch (_) {}
  }

  function renderTeamBoard() {
    const tabsBox = el("module-tabs");
    const detailBox = el("team-board-grid");
    if (!tabsBox || !detailBox) return;
    tabsBox.innerHTML = "";
    detailBox.innerHTML = "";

    if (!state.teamGroups.length) return;

  const GITHUB_REPO_BASE = "https://github.com/white-0216/cabin-detection";
  const GITHUB_README_URL = `${GITHUB_REPO_BASE}/blob/main/cabin-platform/README.md`;
  const GITHUB_PROGRESS_FORM_URL = `${GITHUB_REPO_BASE}/issues/new?template=01-progress-update.yml`;
  const MODULE_GITHUB_FALLBACK = {
    pi_fps: {
      readmeUrl: `${GITHUB_README_URL}#module-01`,
      discussNum: 26,
      discussUrl: `${GITHUB_REPO_BASE}/issues/26`,
      fileLinks: [
        { label: "engine/local_infer.py", url: `${GITHUB_REPO_BASE}/blob/main/cabin-platform/engine/local_infer.py` },
        { label: "engine/accel_backends.py", url: `${GITHUB_REPO_BASE}/blob/main/cabin-platform/engine/accel_backends.py` },
        { label: "engine/pi_bridge.py", url: `${GITHUB_REPO_BASE}/blob/main/cabin-platform/engine/pi_bridge.py` }
      ]
    },
    testing: {
      readmeUrl: `${GITHUB_README_URL}#module-02`,
      discussNum: 27,
      discussUrl: `${GITHUB_REPO_BASE}/issues/27`,
      fileLinks: [
        { label: "engine/metrics_eval.py", url: `${GITHUB_REPO_BASE}/blob/main/cabin-platform/engine/metrics_eval.py` },
        { label: "data/eval/", url: `${GITHUB_REPO_BASE}/tree/main/cabin-platform/data/eval` },
        { label: "docs/validation/", url: `${GITHUB_REPO_BASE}/tree/main/docs/validation` }
      ]
    },
    llm: {
      readmeUrl: `${GITHUB_README_URL}#module-03`,
      discussNum: 28,
      discussUrl: `${GITHUB_REPO_BASE}/issues/28`,
      fileLinks: [
        { label: "engine/llm_copilot.py", url: `${GITHUB_REPO_BASE}/blob/main/cabin-platform/engine/llm_copilot.py` }
      ]
    },
    frontend: {
      readmeUrl: `${GITHUB_README_URL}#module-04`,
      discussNum: 29,
      discussUrl: `${GITHUB_REPO_BASE}/issues/29`,
      fileLinks: [
        { label: "web/index.html", url: `${GITHUB_REPO_BASE}/blob/main/cabin-platform/web/index.html` },
        { label: "web/js/", url: `${GITHUB_REPO_BASE}/tree/main/cabin-platform/web/js` },
        { label: "web/styles/", url: `${GITHUB_REPO_BASE}/tree/main/cabin-platform/web/styles` }
      ]
    }
  };

  function safeGithubUrl(url, fallback) {
    const s = typeof url === "string" ? url.trim() : "";
    return s.startsWith(GITHUB_REPO_BASE) ? s : fallback;
  }

  function resolveModuleGithubMeta(g) {
    const fb = MODULE_GITHUB_FALLBACK[g.id] || {
      readmeUrl: GITHUB_README_URL,
      discussNum: 0,
      discussUrl: `${GITHUB_REPO_BASE}/issues`,
      fileLinks: []
    };
    const readmeUrl = safeGithubUrl(g.readme_url, fb.readmeUrl);
    const discussUrl = safeGithubUrl(g.discuss_url, fb.discussUrl);
    const discussNum = Number(g.discuss_num || fb.discussNum || 0);
    const progressFormUrl = safeGithubUrl(g.progress_form_url, GITHUB_PROGRESS_FORM_URL);
    const rawLinks = Array.isArray(g.file_links) && g.file_links.length ? g.file_links : fb.fileLinks;
    const fileLinks = rawLinks.map((item) => ({
      label: String(item.label || ""),
      url: safeGithubUrl(item.url, GITHUB_REPO_BASE)
    }));
    return { readmeUrl, discussUrl, discussNum, progressFormUrl, fileLinks };
  }
    state.teamGroups.forEach((g) => {
      const isAct = g.id === state.activeModuleId;
      const meta = resolveModuleGithubMeta(g);
      const card = document.createElement("div");
      card.setAttribute("role", "tab");
      card.setAttribute("tabindex", "0");
      card.setAttribute("aria-selected", String(isAct));
      card.className = "module-tab-card";
      card.dataset.active = String(isAct);
      card.innerHTML = `
        <div class="module-tab-top">
          <span class="module-tab-title">${escHtml(g.title)}</span>
          <a class="module-tab-gh" href="${escHtml(meta.readmeUrl)}" target="_blank" rel="noopener noreferrer" title="跳转至 GitHub README 查看本板块初步参考思路（可按调研自主调整）">README ↗</a>
        </div>
        <span class="module-tab-metric">${escHtml(g.metric_value)}</span>
      `;
      const ghLink = card.querySelector(".module-tab-gh");
      if (ghLink) {
        ghLink.addEventListener("click", (e) => e.stopPropagation());
      }
      const activateModule = () => {
        state.activeModuleId = g.id;
        state.editingMetric = false;
        state.loggingUpdate = false;
        renderTeamBoard();
      };
      card.addEventListener("click", activateModule);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          if (e.target === ghLink) return;
          e.preventDefault();
          activateModule();
        }
      });
      tabsBox.appendChild(card);
    });

    const g = state.teamGroups.find((x) => x.id === state.activeModuleId) || state.teamGroups[0];
    const activeMeta = resolveModuleGithubMeta(g);
    const fileLinksHtml = activeMeta.fileLinks.length
      ? activeMeta.fileLinks
          .map(
            (fl) =>
              `<a class="team-file-link" href="${escHtml(fl.url)}" target="_blank" rel="noopener noreferrer" title="在 GitHub 查看 ${escHtml(fl.label)}">${escHtml(fl.label)}</a>`
          )
          .join('<span class="team-file-sep"> · </span>')
      : escHtml(g.files);
    const doneItems = Array.isArray(g.done_items) ? g.done_items : [];
    const plans = Array.isArray(g.custom_plans) ? g.custom_plans : [];
    const planTexts = new Set(plans.map((p) => p.text));
    const refDirs = (Array.isArray(g.ref_directions) ? g.ref_directions : []).filter((d) => !planTexts.has(d));
    const updates = Array.isArray(g.updates) ? g.updates : [];

    const doneHtml = doneItems
      .map((item) => `<li class="clean-done-li"><span class="zone-check">✓</span><span>${escHtml(item)}</span></li>`)
      .join("");

    const plansHtml = plans.length
      ? plans
          .map(
            (p) => `
            <div class="clean-plan-row" data-done="${Boolean(p.done)}">
              <label class="clean-plan-label">
                <input type="checkbox" class="plan-chk" data-plan-id="${escHtml(p.id)}" ${p.done ? "checked" : ""} />
                <span class="plan-text">${escHtml(p.text)}</span>
              </label>
              <button type="button" class="plan-del-btn" data-plan-id="${escHtml(p.id)}" title="删除">×</button>
            </div>`
          )
          .join("")
      : `<div class="clean-empty-hint">暂无待办，可在下方直接输入本板块下一步计划</div>`;

    const refsHtml = refDirs.length
      ? `<div class="clean-ref-bar">
          <span class="clean-ref-label">可选参考：</span>
          ${refDirs
            .map((d, i) => `<button type="button" class="clean-ref-pill" data-ref-idx="${i}">+ ${escHtml(d)}</button>`)
            .join("")}
        </div>`
      : "";

    const updatesHtml = updates
      .slice(0, 10)
      .map((u) => {
        const rawHash = u.source === "git" && u.ref ? u.ref.replace(/^git:/, "").trim() : "";
        const gitTag = /^[0-9a-f]{6,40}$/i.test(rawHash)
          ? `<a class="clean-git-hash" href="${GITHUB_REPO_BASE}/commit/${encodeURIComponent(rawHash)}" target="_blank" rel="noopener noreferrer" title="在 GitHub 查看此提交">${escHtml(rawHash)} ↗</a>`
          : rawHash
            ? `<code class="clean-git-hash">${escHtml(rawHash)}</code>`
            : "";
        const metricTag = u.metric ? `<span class="clean-upd-metric">${escHtml(u.metric)}</span>` : "";
        return `
          <div class="clean-upd-item">
            <div class="clean-upd-meta">
              <span class="time-readout">${escHtml(u.time || "")}</span>
              ${gitTag}
              ${metricTag}
            </div>
            <div class="clean-upd-text">${escHtml(u.summary || "")}</div>
          </div>`;
      })
      .join("");

    const prelimMetricsHtml =
      g.id === "testing"
        ? `
      <details class="prelim-metrics-panel" ${state.testingMetricsFolded ? "" : "open"}>
        <summary class="prelim-metrics-summary">
          <div class="prelim-metrics-title-row">
            <span class="focus-sec-title">六类评价指标初步构想参考表</span>
            <span class="prelim-badge">仅为起步参考思路 · 负责同学可根据文献与行业调研自由修改或增删</span>
          </div>
          <span class="prelim-fold-hint">展开 / 收起</span>
        </summary>
        <div class="spec-table-wrap" style="margin-top:10px;">
          <table class="spec-table">
            <thead>
              <tr>
                <th>类别（初步构想）</th>
                <th>候选评价指标</th>
                <th>口径说明与参考对标思路</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td rowspan="3"><strong>第一类：感知检出与细粒度分类精度</strong><span class="time-readout">对应“看得准不准”，对标检索命中率与问答正确率</span></td>
                <td class="spec-metric-col">前排乘员检出率（召回率）与目标检测平均精度（<code>mAP@0.5</code>）</td>
                <td>有人入座时不漏检、左右主副驾席位不串位的比例。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">安全带三态分类准确率（及宏平均 <code>F1</code>）</td>
                <td>重点考核能否区分普通二分类做不到的「规范斜挎系好 / 未系安全带 / 仅系腰带违规误用」。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">乘员属性识别准确率</td>
                <td>年龄段三分类与性别二分类在连续视频轨迹下的准确率。</td>
              </tr>
              <tr class="cat-group-start">
                <td rowspan="2"><strong>第二类：姿态关键点精度与时序稳定性</strong><span class="time-readout">针对视频流姿态估计的公认特色指标</span></td>
                <td class="spec-metric-col">躯干关键点正确率（<code>PCK@0.2</code>）</td>
                <td>肩、肘、腕、面部关键点落在归一化躯干尺度误差阈值内的比例（也可用于验证轻量化/加速前后的精度掉点）。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">时序跳变 / 抖动抑制率（%）</td>
                <td>量化工程平滑价值——包括安全带滑窗投票前后的单帧状态翻转下降比例、刚性颈椎生物力学滤波前后的头部/骨架帧间像素抖动下降比例。</td>
              </tr>
              <tr class="cat-group-start">
                <td rowspan="2"><strong>第三类：危险行为事件检出与时间响应</strong><span class="time-readout">欧洲新车安全评鉴协会分心监测核心指标</span></td>
                <td class="spec-metric-col">危险事件级召回率（%）与时间区间交并比（<code>tIoU</code>）</td>
                <td>主驾持续离盘/抬手扶头（<code>&gt; 0.25s</code>）不按单帧算，而按“整段危险事件”算命中率，以及预测告警起止时间与真实危险起止时间的重合度。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">首次告警触发响应延迟（毫秒）</td>
                <td>从危险离盘动作发生到系统发出告警状态的时间差。</td>
              </tr>
              <tr class="cat-group-start">
                <td rowspan="3"><strong>第四类：负样本静默能力与边界鲁棒性</strong><span class="time-readout">直接对标检索增强生成的「拒答准确率」与「幻觉率」</span></td>
                <td class="spec-metric-col">空座误报率（%，对标“拒答准确率”）</td>
                <td>前排空皮椅纹理或仅有后排乘客走动干扰时，系统保持 <code>0 / 2</code> 静默不乱框的能力（越接近 <code>0%</code> 越好）。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">常态驾驶误触发频率（次/分钟，对标“幻觉率”）</td>
                <td>正常双手握盘、换挡或短暂挠头 <code>&lt; 0.25s</code> 时，系统误报危险手势告警的频率（车载产品尤为看重此项，误报高驾驶员就会关掉系统）。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">复杂边界保持率</td>
                <td>在强逆光、红外夜间模式、佩戴墨镜/口罩等局部遮挡场景下的指标保持度。</td>
              </tr>
              <tr class="cat-group-start">
                <td rowspan="2"><strong>第五类：边缘端实时性能与硬件能效</strong><span class="time-readout">直接回应《课程安排》第 5 页“帧率、延迟、功耗”硬指标</span></td>
                <td class="spec-metric-col">端到端吞吐帧率（<code>FPS</code>）与单帧平均 / <code>P95</code> 尾部延迟（毫秒）</td>
                <td>区分“纯模型推理耗时”与“含采集解码+后处理状态机的端到端帧率”。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">嵌入式资源与功耗指标</td>
                <td>树莓派 5 满载整机运行功率（瓦）、能效比（每瓦特帧率 <code>FPS/W</code>）、内存峰值占用（兆字节）及连续运行 15 分钟核心温升（验证是否会过热降频）。</td>
              </tr>
              <tr class="cat-group-start">
                <td rowspan="2"><strong>第六类（供大模型板块选用）：大模型介入研判指标</strong><span class="time-readout">原汁原味对标大模型指标</span></td>
                <td class="spec-metric-col">遥测证据一致性（%）</td>
                <td>生成的播报话术与底层上报的座位/安全带/离盘信号是否 <code>100%</code> 吻合。</td>
              </tr>
              <tr>
                <td class="spec-metric-col">越界幻觉率（%）、平稳态静默不打扰率（%）及响应耗时（毫秒）</td>
                <td>编造未上报险情的越界幻觉比例、常态不打扰比例，以及云端首字响应时间 / 断网本地兜底切换耗时（毫秒）。</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>`
        : "";

    detailBox.innerHTML = `
      <div class="focus-top-bar">
        <div class="focus-top-left">
          <h2 class="focus-module-name">${escHtml(g.title)}</h2>
          <span class="team-files">代码目录：${fileLinksHtml}</span>
          <a class="gh-guide-btn" href="${escHtml(activeMeta.readmeUrl)}" target="_blank" rel="noopener noreferrer" title="跳转至 GitHub README 查看本板块初步参考思路与完整更新记录表">
            <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg>
            <span>GitHub 初步思路 ↗</span>
          </a>
          <a class="gh-guide-btn" href="${escHtml(activeMeta.discussUrl)}" target="_blank" rel="noopener noreferrer" title="进入 GitHub 本板块交流专帖，评论同步实验数据、上传图表或 @ 队友讨论">
            <span>💬 GitHub 交流帖${activeMeta.discussNum ? ` #${activeMeta.discussNum}` : ""} ↗</span>
          </a>
        </div>
        <div class="focus-top-right">
          ${
            state.editingMetric
              ? `<div style="display:flex; gap:6px; align-items:center;">
                  <input type="text" class="gt-select inp-metric-val" value="${escHtml(g.metric_value)}" style="width:240px;" maxlength="36" />
                  <button type="button" class="ctrl-btn btn-save-metric" data-accent="aurum">保存</button>
                  <button type="button" class="ctrl-btn btn-cancel-metric">取消</button>
                </div>`
              : `<span class="focus-metric-readout">${escHtml(g.metric_value)}</span>
                 <button type="button" class="ctrl-btn btn-edit-metric">改指标</button>`
          }
        </div>
      </div>

      <div class="focus-two-cols">
        <!-- 左栏：目前已实现 + 下一步计划 -->
        <div class="focus-col">
          <div class="focus-block">
            <div class="focus-sec-title">目前已实现进度</div>
            <ul class="clean-done-ul">${doneHtml}</ul>
          </div>

          <div class="focus-block">
            <div class="focus-sec-title">之后要做的内容</div>
            <div class="clean-plan-list">${plansHtml}</div>
            <div class="clean-plan-input-row">
              <input type="text" class="gt-select inp-plan-text" placeholder="输入下一步要做的事项，回车即可添加…" maxlength="120" />
              <button type="button" class="ctrl-btn btn-add-plan" data-accent="aurum">添加</button>
            </div>
            ${refsHtml}
          </div>
        </div>

        <!-- 右栏：每次更新内容 -->
        <div class="focus-col">
          <div class="focus-sec-head">
            <span class="focus-sec-title">每次更新记录</span>
            <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
              <a class="ctrl-btn" href="${escHtml(activeMeta.progressFormUrl)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none;" title="在 GitHub 填写结构化实验进展表单，方便成员间评论与附图交流">GitHub 登记交流 ↗</a>
              <button type="button" class="ctrl-btn btn-toggle-upd" data-accent="aurum">${state.loggingUpdate ? "收起" : "+ 记录更新"}</button>
            </div>
          </div>
          ${
            state.loggingUpdate
              ? `<div class="clean-upd-form">
                  <input type="text" class="gt-select inp-upd-summary" placeholder="一句话写明本次更新了什么…" maxlength="200" />
                  <input type="text" class="gt-select inp-upd-metric" placeholder="最新指标（选填）" maxlength="36" />
                  <button type="button" class="ctrl-btn btn-submit-upd" data-accent="aurum">保存</button>
                </div>`
              : ""
          }
          <div class="clean-upd-list">${updatesHtml}</div>
        </div>
      </div>
      ${prelimMetricsHtml}
    `;

    const prelimDetails = detailBox.querySelector(".prelim-metrics-panel");
    if (prelimDetails) {
      prelimDetails.addEventListener("toggle", () => {
        state.testingMetricsFolded = !prelimDetails.open;
      });
    }

    // 指标修改
    const editBtn = detailBox.querySelector(".btn-edit-metric");
    if (editBtn) {
      editBtn.addEventListener("click", () => {
        state.editingMetric = true;
        renderTeamBoard();
      });
    }
    const cancelBtn = detailBox.querySelector(".btn-cancel-metric");
    if (cancelBtn) {
      cancelBtn.addEventListener("click", () => {
        state.editingMetric = false;
        renderTeamBoard();
      });
    }
    const saveMetricBtn = detailBox.querySelector(".btn-save-metric");
    if (saveMetricBtn) {
      saveMetricBtn.addEventListener("click", async () => {
        const val = detailBox.querySelector(".inp-metric-val").value.trim();
        if (!val) return;
        state.editingMetric = false;
        await postTeamAction({ id: g.id, action: "update_meta", metric_value: val }, "指标已更新");
      });
    }

    // 计划增删改
    const inpPlan = detailBox.querySelector(".inp-plan-text");
    const submitPlan = () => {
      const text = inpPlan.value.trim();
      if (!text) return;
      postTeamAction({ id: g.id, action: "add_plan", text }, "已添加计划");
    };
    detailBox.querySelector(".btn-add-plan").addEventListener("click", submitPlan);
    inpPlan.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        submitPlan();
      }
    });

    detailBox.querySelectorAll(".clean-ref-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const dirText = refDirs[Number(pill.dataset.refIdx)];
        if (dirText) {
          postTeamAction({ id: g.id, action: "add_plan", text: dirText }, "已加入计划");
        }
      });
    });

    detailBox.querySelectorAll(".plan-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        postTeamAction({ id: g.id, action: "toggle_plan", plan_id: chk.dataset.planId });
      });
    });
    detailBox.querySelectorAll(".plan-del-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        postTeamAction({ id: g.id, action: "delete_plan", plan_id: btn.dataset.planId });
      });
    });

    // 记录更新
    detailBox.querySelector(".btn-toggle-upd").addEventListener("click", () => {
      state.loggingUpdate = !state.loggingUpdate;
      renderTeamBoard();
    });
    const subUpdBtn = detailBox.querySelector(".btn-submit-upd");
    if (subUpdBtn) {
      const inpSum = detailBox.querySelector(".inp-upd-summary");
      const doSaveUpd = async () => {
        const summary = inpSum.value.trim();
        if (!summary) {
          toast("请填写更新内容", "warning");
          return;
        }
        const metric = detailBox.querySelector(".inp-upd-metric").value.trim();
        state.loggingUpdate = false;
        await postTeamAction({ id: g.id, action: "add_update", summary, metric }, "已记录本次更新");
      };
      subUpdBtn.addEventListener("click", doSaveUpd);
      inpSum.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          doSaveUpd();
        }
      });
    }
  }

  // =========================================================================
  // 免硬件 MP4 上传六模型推理
  // =========================================================================
  el("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = el("upload-file");
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    if (file.size > 41 * 1024 * 1024) {
      toast("视频超过 40 MB 上限，请先截取 30~60 秒测试片段", "danger");
      return;
    }
    const submitBtn = el("upload-submit");
    const progWrap = el("upload-progress-wrap");
    const progBar = el("upload-progress-bar");
    const stText = el("upload-status-text");
    const pctText = el("upload-pct-text");

    submitBtn.disabled = true;
    progWrap.hidden = false;
    progBar.style.width = "8%";
    stText.textContent = "正在上传视频流至前排六模型推理引擎…";
    pctText.textContent = "8%";

    const qs = new URLSearchParams({
      filename: file.name,
      title: el("upload-title").value.trim() || file.name.replace(/\.mp4$/i, ""),
      flip: el("upload-driver").value,
      fps: el("upload-fps").value
    });

    try {
      const resp = await apiFetch(`/api/upload?${qs.toString()}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file
      });
      const job = await resp.json();
      if (!resp.ok) throw new Error(job.error || "上传失败");

      const poll = async () => {
        const jr = await apiFetch(`/api/jobs/${job.job_id}`);
        const jd = await jr.json();
        if (jd.status === "failed") {
          stText.textContent = jd.message || "推理异常终止";
          submitBtn.disabled = false;
          toast(stText.textContent, "danger");
          return;
        }
        const pct = Math.min(99, Math.max(12, Math.round((jd.done_frames / Math.max(1, jd.total_frames)) * 100)));
        progBar.style.width = `${jd.status === "completed" ? 100 : pct}%`;
        pctText.textContent = `${jd.status === "completed" ? 100 : pct}%`;
        stText.textContent = jd.message || "正在逐帧推理…";

        if (jd.status === "completed") {
          submitBtn.disabled = false;
          delete state.clipCache[jd.clip_id];
          toast("前排六模型推理完成，已自动切换至双席孪生演示台", "success");
          await refreshClipList(jd.clip_id);
          switchSpace("demo");
          return;
        }
        setTimeout(poll, 700);
      };
      setTimeout(poll, 500);
    } catch (err) {
      stText.textContent = err.message || "上传出错";
      submitBtn.disabled = false;
      toast(stText.textContent, "danger");
    }
  });

  // =========================================================================
  // 树莓派 5 实机探活、流式直采与边缘硬件遥测仪表
  // =========================================================================
  function setSlotContent(node, segments) {
    if (!node) return;
    node.textContent = "";
    for (const seg of segments) {
      if (typeof seg === "string") {
        node.appendChild(document.createTextNode(seg));
      } else if (seg && seg.text !== undefined) {
        const sp = document.createElement("span");
        if (seg.cls) sp.className = seg.cls;
        sp.textContent = String(seg.text);
        node.appendChild(sp);
      }
    }
  }

  function updateHardwareGauges(hw, inferMs, fpsEquiv, seq, avgFps, backendLabel) {
    if (inferMs !== undefined && inferMs !== null && el("hw-infer-fps")) {
      const eqNum = fpsEquiv ? Number(fpsEquiv) : (1000 / Math.max(Number(inferMs), 1));
      const effNum = (avgFps !== undefined && avgFps !== null) ? Number(avgFps) : eqNum;
      state.lastLiveEffFps = effNum;
      const eqTxt = eqNum.toFixed(1);
      const avgTxt = effNum.toFixed(1);
      const msFixed = Number(inferMs).toFixed(1);
      if (el("hw-avg-fps")) {
        setSlotContent(el("hw-avg-fps"), [
          { cls: "num-slot num-fps", text: avgTxt },
          " FPS"
        ]);
      }
      setSlotContent(el("hw-infer-fps"), [
        { cls: "num-slot num-ms", text: String(inferMs) },
        " ms · ",
        { cls: "num-slot num-fps", text: eqTxt },
        " FPS"
      ]);
      setSlotContent(el("kpi-fps"), [
        "平均 ",
        { cls: "num-slot num-fps", text: avgTxt },
        " FPS"
      ]);
      const subParts = [
        "单帧 ",
        { cls: "num-slot num-ms", text: msFixed },
        " ms"
      ];
      if (backendLabel) {
        subParts.push(" · ");
        subParts.push({ cls: "kpi-backend-tag", text: backendLabel });
      }
      setSlotContent(el("kpi-frame-sub"), subParts);
    }
    if (hw) {
      if (el("hw-power-w")) {
        const hasPower = hw.power_w !== null && hw.power_w !== undefined && Number(hw.power_w) > 0;
        if (hasPower) {
          const pNum = Number(hw.power_w);
          const pVal = pNum.toFixed(2);
          const effFps = (avgFps !== undefined && avgFps !== null)
            ? Number(avgFps)
            : (fpsEquiv ? Number(fpsEquiv) : state.lastLiveEffFps);
          if (effFps && effFps > 0 && (!liveImg.hidden || state.liveRunning)) {
            setSlotContent(el("hw-power-w"), [
              { cls: "num-slot num-watt", text: pVal },
              " W · ",
              { cls: "num-slot num-fpsw", text: (effFps / pNum).toFixed(1) },
              " FPS/W"
            ]);
          } else {
            setSlotContent(el("hw-power-w"), [
              { cls: "num-slot num-watt", text: pVal },
              " W"
            ]);
          }
        } else {
          el("hw-power-w").textContent = "-- W";
        }
      }
      if (el("hw-cpu-temp")) {
        const tVal = hw.cpu_temp_c !== null && hw.cpu_temp_c !== undefined ? Number(hw.cpu_temp_c).toFixed(1) : "--";
        const fVal = hw.cpu_freq_ghz !== null && hw.cpu_freq_ghz !== undefined ? Number(hw.cpu_freq_ghz).toFixed(1) : "--";
        setSlotContent(el("hw-cpu-temp"), [
          { cls: "num-slot num-temp", text: tVal },
          " °C · ",
          { cls: "num-slot num-ghz", text: fVal },
          " GHz"
        ]);
      }
      if (el("hw-rss-mb")) {
        const rVal = hw.rss_mb !== null && hw.rss_mb !== undefined ? Number(hw.rss_mb).toFixed(1) : "--";
        setSlotContent(el("hw-rss-mb"), [
          { cls: "num-slot num-ms", text: rVal },
          " MB"
        ]);
      }
    }
    if (seq && el("hw-seq-count")) {
      el("hw-seq-count").textContent = `实推帧 #${String(seq).padStart(4, "0")}`;
    }
  }

  function renderBackendSwitcher(profiles, activeId) {
    const wrap = el("hw-backend-switcher");
    if (!wrap) return;
    const avail = Array.isArray(profiles) ? profiles.filter((p) => p && p.available) : [];
    state.backendProfiles = avail;
    if (activeId) state.activeBackend = activeId;
    if (avail.length <= 1) {
      wrap.hidden = true;
      wrap.innerHTML = "";
      return;
    }
    wrap.hidden = false;
    wrap.innerHTML = "";
    avail.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "backend-pill-btn";
      btn.dataset.backendId = p.id;
      btn.dataset.active = String(p.id === state.activeBackend);
      btn.title = p.detail || p.label;
      btn.textContent = p.label;
      btn.addEventListener("click", () => switchInferBackend(p.id));
      wrap.appendChild(btn);
    });
  }

  async function switchInferBackend(backendId) {
    if (!backendId || backendId === state.activeBackend) return;
    try {
      const resp = await apiFetch("/api/device/backend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: backendId, client_id: CLIENT_ID })
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        toast(data.error || "切换推理后端失败", "warning");
        return;
      }
      state.activeBackend = data.active_backend;
      state.activeBackendLabel = data.backend_label || state.activeBackendLabel;
      state.lastLiveEffFps = null;
      renderBackendSwitcher(data.profiles || state.backendProfiles, data.active_backend);
      if (el("hw-avg-fps")) {
        el("hw-avg-fps").textContent = "统计中…";
      }
      toast(`已切换至「${state.activeBackendLabel}」推理引擎`, "success");
    } catch (_) {
      toast("切换推理后端失败", "warning");
    }
  }

  function closeLiveEventSource() {
    if (state.liveSseRafId) {
      cancelAnimationFrame(state.liveSseRafId);
      state.liveSseRafId = 0;
    }
    state.pendingSsePayload = null;
    if (state.liveEventSource) {
      try {
        state.liveEventSource.onopen = null;
        state.liveEventSource.onmessage = null;
        state.liveEventSource.onerror = null;
        state.liveEventSource.close();
      } catch (_) {}
      state.liveEventSource = null;
    }
  }

  function releaseCameraBackend(leaving = false) {
    if (!state.mayHoldCaptureLease) return;
    state.mayHoldCaptureLease = false;
    const body = JSON.stringify({ client_id: CLIENT_ID });
    if (leaving && navigator.sendBeacon) {
      try {
        if (navigator.sendBeacon("/api/device/release", new Blob([body], { type: "application/json" }))) return;
      } catch (_) {}
    }
    const ctrl = new AbortController();
    const timeout = setTimeout(() => ctrl.abort(), 8000);
    state.liveReleasePromise = fetch("/api/device/release", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      keepalive: true,
      signal: ctrl.signal
    }).catch(() => {}).finally(() => {
      clearTimeout(timeout);
      state.liveReleasePromise = null;
    });
  }

  async function pollDeviceStatus(force = false) {
    if (!force && document.hidden) return;
    try {
      const resp = await apiFetch("/api/device/status");
      if (!resp.ok) return;
      const st = await resp.json();
      visionAvailable = st.vision_available === true && ["127.0.0.1", "localhost"].includes(location.hostname);
      syncVision();
      if (st.terminal_mode) {
        applyTerminalMode(st.terminal_mode);
      }
      state.mjpegStreamAvailable = Boolean(st.mjpeg_stream && st.capture_enabled);
      state.sseStreamAvailable = Boolean(st.sse_stream && st.capture_enabled);
      if (st.active_backend) state.activeBackend = st.active_backend;
      if (st.backend_label) state.activeBackendLabel = st.backend_label;
      if (Array.isArray(st.backends)) {
        renderBackendSwitcher(st.backends, st.active_backend);
      }
      applyCaptureCapability(Boolean(st.capture_enabled));
      state.cameraLabel = st.camera || "";
      el("device-dot").dataset.online = String(Boolean(st.online));
      const hwBadges = [];
      if (st.hardware && st.hardware.power_w !== null && st.hardware.power_w !== undefined && Number(st.hardware.power_w) > 0) {
        hwBadges.push(`${Number(st.hardware.power_w).toFixed(2)}W`);
      }
      if (st.hardware && st.hardware.cpu_temp_c !== null && st.hardware.cpu_temp_c !== undefined) {
        hwBadges.push(`${Number(st.hardware.cpu_temp_c).toFixed(1)}°C`);
      }
      if (st.online && hwBadges.length > 0 && (state.terminalMode === "car_screen" || st.mode === "local_v4l2" || st.mode === "cloud_push")) {
        el("device-text").textContent = `${st.mode_label} · ${hwBadges.join(" · ")}`;
      } else {
        el("device-text").textContent = st.online
          ? `${st.mode_label}${st.rtt_ms ? ` (${st.rtt_ms}ms)` : ""}`
          : "免硬件推理引擎在线";
      }
      if (el("live-meta-text")) {
        el("live-meta-text").textContent = `${st.device} · ${st.camera}`;
      }
      if (st.hardware) {
        updateHardwareGauges(st.hardware);
      }
    } catch (_) {}
  }

  function detachLiveMjpegStream(freezeCurrentFrame = false) {
    const isMjpegSrc = Boolean(liveImg.src && liveImg.src.includes("/api/device/stream.mjpg"));
    if (!state.liveStreamActive && !isMjpegSrc) {
      return;
    }
    state.liveStreamActive = false;
    liveImg.onload = null;
    liveImg.onerror = null;
    const keepVisibleFrame = Boolean(freezeCurrentFrame || !liveImg.hidden);
    if (keepVisibleFrame && liveImg.naturalWidth > 0 && liveImg.naturalHeight > 0) {
      try {
        const snap = document.createElement("canvas");
        snap.width = liveImg.naturalWidth;
        snap.height = liveImg.naturalHeight;
        snap.getContext("2d").drawImage(liveImg, 0, 0);
        const dataUrl = snap.toDataURL("image/jpeg", 0.9);
        if (dataUrl && dataUrl.length > 128) {
          state.lastLiveDataUrl = dataUrl;
          liveImg.src = dataUrl;
          return;
        }
      } catch (_) {}
    }
    if (keepVisibleFrame && state.lastLiveDataUrl) {
      liveImg.src = state.lastLiveDataUrl;
      return;
    }
    if (!keepVisibleFrame) {
      liveImg.removeAttribute("src");
    }
  }

  function attachLiveMjpegStream(expectedEpoch) {
    if (!state.mjpegStreamAvailable || state.liveStreamActive || !state.liveRunning) return;
    liveImg.onload = () => {
      if (state.liveRunning && state.liveRunEpoch === expectedEpoch) {
        state.liveStreamActive = true;
      }
    };
    liveImg.onerror = () => {
      state.liveStreamActive = false;
      if (state.lastLiveDataUrl && !liveImg.hidden) {
        liveImg.src = state.lastLiveDataUrl;
      }
    };
    liveImg.src = `/api/device/stream.mjpg?client_id=${encodeURIComponent(CLIENT_ID)}&t=${Date.now()}`;
  }

  function exitLiveSnapshotView() {
    closeLiveEventSource();
    state.lastLiveEffFps = null;
    stageRenderer.resetSmoothing();
    if (!liveImg.hidden) {
      liveImg.hidden = true;
      video.hidden = false;
      detachLiveMjpegStream(false);
      liveImg.removeAttribute("src");
      state.liveFrame = null;
      renderActiveFrame();
    } else {
      detachLiveMjpegStream(false);
    }
  }

  function stopLiveLoop(releaseDevice, showPausedPrompt = false) {
    const freeze = showPausedPrompt && !liveImg.hidden && state.liveFrame && cueState;
    state.liveRunning = false;
    endVision();
    state.liveRunEpoch += 1;
    if (freeze) {
      clearIntervention();
      // Invalidate the capture loop, but keep the frozen frame's chronology until resume.
      cueState.source = "live" + state.liveRunEpoch + ":" + state.flipSeats;
    } else {
      resetCue();
    }
    closeLiveEventSource();
    if (state.liveLoopTimer) {
      clearTimeout(state.liveLoopTimer);
      state.liveLoopTimer = null;
    }
    detachLiveMjpegStream(Boolean(showPausedPrompt));
    if (el("btn-live-loop")) {
      el("btn-live-loop").textContent = "开启连续实拍巡检";
    }
    if (showPausedPrompt) {
      const hasFrame = !liveImg.hidden && Boolean(state.liveFrame);
      if (el("hw-seq-count")) {
        el("hw-seq-count").textContent = hasFrame
          ? `已暂停定格 (#${String(state.liveSeq).padStart(4, "0")})`
          : "已暂停实时采集";
      }
      if (el("car-cam-source-text")) {
        el("car-cam-source-text").textContent = hasFrame
          ? `实时推理已暂停 · 当前定格第 #${String(state.liveSeq).padStart(4, "0")} 帧`
          : "实时推理已暂停 · 点击“继续实时推理”重新采集";
      }
      const banner = el("hud-banner");
      if (banner) {
        if (hasFrame) {
          renderActiveFrame();
        } else {
          banner.hidden = false;
          banner.dataset.level = "warning";
          banner.textContent = "已暂停实时采集";
        }
      }
    }
    syncCarModeUI();
    if (releaseDevice) releaseCameraBackend();
  }

  async function captureLiveOnce(autoJumpDemo, isLoop = false, expectedEpoch = null) {
    if (!state.captureEnabled) {
      return false;
    }
    const callEpoch = expectedEpoch !== null ? expectedEpoch : ++state.liveRunEpoch;
    const btn = el("btn-live-once");
    const snapBtn = el("btn-car-live-snap");
    if (!isLoop) {
      if (btn) btn.disabled = true;
      if (snapBtn) snapBtn.disabled = true;
    }
    try {
      // 若上一轮抓拍请求尚未结束，必须串行等待其返回后再核对运行编号，严格保证服务端最多 1 个抓拍请求在途
      while (state.liveInFlightPromise || state.liveReleasePromise) {
        try {
          await (state.liveInFlightPromise || state.liveReleasePromise);
        } catch (_) {}
      }
      if (state.liveRunEpoch !== callEpoch || !state.captureEnabled) return false;

      // 当树莓派本地 30fps MJPEG 视频流已在渲染实时画面时，推理请求省略 Base64 图像传输，仅同步 1KB 骨骼与状态 JSON
      const useOmitImage = Boolean(isLoop && state.mjpegStreamAvailable && state.liveStreamActive && !liveImg.hidden);
      state.mayHoldCaptureLease = true;
      let resp;
      let data;
      const timeoutMs = Number(window.__CABIN_CAPTURE_TIMEOUT_MS) > 0
        ? Number(window.__CABIN_CAPTURE_TIMEOUT_MS)
        : 8000;
      const reqPayload = useOmitImage
        ? { flip_seats: state.flipSeats, client_id: CLIENT_ID, omit_image: true }
        : { flip_seats: state.flipSeats, client_id: CLIENT_ID };
      const inflightTask = (async () => {
        const ctrl = new AbortController();
        let timerId = null;
        try {
          const timeoutPromise = new Promise((_, reject) => {
            timerId = setTimeout(() => {
              ctrl.abort();
              const err = new Error("抓拍请求超时");
              err.isTimeout = true;
              reject(err);
            }, timeoutMs);
          });
          await Promise.race([
            (async () => {
              resp = await apiFetch("/api/device/capture", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(reqPayload),
                signal: ctrl.signal
              });
              data = await resp.json();
            })(),
            timeoutPromise
          ]);
        } finally {
          if (timerId !== null) clearTimeout(timerId);
        }
      })();
      state.liveInFlightPromise = inflightTask;
      try {
        await inflightTask;
      } finally {
        if (state.liveInFlightPromise === inflightTask) {
          state.liveInFlightPromise = null;
        }
      }

      if (state.liveRunEpoch !== callEpoch) return false;
      if (resp.status === 403 || (data && data.capture_disabled)) {
        state.mayHoldCaptureLease = false;
        applyCaptureCapability(false);
        stopLiveLoop(false, false);
        return false;
      }
      if (resp.status === 409 || (data && data.busy)) {
        // 服务端正在执行另一页面或上一未决抓拍，直接返回忙碌且不积压请求，亦不覆盖已有画面与耗时
        state.mayHoldCaptureLease = false;
        const hasFrame = !liveImg.hidden && Boolean(state.liveFrame);
        const banner = el("hud-banner");
        if (banner) {
          banner.hidden = false;
          banner.dataset.level = "warning";
          banner.textContent = isLoop
            ? (hasFrame ? "摄像头正忙 · 保留最后画面（稍后自动重试）" : "摄像头正忙 · 稍后自动重试")
            : (hasFrame ? "摄像头正忙，请稍后重试 · 保留最后画面" : "摄像头正忙，请稍后重试");
        }
        if (el("car-cam-source-text")) {
          el("car-cam-source-text").textContent = isLoop
            ? "摄像头正在被另一会话采集中 · 稍后自动重试"
            : "摄像头正忙，请稍后重试";
        }
        if (el("hw-seq-count")) {
          el("hw-seq-count").textContent = hasFrame
            ? `设备正忙 · 保留第 #${String(state.liveSeq).padStart(4, "0")} 帧`
            : "设备正忙";
        }
        if (!isLoop) {
          toast(data.error || "摄像头正忙，请稍后重试", "warning");
        }
        return false;
      }
      if (!resp.ok || !data.ok) {
        const hasFrame = !liveImg.hidden && Boolean(state.liveFrame || state.lastLiveDataUrl);
        const banner = el("hud-banner");
        if (isLoop) {
          // 连续巡检中偶发单帧 UVC 包异常时绝不终止循环或清空画面，保留最后画面并自动恢复下一帧
          if (banner) {
            banner.hidden = false;
            banner.dataset.level = "warning";
            banner.textContent = hasFrame ? "单帧采样波动 · 正在自动恢复…" : (data.error || "正在等待摄像头就绪…");
          }
          if (el("car-cam-source-text") && hasFrame) {
            el("car-cam-source-text").textContent = "单帧采样波动 · 已保留画面并自动恢复下一帧…";
          }
          return false;
        }
        if (banner) {
          banner.hidden = false;
          banner.dataset.level = "warning";
          banner.textContent = hasFrame ? "抓拍失败，请重试 · 保留最后画面" : (data.error || "抓拍失败，请重试");
        }
        toast(data.error || "树莓派实拍未就绪", "warning");
        return false;
      }

      let decodedSrc = null;
      if (!data.image_omitted) {
        // 先在离屏 Image 完成完整解码与尺寸校验 (naturalWidth > 0)，解码失败绝不覆盖上一帧画面、帧号、耗时与骨架
        const decoded = new Image();
        decoded.src = typeof data.image_data_url === "string" ? data.image_data_url : "";
        try {
          await decoded.decode();
          if (!decoded.naturalWidth || !decoded.naturalHeight) {
            throw new Error("empty decoded image");
          }
          decodedSrc = decoded.src;
          state.lastLiveDataUrl = decodedSrc;
        } catch (_) {
          if (state.liveRunEpoch !== callEpoch) return false;
          const hasFrame = !liveImg.hidden && Boolean(state.liveFrame);
          const banner = el("hud-banner");
          if (banner) {
            banner.hidden = false;
            banner.dataset.level = "warning";
            banner.textContent = hasFrame
              ? (isLoop ? "画面解码失败 · 保留最后画面" : "画面解码失败，请重试 · 保留最后画面")
              : (isLoop ? "画面解码失败 · 等待下一帧" : "画面解码失败，请重试");
          }
          if (el("car-cam-source-text")) {
            el("car-cam-source-text").textContent = hasFrame
              ? (isLoop ? "画面解码失败 · 保留最后画面（等待下一帧…）" : "单帧画面解码失败，请重试（已保留最后画面）")
              : (isLoop ? "画面解码失败 · 正在等待下一有效帧…" : "画面解码失败，请重试");
          }
          if (el("hw-seq-count")) {
            el("hw-seq-count").textContent = hasFrame
              ? `解码失败 · 保留第 #${String(state.liveSeq).padStart(4, "0")} 帧`
              : "画面解码失败";
          }
          if (!isLoop) {
            toast("画面解码失败，请重试", "warning");
          }
          return false;
        }
        if (state.liveRunEpoch !== callEpoch) return false;
      }

      if (autoJumpDemo) {
        switchSpace("demo");
        state.carMode = "camera";
        syncCarModeUI();
      }
      video.pause();
      video.hidden = true;
      if (decodedSrc !== null && !state.liveStreamActive) {
        liveImg.src = decodedSrc;
      }
      liveImg.hidden = false;
      // 首帧成功拿到租约后，树莓派本机自动挂载 30fps 零缓冲 MJPEG 画面流，实现画面 <50ms 丝滑响应与推理异步解耦
      if (isLoop && state.mjpegStreamAvailable && !state.liveStreamActive) {
        attachLiveMjpegStream(callEpoch);
      }
      state.liveFrame = data.frame;
      state.livePoseSize = data.pose_size;
      state.liveSeq = data.seq || state.liveSeq + 1;
      if (data.backend) state.activeBackend = data.backend;
      if (data.backend_label) state.activeBackendLabel = data.backend_label;

      renderActiveFrame();
      updateHardwareGauges(data.hardware, data.infer_ms, data.fps_equiv, state.liveSeq, data.avg_fps, data.backend_label);
      if (el("live-infer-ms")) {
        const avgStr = data.avg_fps ? `平均 ${Number(data.avg_fps).toFixed(1)} FPS · ` : "";
        const pwrStr = (data.hardware && data.hardware.power_w !== null && data.hardware.power_w !== undefined)
          ? ` · 板载功率 ${Number(data.hardware.power_w).toFixed(2)} W`
          : "";
        el("live-infer-ms").textContent = `${data.source} · ${avgStr}六模型耗时 ${data.infer_ms} ms${pwrStr}`;
      }
      if (el("car-cam-source-text")) {
        const bTag = data.backend_label ? ` [${data.backend_label}]` : "";
        el("car-cam-source-text").textContent = `${data.source}${bTag} · 分辨率 ${data.pose_size[0]}×${data.pose_size[1]}`;
      }

      // 态势跃迁时 0 延迟立即触发主动语音关怀，稳态巡检改为每 36 帧低频保活，避免冗余请求争抢实时推理算力
      const f = data.frame || {};
      const sigKey = `${f.driver_present}-${f.codriver_present}-${f.driver_belt_status}-${f.codriver_belt_status}-${f.driver_hand_raised}`;
      if (sigKey !== state.lastCopilotKey || state.liveSeq % 36 === 1) {
        state.lastCopilotKey = sigKey;
        runCopilotAnalysis();
      }
      renderVision(data.vision);
      return true;
    } catch (_) {
      if (state.liveRunEpoch !== callEpoch) return false;
      const hasFrame = !liveImg.hidden;
      const banner = el("hud-banner");
      if (isLoop) {
        // 连续巡检模式：保留最后画面并提示正在自动重连
        if (banner) {
          banner.hidden = false;
          banner.dataset.level = "warning";
          banner.textContent = hasFrame ? "连接中断 · 保留最后画面" : "连接中断 · 正在自动重连…";
        }
        if (el("car-cam-source-text")) {
          el("car-cam-source-text").textContent = hasFrame
            ? "连接中断 · 保留最后画面（正在自动重连…）"
            : "连接中断 · 正在自动重连…";
        }
        if (el("hw-seq-count")) {
          el("hw-seq-count").textContent = hasFrame
            ? `连接中断 · 保留第 #${String(state.liveSeq).padStart(4, "0")} 帧`
            : "连接中断 · 正在自动重连";
        }
      } else {
        // 单帧抓拍模式：无自动重试，明确提示“抓拍失败，请重试”
        if (banner) {
          banner.hidden = false;
          banner.dataset.level = "warning";
          banner.textContent = hasFrame ? "抓拍失败，请重试 · 保留最后画面" : "抓拍失败，请重试";
        }
        if (el("car-cam-source-text")) {
          el("car-cam-source-text").textContent = hasFrame
            ? "单帧抓拍失败，请重试（已保留最后画面）"
            : "抓拍失败，请重试";
        }
        if (el("hw-seq-count")) {
          el("hw-seq-count").textContent = hasFrame
            ? `抓拍失败，请重试 (#${String(state.liveSeq).padStart(4, "0")})`
            : "抓拍失败，请重试";
        }
        if (el("live-infer-ms") && !hasFrame) {
          el("live-infer-ms").textContent = "抓拍失败，请重试";
        }
        toast("抓拍失败，请重试", "warning");
      }
      el("device-dot").dataset.online = "false";
      return false;
    } finally {
      if (!isLoop) {
        if (state.liveRunEpoch === callEpoch) releaseCameraBackend();
        if (btn) btn.disabled = false;
        if (snapBtn) snapBtn.disabled = false;
      }
    }
  }

  function attachLiveEventSource(runEpoch) {
    if (!state.sseStreamAvailable || !state.liveRunning || state.liveRunEpoch !== runEpoch) return false;
    closeLiveEventSource();
    const url = `/api/device/events?client_id=${encodeURIComponent(CLIENT_ID)}&flip=${state.flipSeats ? "1" : "0"}&t=${Date.now()}`;
    const es = new EventSource(url);
    state.liveEventSource = es;
    es.onmessage = (ev) => {
      if (!state.liveRunning || state.liveRunEpoch !== runEpoch || state.liveEventSource !== es) return;
      try {
        const data = JSON.parse(ev.data);
        if (!data || typeof data.ok !== "boolean") return;
        if (data.ok && (!data.frame || !Array.isArray(data.pose_size))) return;
        state.mayHoldCaptureLease = true;
        if (data.ok && state.mjpegStreamAvailable && !state.liveStreamActive) {
          attachLiveMjpegStream(runEpoch);
        }
        // 单槽最新帧合并：同一 16.6ms VSync 刷新周期若连续到达多包 SSE，直接覆盖只渲染最新帧，零积压上屏
        state.pendingSsePayload = data;
        if (!state.liveSseRafId) {
          state.liveSseRafId = requestAnimationFrame(() => {
            state.liveSseRafId = 0;
            const latest = state.pendingSsePayload;
            state.pendingSsePayload = null;
            if (!latest || !state.liveRunning || state.liveRunEpoch !== runEpoch || state.liveEventSource !== es) return;
            if (!latest.ok) {
              const message = latest.error || "未收到有效推理帧";
              const banner = el("hud-banner");
              banner.hidden = false;
              banner.dataset.level = "warning";
              banner.textContent = message;
              el("car-cam-source-text").textContent = message;
              el("hw-seq-count").textContent = state.liveFrame ? `等待新帧 · 保留 #${state.liveSeq}` : "正在等待首帧";
              return;
            }
            state.liveFrame = latest.frame;
            state.livePoseSize = latest.pose_size;
            state.liveSeq = latest.seq || state.liveSeq + 1;
            if (latest.backend) state.activeBackend = latest.backend;
            if (latest.backend_label) state.activeBackendLabel = latest.backend_label;
            renderActiveFrame();
            updateHardwareGauges(latest.hardware, latest.infer_ms, latest.fps_equiv, state.liveSeq, latest.avg_fps, latest.backend_label);
            if (el("live-infer-ms")) {
              const avgStr = latest.avg_fps ? `平均 ${Number(latest.avg_fps).toFixed(1)} FPS · ` : "";
              const pwrStr = (latest.hardware && latest.hardware.power_w !== null && latest.hardware.power_w !== undefined)
                ? ` · 板载功率 ${Number(latest.hardware.power_w).toFixed(2)} W`
                : "";
              el("live-infer-ms").textContent = `${latest.source} · ${avgStr}六模型耗时 ${latest.infer_ms} ms${pwrStr}`;
            }
            if (el("car-cam-source-text")) {
              const bTag = latest.backend_label ? ` [${latest.backend_label}]` : "";
              el("car-cam-source-text").textContent = `${latest.source}${bTag} · 分辨率 ${latest.pose_size[0]}×${latest.pose_size[1]}`;
            }
            const f = latest.frame || {};
            const sigKey = `${f.driver_present}-${f.codriver_present}-${f.driver_belt_status}-${f.codriver_belt_status}-${f.driver_hand_raised}`;
            if (sigKey !== state.lastCopilotKey || state.liveSeq % 36 === 1) {
              state.lastCopilotKey = sigKey;
              runCopilotAnalysis();
            }
            renderVision(latest.vision);
          });
        }
      } catch (_) {}
    };
    es.onerror = () => {
      if (state.liveEventSource !== es) return;
      resetCue();
      closeLiveEventSource();
      if (state.liveRunning && state.liveRunEpoch === runEpoch && state.captureEnabled) {
        state.liveLoopTimer = setTimeout(() => {
          if (state.liveRunning && state.liveRunEpoch === runEpoch) {
            attachLiveEventSource(runEpoch);
          }
        }, 650);
      }
    };
    return true;
  }

  function startLiveContinuousLoop() {
    if (!state.captureEnabled || state.liveRunning) return;
    state.liveRunning = true;
    const runEpoch = ++state.liveRunEpoch;
    if (el("btn-live-loop")) el("btn-live-loop").textContent = "停止连续巡检";
    if (liveImg.hidden) {
      const banner = el("hud-banner");
      if (banner) {
        banner.hidden = false;
        banner.dataset.level = "warning";
        banner.textContent = "正在等待首帧…";
      }
      if (el("hw-seq-count")) el("hw-seq-count").textContent = "正在等待首帧";
      if (el("car-cam-source-text")) el("car-cam-source-text").textContent = "正在连接摄像头并等待首帧画面…";
    }
    syncCarModeUI();
    const tick = async () => {
      if (!state.liveRunning || state.liveRunEpoch !== runEpoch || !state.captureEnabled) return;
      const ok = await captureLiveOnce(false, true, runEpoch);
      if (!state.liveRunning || state.liveRunEpoch !== runEpoch || !state.captureEnabled) return;
      if (ok && state.sseStreamAvailable && attachLiveEventSource(runEpoch)) {
        return;
      }
      const paceMs = state.liveStreamActive
        ? 4
        : (state.terminalMode === "car_screen" ? 12 : 80);
      state.liveLoopTimer = setTimeout(tick, ok ? paceMs : 1200);
    };
    tick();
  }

  el("btn-live-once").addEventListener("click", () => {
    if (!state.captureEnabled) return;
    stopLiveLoop(false, false);
    captureLiveOnce(true, false);
  });
  el("btn-live-loop").addEventListener("click", () => {
    if (!state.captureEnabled) return;
    if (state.liveRunning) {
      stopLiveLoop(true, true);
      return;
    }
    switchSpace("demo");
    state.carMode = "camera";
    syncCarModeUI();
    startLiveContinuousLoop();
  });
  el("btn-live-back").addEventListener("click", () => {
    switchCarMode("playback");
    switchSpace("demo");
  });

  if (el("btn-car-live-pause")) {
    el("btn-car-live-pause").addEventListener("click", () => {
      if (!state.captureEnabled) return;
      if (state.liveRunning) {
        stopLiveLoop(true, true);
      } else {
        startLiveContinuousLoop();
      }
    });
  }
  if (el("btn-car-live-snap")) {
    el("btn-car-live-snap").addEventListener("click", async () => {
      if (!state.captureEnabled) return;
      stopLiveLoop(false, false);
      await captureLiveOnce(false, false);
    });
  }
  if (el("btn-car-back-playback")) {
    el("btn-car-back-playback").addEventListener("click", () => switchCarMode("playback"));
  }

  // =========================================================================
  // 测试组 30 秒区间打标与自动指标核算
  // =========================================================================
  function renderGtIntervalPills() {
    const box = el("gt-iv-list");
    box.innerHTML = "";
    state.gtIntervals.forEach((iv, i) => {
      const pill = document.createElement("span");
      pill.className = "iv-pill";
      pill.innerHTML = `<span>${iv.start.toFixed(3)}s ~ ${iv.end.toFixed(3)}s</span><button type="button" title="移除">×</button>`;
      pill.querySelector("button").addEventListener("click", () => {
        state.gtIntervals.splice(i, 1);
        renderGtIntervalPills();
        renderTimelineHeatmap();
        el("gt-saved-hint").textContent = "区间已变更（点击保存重算）";
      });
      box.appendChild(pill);
    });
  }

  let shownEval = null;
  let detailKey = null;
  let summaryRequest = 0;
  const pendingSaves = new Map();
  const detailButtons = document.querySelectorAll(".eval-grid [data-detail]");
  detailButtons.forEach(btn => { btn.disabled = true; });
  const percentage = value => value == null ? "—" : value.toFixed(2) + "%";

  function ratio(value, hits, total, missing) {
    return value == null ? "— " + missing : percentage(value) + " (" + hits + "/" + total + ")";
  }

  function showDetail(key) {
    const panel = el("ev-detail");
    detailKey = key;
    panel.hidden = !key;
    detailButtons.forEach(btn => btn.setAttribute("aria-expanded", String(btn.dataset.detail === key)));
    if (!key) return;

    const ev = shownEval;
    const table = el("ev-table");
    table.replaceChildren();
    function row(values, header = false) {
      const tr = table.insertRow();
      values.forEach((value, i) => {
        const cell = document.createElement(header || !i ? "th" : "td");
        if (header || !i) cell.scope = header ? "col" : "row";
        cell.textContent = value;
        tr.appendChild(cell);
      });
      return tr.cells;
    }
    if (key === "belt") {
      const names = ["规范系好", "未系", "仅腰带"];
      const unknown = ev.belt_matrix.some(line => line[3]);
      el("ev-detail-title").textContent = "安全带三态混淆矩阵";
      row(["真值 ↓／预测 →", ...names, ...(unknown ? ["未输出"] : []), "样本数", "召回率", "F1"], true);
      names.forEach((name, i) => {
        const cells = row([name, ...ev.belt_matrix[i].slice(0, unknown ? 4 : 3),
          ev.belt_support[i], percentage(ev.belt_recall_pct[i]), percentage(ev.belt_f1_pct[i])]);
        cells[i + 1].className = "correct";
        if (i === 2) cells[1].className = "risk";
      });
      el("ev-explain").textContent = "按已检出且有系带真值的座位帧统计。绿色为判对数，黄色为仅腰带误判成规范系好的次数。三类真值齐全时，将各类 F1 等权平均。";
    } else {
      const seat = key === "seat";
      el("ev-detail-title").textContent = seat ? "分座位占用识别" : "分座位属性准确率";
      row(seat ? ["座位", "在座检出率", "空座误报率"] : ["座位", "年龄段", "性别"], true);
      for (const [role, name] of [["driver", "主驾"], ["codriver", "副驾"]]) {
        const s = ev.seat_counts[role];
        row(seat ? [name, ratio(s.occupant_det_rate_pct, s.detected, s.occupied, "无在座样本"),
          ratio(s.empty_seat_fpr_pct, s.false_occupied, s.empty, "无空座样本")]
          : [name, ratio(s.age_accuracy_pct, s.age_hits, s.age_total, "无有效样本"),
            ratio(s.gender_accuracy_pct, s.gender_hits, s.gender_total, "无有效样本")]);
      }
      el("ev-explain").textContent = seat ? "每帧每个座位各计一次。检出率以真实在座数为分母，误报率以真实空座数为分母。"
        : "仅计入真值与预测均有效的属性。年龄段和性别分别计数，总准确率按全部参评属性的判对数计算。";
    }
  }

  detailButtons.forEach(btn => btn.addEventListener("click", () => {
    showDetail(detailKey === btn.dataset.detail ? null : btn.dataset.detail);
    if (detailKey) el("ev-detail").focus();
  }));
  el("ev-close").addEventListener("click", () => {
    document.querySelector('.eval-grid [aria-expanded="true"]').focus();
    showDetail(null);
  });

  function renderMetrics(ev) {
    shownEval = ev;
    const summary = ev.clip_count != null;
    el("ev-summary").setAttribute("aria-pressed", String(summary));
    el("ev-current").setAttribute("aria-pressed", String(!summary));
    el("ev-scope-note").textContent = summary ? ev.clip_count + " 段 · " + ev.frame_count + " 帧 · 仅汇总已保存真值"
      : ev.frame_count + " 帧 · " + (ev.has_gt ? "已标注" : "未标注");
    const put = (key, value) => { el("ev-" + key).textContent = value; };
    const hasLabels = ev.has_gt && ev.seat_counts;
    const count = (key, value, hits, total, empty) => put(key, hasLabels ? ratio(value, hits, total, empty) : "—");
    put("occ-rate", "检出 " + (hasLabels ? ratio(ev.occupant_det_rate_pct, ev.detected, ev.occupied, "无在座样本") : "—"));
    put("empty-fpr", "误报 " + (hasLabels ? ratio(ev.empty_seat_fpr_pct, ev.false_occupied, ev.empty, "无空座样本") : "—"));
    count("attr-acc", ev.attr_accuracy_pct, ev.attr_hits, ev.attr_total, "无有效属性");
    if (ev.attr_total) {
      const active = Object.values(ev.seat_counts).map(seat => seat.age_total + seat.gender_total > 0);
      if (!active[0] || !active[1]) el("ev-attr-acc").textContent += active[0] ? " · 仅主驾" : " · 仅副驾";
    }
    count("belt-acc", ev.belt_accuracy_pct, ev.belt_hits, ev.belt_total, "无系带样本");
    put("macro", ev.belt_macro_f1_pct == null && hasLabels
      ? "— 真值覆盖 " + ev.belt_support.filter(Boolean).length + "/3 类" : percentage(ev.belt_macro_f1_pct));
    count("waist", ev.waist_as_fastened_pct, ev.belt_matrix?.[2][0], ev.belt_support?.[2], "无仅腰带样本");
    const flips = "(" + ev.belt_raw_flips + "→" + ev.belt_voted_flips + ")";
    put("flip-red", !ev.frame_count ? "—" : percentage(ev.belt_flip_reduction_pct) + " " + flips);
    count("hand-rec", ev.hand_interval_recall_pct, ev.hand_hits, ev.gt_hand_intervals, "无真值事件");
    count("hand-prec", ev.hand_interval_precision_pct, ev.hand_hits, ev.predicted_hand_intervals, "无预测告警");
    count("tiou", ev.hand_tiou_pct, ev.hand_intersection_frames, ev.hand_union_frames, "无有效区间");
    put("latency", ev.first_alert_latency_ms == null ? "—" : ev.first_alert_latency_ms + " ms (" + ev.latency_count + " 次均值)");
    put("far", ev.far_per_min == null ? "—" : ev.far_per_min + " 次/分 (" + ev.hand_false_triggers + " 次 / " + ev.normal_seconds + " s)");
    const range = ev.pose_reduction_range;
    put("pose-red", range ? range.join("% ~ ") + "%（各片范围）" : ev.pose_jitter_reduction_pct == null ? "—"
      : percentage(ev.pose_jitter_reduction_pct) + " (" + ev.pose_raw_jitter_px + "→" + ev.pose_smooth_jitter_px + " px)");
    detailButtons.forEach(btn => { btn.disabled = !hasLabels; });
    showDetail(hasLabels ? detailKey : null);
  }

  el("ev-current").addEventListener("click", () => {
    ++summaryRequest;
    if (state.currentEval) renderMetrics(state.currentEval);
  });
  el("ev-summary").addEventListener("click", async () => {
    const request = ++summaryRequest;
    try {
      const resp = await apiFetch("/api/eval/summary");
      if (!resp.ok) throw new Error();
      const summary = await resp.json();
      if (request === summaryRequest) renderMetrics(summary);
    } catch (_) {
      if (request === summaryRequest) toast("汇总加载失败，请重试", "danger");
    }
  });

  function applyEvalResultToUI(ev) {
    ++summaryRequest;
    state.currentEval = ev;
    el("ev-current").disabled = false;
    el("gt-editor").disabled = !ev.frame_count;
    renderMetrics(ev);
    const gt = ev.gt;
    for (const [id, role] of [["drv", "driver"], ["cod", "codriver"]]) {
      el("gt-" + id + "-present").value = String(gt?.[role + "_present"] ?? (id === "drv"));
      for (const field of ["belt", "age", "gender"]) {
        el("gt-" + id + "-" + field).value = gt?.[role + "_" + field] || "ignore";
      }
    }
    if (gt && typeof gt.flip_seats === "boolean" && gt.flip_seats !== state.flipSeats) {
      el("tog-flip").checked = gt.flip_seats;
      el("tog-flip").dispatchEvent(new Event("change"));
    }
    state.gtIntervals = (gt?.hand_intervals || []).map(x => ({ start: Number(x.start), end: Number(x.end) }))
      .sort((a, b) => a.start - b.start);
    el("gt-saved-hint").textContent = gt ? "当前片段真值 · " + (gt.updated_at || "基准集") : "当前片段尚未标注，仅展示时序稳定性";
    el("btn-save-gt").disabled = !ev.frame_count;
    renderGtIntervalPills();
    renderTimelineHeatmap();
  }

  async function loadEvalForClip(clipId) {
    const token = state.selectToken;
    try {
      // 切回同一片段时先等上次写入结束，再读取包括其他标注者修改在内的最新真值。
      const pending = pendingSaves.get(clipId);
      if (pending) await pending;
      if (token !== state.selectToken) return;
      const resp = await apiFetch(`/api/eval/clip/${encodeURIComponent(clipId)}`, { cache: "no-store" });
      if (!resp.ok) throw new Error();
      const ev = await resp.json();
      if (token !== state.selectToken) return;
      applyEvalResultToUI(ev);
    } catch (_) {
      if (token === state.selectToken) el("gt-saved-hint").textContent = "真值加载失败，请重新选择片段";
    }
  }

  function currentPlayTimeSec() {
    const clip = state.currentClip;
    if (!clip || !clip.frames || !clip.frames.length) return 0;
    return clip.frames[state.currentFrameIdx].time;
  }

  el("btn-use-playhead-a").addEventListener("click", () => {
    el("iv-start-input").value = currentPlayTimeSec();
  });
  el("btn-use-playhead-b").addEventListener("click", () => {
    el("iv-end-input").value = currentPlayTimeSec();
  });
  function intervalError(intervals) {
    if (intervals.length && el("gt-drv-present").value !== "true") return "主驾为空座，请先移除抬手区间或修正在座状态";
    for (let i = 0; i < intervals.length; i++) {
      const {start, end} = intervals[i];
      if (!(0 <= start && start < end && end <= state.currentClip.duration)) return "标注区间超出当前视频时长";
      if (i && intervals[i - 1].end > start) return "抬手区间重复或重叠，请先调整起止时间";
    }
    return "";
  }

  el("btn-add-iv").addEventListener("click", () => {
    const a = el("iv-start-input").valueAsNumber;
    const b = el("iv-end-input").valueAsNumber;
    if (!Number.isFinite(a) || !Number.isFinite(b)) return toast("请填写起止时间", "warning");
    const start = Math.min(a, b);
    const end = Math.max(a, b);
    if (end - start < 0.15 - 1e-9) return toast("区间长度至少为 0.15 秒", "warning");
    const intervals = [...state.gtIntervals, { start, end }].sort((x, y) => x.start - y.start);
    const error = intervalError(intervals);
    if (error) return toast(error, "warning");
    state.gtIntervals = intervals;
    renderGtIntervalPills();
    renderTimelineHeatmap();
    el("gt-saved-hint").textContent = "新区间已添加（点击下方保存重算）";
  });

  el("btn-save-gt").addEventListener("click", async () => {
    if (!state.currentClip || !state.currentEval) return;
    const clipId = state.currentClip.id;
    if (pendingSaves.has(clipId)) return;
    const error = intervalError(state.gtIntervals);
    if (error) return toast(error, "warning");
    const token = state.selectToken;
    const body = {
      gt_revision: state.currentEval.gt_revision,
      codriver_age: el("gt-cod-age").value,
      codriver_gender: el("gt-cod-gender").value,
      driver_present: el("gt-drv-present").value === "true",
      codriver_present: el("gt-cod-present").value === "true",
      driver_belt: el("gt-drv-belt").value,
      codriver_belt: el("gt-cod-belt").value,
      driver_age: el("gt-drv-age").value,
      driver_gender: el("gt-drv-gender").value,
      flip_seats: state.flipSeats,
      hand_intervals: state.gtIntervals
    };
    el("gt-editor").disabled = true;
    el("tog-flip").disabled = true;
    el("gt-saved-hint").textContent = "正在保存当前片段…";
    const task = saveAnnotation(clipId, body, token);
    pendingSaves.set(clipId, task);
    try {
      await task;
    } finally {
      pendingSaves.delete(clipId);
      if (token === state.selectToken) {
        el("gt-editor").disabled = false;
        el("tog-flip").disabled = false;
      }
    }
  });

  async function saveAnnotation(clipId, body, token) {
    const ctrl = new AbortController();
    const timeout = setTimeout(() => ctrl.abort(), 15000);
    try {
      const resp = await apiFetch(`/api/eval/clip/${encodeURIComponent(clipId)}`, {
        method: "POST",
        signal: ctrl.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      const ev = await resp.json();
      if (!resp.ok) throw new Error(ev.error || "真值保存失败，请重试");
      if (token === state.selectToken) {
        applyEvalResultToUI(ev);
        toast("已保存并重算当前片段指标", "success");
      }
    } catch (err) {
      const message = ctrl.signal.aborted
        ? "保存超时，请重新选择片段核对保存结果"
        : err.message || "真值保存失败，请检查网络连接";
      if (token === state.selectToken) el("gt-saved-hint").textContent = message;
      toast(clipId + " · " + message, "danger");
    } finally {
      clearTimeout(timeout);
    }
  }

  // 初始化启动：优先将全部带宽留给首帧视频与帧序列，并等待能力检测完成再按需响应 #camera 深链接
  Promise.all([
    refreshClipList("driver-gesture"),
    pollDeviceStatus(true)
  ]).then(() => {
    if (requestedMode === "eval") {
      switchSpace("collab");
      switchToolTab("eval");
    } else if (window.location.hash === "#camera" && state.captureEnabled) {
      switchCarMode("camera");
    }
  });
  window.addEventListener("keydown", (ev) => {
    // 离线车载屏模式下拦截 F1，防止 Chromium 弹出外网谷歌帮助页遮挡全屏座舱
    if (ev.key === "F1" && state.terminalMode === "car_screen") {
      ev.preventDefault();
    }
  });
  window.addEventListener("pagehide", () => {
    detachLiveMjpegStream(false);
    stopLiveLoop(false, false);
    releaseCameraBackend(true);
  });
  setInterval(() => pollDeviceStatus(false), 20000);
})();
