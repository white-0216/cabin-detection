const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const CABIN_PLATFORM_DIR = path.resolve(__dirname, "..");

const VALID_PNG =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

function makeValidPayload(seq, inferMs) {
  return {
    ok: true,
    seq,
    source: "树莓派 5 本机摄像头 (/dev/video0)",
    infer_ms: inferMs,
    fps_equiv: Number((1000 / inferMs).toFixed(1)),
    pose_size: [1280, 720],
    image_data_url: VALID_PNG,
    hardware: { cpu_temp_c: 52.3, rss_mb: 214.5, cpu_freq_ghz: 2.4, power_w: 4.77, core_power_w: 2.80 },
    frame: {
      time: 0,
      driver_present: true,
      codriver_present: false,
      driver_belt_status: "normal",
      codriver_belt_status: "unknown",
      driver_hand_raised: false,
      driver_keypoints: [],
      codriver_keypoints: []
    }
  };
}

function startHarnessServer(captureEnabled) {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), "cabin-ui-"));
  const pyScript = `
import sys, threading, time
from pathlib import Path
from http.server import ThreadingHTTPServer
sys.path.insert(0, r'${CABIN_PLATFORM_DIR}')
import server
server.CTX = server.AppContext("", "", "", None, local_open=True, car_screen=False, data_dir=Path(sys.argv[1]))
server.CTX.pi_bridge.enable_lan_probe = False
enabled = ${captureEnabled ? "True" : "False"}
server.CTX.pi_bridge.has_local_v4l2_camera = lambda: enabled
hold_seq = 0
entered = threading.Event()
resume = threading.Event()
released = threading.Event()
release_requested = threading.Event()
stall = threading.Event()

class HarnessHandler(server.CabinHTTPHandler):
    def do_POST(self):
        global hold_seq
        if self.path.startswith("/test/hold/"):
            hold_seq = int(self.path.rsplit("/", 1)[1])
            entered.clear()
            resume.clear()
            released.clear()
            release_requested.clear()
        elif self.path == "/test/entered":
            assert entered.wait(5), "frame did not enter inference"
        elif self.path == "/test/resume":
            resume.set()
        elif self.path == "/test/released":
            assert released.wait(5), "camera was not released"
        elif self.path == "/test/watch-release":
            released.clear()
        elif self.path == "/test/release-requested":
            assert release_requested.wait(5), "release request did not reach server"
        elif self.path == "/test/video-on":
            server.CTX.video_vision_enabled = lambda: True
            server.review_video = lambda repo, clip, index, flip, budget, config: dict(
                seq=index+1, start=clip["frames"][index]["time"], index=index,
                state="match", labels=["饮水"], ms=800)
        elif self.path == "/test/video-off":
            server.CTX.video_vision_enabled = lambda: False
        elif self.path == "/test/visual-match":
            body = self._read_json_body()
            server.CTX.car_screen = True
            row = dict(kind="vision", state="observed", start=2.5, seq=22, id="vision@2500#22",
                       labels=["手机贴耳", "单手握盘"])
            server.CTX.vision.records.append((body["client_id"], "test-match", row))
        elif self.path == "/test/stall":
            stall.set()
        elif self.path == "/api/device/capture" and stall.is_set():
            stall.clear()
            self._read_json_body()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "200")
            self.end_headers()
            self.wfile.write(b'{"ok":true,')
            self.wfile.flush()
            self.connection.settimeout(5)
            try:
                self.connection.recv(1)
            finally:
                self.close_connection = True
            return
        else:
            if self.path == "/api/device/release":
                release_requested.set()
            return super().do_POST()
        self._send_json({"ok": True})

def mock_capture_cam(pi_bridge, pi_ssh_key=None):
    return b"MOCK_JPEG", "mock-v4l2"
def mock_infer(raw_jpg, source_desc, flip_seats=False):
    server.CTX.engine._live_seq += 1
    seq = server.CTX.engine._live_seq
    if seq == hold_seq and not resume.is_set():
        entered.set()
        assert resume.wait(6), "test did not release held frame"
    time.sleep(0.08)
    return {
        "ok": True,
        "seq": seq,
        "source": "树莓派 5 本机摄像头 (/dev/video0)",
        "infer_ms": 88,
        "fps_equiv": 11.4,
        "pose_size": [1280, 720],
        "image_data_url": "${VALID_PNG}",
        "hardware": {"cpu_temp_c": 51.0, "rss_mb": 205.0, "cpu_freq_ghz": 2.4, "power_w": 4.65, "core_power_w": 2.79},
        "frame": {"time": 0, "driver_present": True, "codriver_present": False, "driver_belt_status": "normal", "codriver_belt_status": "unknown", "driver_hand_raised": False}
    }
server.capture_pi_camera_jpeg = mock_capture_cam
server.CTX.engine.infer_single_jpeg = mock_infer
release_camera = server.release_local_camera
def record_release(engine):
    release_camera(engine)
    released.set()
server.release_local_camera = record_release
srv = ThreadingHTTPServer(("127.0.0.1", 0), HarnessHandler)
print(f"READY http://127.0.0.1:{srv.server_address[1]}", flush=True)
srv.serve_forever()
`;
  const child = spawn(process.env.PYTHON || "python", ["-u", "-c", pyScript, tempDir], {
    cwd: CABIN_PLATFORM_DIR,
    env: { ...process.env, CABIN_DEMO_MODE: "unified", CABIN_LLM_PROVIDER: "qwen",
      CABIN_LLM_API_KEY: captureEnabled ? "fixture-browser-shared" : "",
      CABIN_LLM_BASE_URL: "https://dashscope.aliyuncs.com/compatible-mode/v1",
      CABIN_LLM_MODEL: "qwen3.7-flash", CABIN_CPA_API_KEY: "", CABIN_LLM_MAX_REQUESTS: "0" }
  });
  child.once("exit", () => fs.rmSync(tempDir, { recursive: true, force: true, maxRetries: 3 }));
  const baseUrlPromise = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("Harness server startup timeout")), 12000);
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => {
      out += d.toString();
      const m = out.match(/READY (http:\/\/127\.0\.0\.1:\d+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    child.stderr.on("data", (d) => {
      err += d.toString();
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Harness exited early (${code}): ${err}`));
    });
  });
  return { child, baseUrlPromise };
}

(async () => {
  const srvEnabled = startHarnessServer(true);
  const srvDisabled = startHarnessServer(false);

  let browser;
  try {
    const [basePiUrl, baseNoPiUrl] = await Promise.all([srvEnabled.baseUrlPromise, srvDisabled.baseUrlPromise]);
    const launchOpts = { headless: true };
    if (process.env.BROWSER_EXECUTABLE_PATH) launchOpts.executablePath = process.env.BROWSER_EXECUTABLE_PATH;
    else if (process.env.BROWSER_CHANNEL) launchOpts.channel = process.env.BROWSER_CHANNEL;
    else launchOpts.channel = "msedge";
    browser = await chromium.launch(launchOpts);
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    ctx.setDefaultTimeout(8000);
    async function control(action) {
      const resp = await ctx.request.post(`${basePiUrl}/test/${action}`);
      assert.equal(resp.status(), 200, action);
    }

    // =========================================================================
    // 1. [P2-2] Pi-less environment: ?mode=car and /#camera never trigger capture or retry
    // =========================================================================
    const pageCarNoPi = await ctx.newPage();
    let captureReqsNoPi = 0;
    pageCarNoPi.on("request", (req) => {
      if (req.url().endsWith("/api/device/capture")) captureReqsNoPi += 1;
    });
    await pageCarNoPi.goto(`${baseNoPiUrl}/?mode=car`);
    const highlighted = await pageCarNoPi.evaluate(() => {
      const ctx = document.createElement("canvas").getContext("2d");
      const stageRenderer = new window.CabinStageRenderer(ctx.canvas);
      const seen = new Set();
      const lineTo = ctx.lineTo.bind(ctx);
      ctx.lineTo = (x, y) => {
        if (ctx.strokeStyle === "#ff5e62" || ctx.strokeStyle === "#ff5d6c") {
          if (x === 80 && y === 40) seen.add("left");
          if (x === 20 && y === 40) seen.add("right");
        }
        lineTo(x, y);
      };
      const rig = {
        shL: [70, 80], shR: [30, 80], hipL: [70, 110], hipR: [30, 110],
        lElb: [85, 60], rElb: [15, 60], lWri: [80, 40], rWri: [20, 40],
        neck: [50, 78], pelvis: [50, 110], head: [50, 55], headRad: 0
      };
      const pts = [null, null, null, null, null, rig.shL, rig.shR, rig.lElb, rig.rElb, rig.lWri, rig.rWri];
      return ["left", "right", "both", null].map(handSide => {
        seen.clear();
        stageRenderer._drawSeatSkeleton(ctx, pts, p => p, {
          seatRole: "driver", color: "#4ee3d4", handAlert: true, handSide, stageW: 200
        });
        const stage = [...seen].sort();
        seen.clear();
        window.CabinDigitalTwinRenderer.prototype._drawRiggedOccupant(
          ctx, 0, 0, 1, "#4ee3d4", {}, rig, true, handSide, false
        );
        return [stage, [...seen].sort()];
      });
    });
    const expectedArms = [["left"], ["right"], ["left", "right"], ["left", "right"]];
    assert.deepEqual(highlighted, expectedArms.map(arms => [arms, arms]));
    console.log("[PASS] Both canvases honor left/right/both and legacy geometry fallback");
    await pageCarNoPi.waitForTimeout(900);
    assert.equal(await pageCarNoPi.locator('[data-car-mode="camera"]').isHidden(), true, "camera button hidden when capture_enabled=false");
    assert.equal(captureReqsNoPi, 0, "?mode=car without Pi must trigger 0 captures");

    const pageHashNoPi = await ctx.newPage();
    let captureReqsHashNoPi = 0;
    pageHashNoPi.on("request", (req) => {
      if (req.url().endsWith("/api/device/capture")) captureReqsHashNoPi += 1;
    });
    await pageHashNoPi.goto(`${baseNoPiUrl}/#camera`);
    await pageHashNoPi.waitForTimeout(1000);
    await pageHashNoPi.click('[data-space="collab"]');
    await pageHashNoPi.waitForSelector(".module-walkthrough");
    const modules = pageHashNoPi.locator("#module-tabs .module-tab-card");
    assert.equal(await modules.count(), 4);
    for (let i = 0; i < 4; ++i) {
      await modules.nth(i).locator(".module-tab-title").click();
      assert.match(await pageHashNoPi.innerText(".module-walkthrough"), /现场复核/);
      assert.ok((await pageHashNoPi.getAttribute(".focus-top-left .gh-guide-btn", "href")).endsWith("#module-0" + (i + 1)));
      if (i === 2) assert.match(await pageHashNoPi.innerText("#team-board-grid"), /driver_vision.py/);
    }
    await pageHashNoPi.click('[data-tool-tab="spec"]');
    assert.equal(await pageHashNoPi.locator("#tool-panel-spec tbody tr").count(), 6);
    assert.match(await pageHashNoPi.innerText("#tool-panel-spec"), /12 项自动核算/);
    await pageHashNoPi.click('[data-tool-tab="upload"]');
    console.log("[PASS] Delivery guide, four module anchors and six acceptance categories");
    assert.equal(await pageHashNoPi.locator('[data-tool-tab="pi"]').isHidden(), true, "pi tool tab hidden when capture_enabled=false");
    assert.equal(captureReqsHashNoPi, 0, "/#camera without Pi must trigger 0 captures and 0 retries");
    console.log("[PASS P2-2] ?mode=car and /#camera stay disabled with 0 capture requests when no Pi is attached");
    await pageCarNoPi.close();

    await pageHashNoPi.click('[data-space="demo"]');
    await pageHashNoPi.waitForSelector(".top-actions #copilot-open:enabled");
    for (const [width,height] of [[1366,768], [390,844]]) {
      await pageHashNoPi.setViewportSize({width, height});
      await pageHashNoPi.click("#copilot-open");
      await pageHashNoPi.waitForSelector("#assistant-form button:enabled");
      assert.equal(await pageHashNoPi.innerText("#assistant-video"), "视频回放");
      assert.ok(await pageHashNoPi.locator(".assistant-content").evaluate(
        node => node.scrollWidth <= node.clientWidth + 1), "assistant must fit the viewport");
      await pageHashNoPi.click("#assistant-close");
    }
    await pageHashNoPi.setViewportSize({width:1280, height:800});
    await pageHashNoPi.click('[data-space="collab"]');
    assert.ok(await pageHashNoPi.locator("#copilot-open").isHidden());
    assert.equal(captureReqsHashNoPi, 0);
    console.log("[PASS] Web video assistant opens at desktop and mobile widths without a camera request");

    // 当前片段与汇总共用详情区，切换统计范围不改写真值。测试数据仅写入临时目录。
    await control("video-on");
    const web = await ctx.newPage();
    const framesSent = [], videoAlerts = [], cameraCalls = [];
    web.on("request", req => {
      if (req.url().endsWith("/api/video/vision")) framesSent.push(req.postDataJSON());
      if (req.url().endsWith("/api/copilot/analyze") && req.postDataJSON().visual_alert)
        videoAlerts.push(req.postDataJSON());
      if (/\/api\/device\/(capture|events|vision|stream)/.test(req.url())) cameraCalls.push(req.url());
    });
    await web.goto(basePiUrl + "/");
    await web.waitForSelector("#clip-strip .clip-chip");
    const blocked = await web.evaluate(async () => {
      await document.fonts.ready;
      const strip = document.getElementById("clip-strip");
      const extra = ["低头看手机", "手机贴耳", "举瓶喝水", "单手托头"].map(name => {
        const b = strip.firstElementChild.cloneNode(true);
        b.textContent = name + " 16s";
        strip.append(b);
        return b;
      });
      const hits = extra.filter(b => {
        const r = b.getBoundingClientRect();
        return !b.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
      }).length;
      extra.forEach(b => b.remove());
      return hits;
    });
    assert.equal(blocked, 0, "Playback switches must not cover added clips");
    await web.click('[data-clip-id="driver-gesture"].clip-chip');
    await web.waitForSelector("#video-review:visible");
    const review = web.locator("#video-review");
    assert.equal(await review.innerText(), "千问智能识别 · 关");
    assert.equal(await review.getAttribute("aria-pressed"), "false");
    const reviewWidth = (await review.boundingBox()).width;
    // Web 完整端必须展示专属三级端云架构溯源坞 (#web-ai-dock)，且隐藏车载触控屏专属底部双舱台 (#car-ai-console)
    assert.equal(await web.isVisible("#web-ai-dock"), true, "Web terminal should display #web-ai-dock");
    assert.equal(await web.isVisible("#car-ai-console"), false, "Web terminal must hide #car-ai-console");
    assert.equal(await web.locator("#web-ai-dock .web-arch-card").count(), 3);
    assert.ok((await web.locator('#timeline-heat [data-kind="vision_mark"]').count()) >= 1, "Timeline should mark vision candidate timestamps");
    const webPaneAlign = await web.evaluate(() => {
      const l = document.querySelector("#viewport-frame").getBoundingClientRect().top;
      const r = document.querySelector("#twin-frame").getBoundingClientRect().top;
      return Math.abs(l - r);
    });
    assert.ok(webPaneAlign <= 0.5, `Left and right stage frames must align horizontally (diff=${webPaneAlign}px)`);
    await web.waitForSelector('#btn-stage-llm-switch[aria-checked="true"]');
    await web.click("#video-review");
    await web.waitForSelector("#video-privacy:visible");
    assert.equal(await web.innerText("#vision-title"), "千问多模态危险行为识别");
    assert.match(await web.innerText("#video-privacy"), /切换视频仍会继续识别/);
    await web.click("#vision-cancel");
    assert.deepEqual(framesSent, []);
    await web.click("#btn-stage-auto-ai");
    await web.click("#video-review");
    await web.click("#vision-enable");
    assert.equal(await review.innerText(), "千问智能识别 · 开");
    assert.equal((await review.boundingBox()).width, reviewWidth);
    for (const width of [320, 390]) {
      await web.setViewportSize({width, height: 844});
      const a = await review.boundingBox(), b = await web.locator("#video-once").boundingBox();
      assert.ok(a.x >= 0 && a.x + a.width <= b.x && b.x + b.width <= width, "Recognition controls must fit at " + width);
    }
    await web.setViewportSize({width: 1280, height: 800});
    await web.click("#btn-play");
    await web.waitForFunction(() => document.querySelector("#vision-result").textContent.includes("疑似饮水"));
    await web.evaluate(() => document.querySelector("#stage-video").pause());
    assert.equal(framesSent.length, 1);
    assert.equal(framesSent[0].clip_id, "driver-gesture");
    assert.equal(framesSent[0].consent, true);
    assert.equal(framesSent[0].index, 41);
    assert.match(await web.innerText("#vision-result"), /千问视觉 · 800 ms/);
    assert.match(await web.innerText("#copilot-provider"), /本地规则 · 请求/);
    assert.equal(videoAlerts.length, 1);
    await web.click("#copilot-open");
    await web.waitForSelector("#assistant-form button:enabled");
    assert.match(await web.innerText("#assistant-answer"), /疑似饮水/);
    await web.fill("#assistant-input", "喝水几次？");
    await web.click("#assistant-form button");
    await web.waitForSelector("#assistant-form button:enabled");
    assert.match(await web.innerText("#assistant-answer"), /1 条记录/);
    await web.locator("#assistant-links button").filter({hasText:"饮水"}).click();
    await web.waitForFunction(() => document.querySelector("#timeline-readout").textContent.includes("0042"));
    await web.click("#video-once");
    assert.match(await web.innerText("#vision-result"), /复用记录 · 千问视觉 · 800 ms/);
    assert.equal(framesSent.length, 1);
    assert.equal(await web.locator('#web-behavior-tags [data-hit="true"]').count(), 1);
    await web.evaluate(() => { document.querySelector("#stage-video").currentTime = 0; });
    await web.waitForFunction(() => document.querySelector("#timeline-readout").textContent.includes("0001"));
    assert.equal(await web.locator('#web-behavior-tags [data-hit="true"]').count(), 0, "Future labels must clear on rewind");
    await web.click('[data-clip-id="front-alert"].clip-chip');
    await web.waitForFunction(() => {
      const video = document.querySelector("#stage-video");
      return video.dataset.clipId === "front-alert" && video.readyState >= 2 &&
        document.querySelector("#video-review").offsetWidth > 0;
    });
    assert.equal(await web.getAttribute("#video-review", "aria-pressed"), "true");
    assert.equal(await web.isVisible("#vision-consent"), false);
    assert.equal(await web.isVisible("#vision-result"), false, "Do not carry over previous clip evidence");
    assert.equal(framesSent.length, 1, "Switching clips alone must not send an image");
    await web.locator('.jump-pill[data-level="vision"]').first().click();
    await web.waitForFunction(() => !document.querySelector("#stage-video").seeking &&
      document.querySelector("#timeline-readout").textContent.includes("0114"));
    assert.equal(await web.evaluate(() => document.querySelector("#stage-video").paused), true);
    assert.equal(framesSent.length, 1, "Seeking to a candidate while paused must not send images");
    await web.evaluate(() => { document.querySelector("#stage-video").currentTime = 3.3; });
    await web.waitForFunction(() => !document.querySelector("#stage-video").seeking &&
      document.querySelector("#timeline-readout").textContent.includes("03.30s"));
    await web.click("#btn-play");
    await web.waitForFunction(() => {
      const result = document.querySelector("#vision-result");
      return !result.hidden && result.textContent.includes("疑似饮水");
    });
    await web.evaluate(() => document.querySelector("#stage-video").pause());
    assert.equal(framesSent.length, 2);
    assert.equal(framesSent[1].clip_id, "front-alert");
    assert.equal(framesSent[1].index, 113, "New clip must use its own first trigger and cooldown");
    await web.click("#video-review");
    await web.waitForSelector('#video-review[aria-pressed="false"]');
    await web.evaluate(() => { document.querySelector("#stage-video").currentTime = 1.5; });
    await web.waitForFunction(() => document.querySelector("#timeline-readout").textContent.includes("01.50s"));
    await web.click("#video-review");
    await web.click("#vision-single");
    await web.waitForFunction(() => {
      const result = document.querySelector("#vision-result");
      return !result.hidden && result.textContent.includes("疑似饮水");
    });
    assert.equal(framesSent.length, 3);
    assert.equal(framesSent[2].clip_id, "front-alert");
    assert.equal(await web.getAttribute("#video-review", "aria-pressed"), "false");
    assert.deepEqual(cameraCalls, []);
    console.log("[PASS] Video review consent, cross-clip triggers, proactive, QA, seek and single review");
    await web.click('[data-clip-id="driver-gesture"].clip-chip');
    await web.waitForFunction(() => document.querySelector("#stage-video").readyState >= 2 &&
      document.querySelector("#timeline-readout").textContent.includes("0270"));
    assert.equal(await web.getAttribute("#video-review", "aria-pressed"), "false");
    await web.evaluate(() => { document.querySelector("#stage-video").currentTime = 8.833; });
    await web.waitForFunction(() => document.querySelector("#timeline-readout").textContent.includes("0266"));
    assert.equal(await web.innerText("#hud-banner"), "副驾未系安全带");
    await web.waitForFunction(() => document.querySelector("#copilot-label").textContent.includes("副驾未系"));
    console.log("[PASS] Driver belt stays fastened at frame 266 and passenger warning remains");
    await web.click("#copilot-open");
    await web.waitForSelector("#assistant-form button:enabled");
    assert.doesNotMatch(await web.innerText("#assistant-time"), /CPA|千问/);
    await web.route("**/api/copilot/analyze", async route => {
      if (route.request().postDataJSON().mode !== "qa") return route.continue();
      const response = await route.fetch();
      const json = await response.json();
      Object.assign(json, {model_label: "CPA · fixture", fallback_reason: "timeout",
        model_elapsed_ms: 1450, model_attempts: [{provider:"qwen", ms:1000}, {provider:"cpa", ms:450}]});
      Object.assign(json.assistant, {source:"model", validation:"ok"});
      await route.fulfill({response, json});
    });
    await web.fill("#assistant-input", "主驾抬手几次？");
    await web.click("#assistant-form button");
    await web.waitForSelector("#assistant-form button:enabled");
    assert.match(await web.innerText("#assistant-origin"), /CPA 备用/);
    assert.match(await web.innerText("#pipeline-cloud-name"), /千问 → CPA/);
    assert.match(await web.innerText("#assistant-time"), /千问 1.00 秒 → CPA 450 ms/);
    console.log("[PASS] Video Q&A distinguishes local evidence from timed CPA failover");
    await web.close();
    await control("video-off");

    const evalLink = await ctx.newPage();
    let cameraRequests = 0;
    evalLink.on("request", req => {
      if (/\/api\/device\/(capture|events|stream\.mjpg)/.test(req.url())) cameraRequests++;
    });
    await evalLink.route(/\/api\/(clips|device\/status)$/, async route => {
      const response = await route.fetch();
      const data = await response.json();
      await route.fulfill({response, json: {...data, terminal_mode: "car_screen"}});
    });
    await evalLink.goto(`${basePiUrl}/?mode=eval#camera`);
    await evalLink.waitForSelector("#btn-save-gt:enabled");
    await evalLink.click("#ev-summary");
    await evalLink.waitForSelector('#ev-summary[aria-pressed="true"]');
    assert.equal(await evalLink.locator(".eval-grid .eval-stat:visible").count(), 12);
    assert.equal(cameraRequests, 0);
    await evalLink.close();
    console.log("[PASS] Direct evaluation link opens 12 cards on car-screen host without camera");
    const evaluation = pageHashNoPi;
    await evaluation.click('[data-tool-tab="eval"]');
    await evaluation.waitForSelector("#btn-save-gt:enabled");
    assert.equal(await evaluation.locator(".eval-grid .eval-stat").count(), 12);
    assert.match(await evaluation.innerText("#ev-empty-fpr"), /无空座样本/);
    assert.match(await evaluation.innerText("#ev-hand-rec"), /2\/2/);
    assert.match(await evaluation.innerText("#ev-macro"), /1\/3/);
    await evaluation.selectOption("#gt-cod-age", "18-100");
    await evaluation.click("#ev-summary");
    await evaluation.waitForFunction(() => document.querySelector("#ev-macro").textContent === "100.00%");
    await evaluation.click('[data-detail="belt"]');
    assert.equal(await evaluation.locator("#ev-table tr").nth(1).locator("td").nth(1).innerText(), "0");
    assert.equal(await evaluation.inputValue("#gt-cod-age"), "18-100");
    await evaluation.setViewportSize({ width: 390, height: 844 });
    assert.ok(await evaluation.isVisible("#ev-detail"));
    await evaluation.click("#ev-close");
    await evaluation.click("#btn-save-gt");
    await evaluation.waitForSelector('#ev-current[aria-pressed="true"]');
    await evaluation.click('[data-detail="attr"]');
    assert.match(await evaluation.innerText("#ev-table"), /副驾/);
    await evaluation.selectOption("#eval-clip-select", "empty");
    await evaluation.waitForSelector("#btn-save-gt:enabled");
    assert.equal(await evaluation.inputValue("#gt-cod-age"), "ignore");
    await evaluation.click('[data-detail="seat"]');
    assert.match(await evaluation.innerText("#ev-table"), /无在座样本/);
    await evaluation.selectOption("#eval-clip-select", "driver-gesture");
    await evaluation.waitForSelector("#btn-save-gt:enabled");
    assert.equal(await evaluation.inputValue("#gt-cod-age"), "18-100");
    console.log("[PASS] 12 evaluation cards, pooled matrix, seat details and isolated annotation save");
    await evaluation.setViewportSize({width: 1280, height: 800});
    const selectEvalClip = async id => {
      await evaluation.selectOption("#eval-clip-select", id);
      await evaluation.waitForSelector("#btn-save-gt:enabled");
    };
    const saveEval = async () => {
      const response = evaluation.waitForResponse(r =>
        r.request().method() === "POST" && r.url().includes("/api/eval/clip/"));
      await evaluation.click("#btn-save-gt");
      const result = await response;
      assert.equal(result.status(), 200);
      await evaluation.waitForSelector("#btn-save-gt:enabled");
      return await result.json();
    };
    await selectEvalClip("front-alert");
    await evaluation.click("#btn-jump-demo-clip");
    await evaluation.click('#alert-jump-pills [data-level="danger"]');
    await evaluation.click('[data-space="collab"]');
    await evaluation.click('[data-tool-tab="eval"]');
    await evaluation.click("#btn-use-playhead-a");
    assert.equal(await evaluation.inputValue("#iv-start-input"), "3.467");
    await evaluation.fill("#iv-end-input", "33.5");
    await evaluation.click("#gt-iv-list button");
    await evaluation.click("#btn-add-iv");
    await evaluation.click("#btn-add-iv");
    assert.equal(await evaluation.locator("#gt-iv-list button").count(), 1);
    const exact = await saveEval();
    assert.equal(exact.gt.hand_intervals[0].start, 3.467);
    assert.equal(exact.hand_hits, 1);
    assert.equal(exact.hand_false_triggers, 0);
    console.log("[PASS] Millisecond playhead round-trip and duplicate interval rejection");

    await selectEvalClip("driver-gesture");
    await evaluation.click("#btn-jump-demo-clip");
    await evaluation.locator("#tog-flip").check({force: true});
    await evaluation.click('[data-space="collab"]');
    await evaluation.click('[data-tool-tab="eval"]');
    const mirrored = await saveEval();
    assert.equal(mirrored.predicted_hand_intervals, 0);
    assert.equal(await evaluation.locator('#timeline-heat [data-kind="hand_alert"]').count(), 0);
    assert.equal(await evaluation.locator('#alert-jump-pills [data-level="danger"]').count(), 0);
    console.log("[PASS] Mirrored alerts agree with saved seat selection");

    // 真实服务端已写入，但响应仍在网络途中。重新选回同片段必须等待保存结果。
    let unblock, signalWritten, waitTimer;
    const gate = new Promise(resolve => { unblock = resolve; });
    const written = new Promise(resolve => { signalWritten = resolve; });
    await evaluation.route("**/api/eval/clip/driver-gesture", async route => {
      const response = await route.fetch();
      signalWritten();
      await gate;
      await route.fulfill({response});
    }, {times: 1});
    await evaluation.selectOption("#gt-cod-age", "8-16");
    await evaluation.click("#btn-save-gt");
    try {
      await Promise.race([written, new Promise((_, reject) => {
        waitTimer = setTimeout(() => reject(new Error("Timed out waiting for annotation write")), 8000);
      })]);
      await selectEvalClip("empty");
      await evaluation.selectOption("#eval-clip-select", "driver-gesture");
      assert.ok(await evaluation.isDisabled("#btn-save-gt"));
    } finally {
      clearTimeout(waitTimer);
      unblock();
    }
    await evaluation.waitForSelector("#btn-save-gt:enabled");
    assert.equal(await evaluation.inputValue("#gt-cod-age"), "8-16");
    assert.equal((await saveEval()).gt.codriver_age, "8-16");
    console.log("[PASS] Returning to a pending save cannot re-submit stale truth");
    await pageHashNoPi.close();

    // 导航发生在服务端已取得租约、首帧仍未返回的窗口。
    await control("hold/1");
    const firstTab = await ctx.newPage();
    await firstTab.goto(`${basePiUrl}/?mode=car#camera`);
    await control("entered");
    await firstTab.goto("about:blank");
    await control("release-requested");
    await control("resume");
    await control("released");
    const next = await ctx.request.post(basePiUrl + "/api/device/capture", { data: { client_id: "handoff" } });
    assert.equal(next.status(), 200);
    assert.equal((await next.json()).seq, 1);
    const release = await ctx.request.post(basePiUrl + "/api/device/release", { data: { client_id: "handoff" } });
    assert.equal((await release.json()).released, true);
    await firstTab.close();
    console.log("[PASS] First-frame navigation releases the lease and the next client starts at #0001");

    // =========================================================================
    // 2. [P2-1 & P3] A runs continuously -> B hits explicit 409 & shows 忙碌文案 (not 断网!) -> B pause/exit never resets A
    // =========================================================================
    const pageA = await ctx.newPage();
    const pageB = await ctx.newPage();
    const pageErrors = [];
    pageA.on("pageerror", (e) => pageErrors.push("A:" + e.message));
    pageB.on("pageerror", (e) => pageErrors.push("B:" + e.message));

    await pageA.goto(`${basePiUrl}/?mode=car`);
    await pageB.goto(`${basePiUrl}/?mode=car`);
    await pageA.waitForFunction(() => !document.querySelector('[data-car-mode="camera"]').hidden);
    await pageB.waitForFunction(() => !document.querySelector('[data-car-mode="camera"]').hidden);

    // 启动 A 连续采集并等待稳定推流至 >= #0002（绝不精确卡单一帧号以消除竞态）
    await pageA.click('[data-car-mode="camera"]');
    await pageA.waitForFunction(() => {
      const m = (document.querySelector("#hw-seq-count")?.textContent || "").match(/#0*(\d+)/);
      return m && Number(m[1]) >= 2;
    }, null, { timeout: 6000 });
    const aTextBeforeB = await pageA.locator("#hw-seq-count").textContent();
    const aSeqBeforeB = Number((aTextBeforeB.match(/#0*(\d+)/) || [0, 0])[1]);

    // 先挂好 B 的 409 响应监听，再在 B 上进入摄像头模式
    const b409Promise = pageB.waitForResponse(
      (resp) => resp.url().endsWith("/api/device/capture") && resp.status() === 409,
      { timeout: 6000 }
    );
    await pageB.click('[data-car-mode="camera"]');
    const bResp = await b409Promise;
    assert.equal(bResp.status(), 409);

    // 验证 [P3] 修复：409 必须准确展示“正忙”提示，绝不可因 ReferenceError 误显“连接中断 · 正在自动重连”
    await pageB.waitForFunction(() => {
      const srcTxt = document.querySelector("#car-cam-source-text")?.textContent || "";
      const seqTxt = document.querySelector("#hw-seq-count")?.textContent || "";
      return srcTxt.includes("正忙") || srcTxt.includes("另一会话") || seqTxt.includes("正忙");
    }, null, { timeout: 3000 });
    const bBanner = await pageB.locator("#hud-banner").textContent();
    const bSource = await pageB.locator("#car-cam-source-text").textContent();
    const bSeq = await pageB.locator("#hw-seq-count").textContent();
    assert.ok(bBanner.includes("正忙") && !bBanner.includes("连接中断"), `Expected busy banner, got: ${bBanner}`);
    assert.ok(!bSource.includes("正在自动重连") && !bSeq.includes("连接中断"), `Expected busy status, got: ${bSource} / ${bSeq}`);
    console.log(`[PASS P3-BUSY] Page B received 409 and rendered busy text cleanly (${bBanner})`);

    // B 点击暂停并切回回放；等待 A 继续推进，确认 A 序号单调递增且从未回退到 #0001
    await pageB.click("#btn-car-live-pause");
    await pageB.click('[data-car-mode="playback"]');
    await pageA.waitForFunction((prev) => {
      const m = (document.querySelector("#hw-seq-count")?.textContent || "").match(/#0*(\d+)/);
      return m && Number(m[1]) > prev;
    }, aSeqBeforeB, { timeout: 6000 });
    const aTextAfterB = await pageA.locator("#hw-seq-count").textContent();
    const aSeqAfterB = Number((aTextAfterB.match(/#0*(\d+)/) || [0, 0])[1]);
    assert.ok(aSeqAfterB > aSeqBeforeB, `Page B pause/playback must NOT reset A (${aSeqBeforeB} -> ${aSeqAfterB})`);
    console.log(`[PASS P2-1] Page B 409 + pause/playback did not reset Page A (#${aSeqBeforeB} -> #${aSeqAfterB})`);
    await pageB.close();

    // =========================================================================
    // 2b. [P2-OWNER-PAUSE] A 在自身第 3 帧慢抓取在途时点击暂停 -> 真实释放摄像头并归零帧号
    // =========================================================================
    // 先把 A 切回 playback 归零，然后重新开启 camera 并在第 3 帧慢请求发出后立刻暂停
    await control("watch-release");
    await pageA.click('[data-car-mode="playback"]');
    await control("released");
    await control("hold/3");
    await pageA.click('[data-car-mode="camera"]');
    await control("entered");
    await pageA.click("#btn-car-live-pause");
    await control("release-requested");
    await control("resume");
    await control("released");
    // 再发起一次真实单帧抓拍，若已释放归零，服务端必返回 #0001
    await pageA.click("#btn-car-live-snap");
    await pageA.waitForFunction(() => (document.querySelector("#hw-seq-count")?.textContent || "").includes("#0001"), null, { timeout: 3000 });
    console.log("[PASS P2-OWNER-PAUSE] Owner pause mid-capture cleanly released camera and reset next seq to #0001");

    // =========================================================================
    // 3. [P3-DECODE + TIMEOUT] Corrupt decode preserves #0008 & 88 ms, half-open body stream times out & recovers
    // =========================================================================
    let routeMode = "frame8";
    await pageA.route("**/api/device/capture", async (route) => {
      if (routeMode === "frame8") {
        await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(makeValidPayload(8, 88)) });
      } else if (routeMode === "corrupt9") {
        const bad = makeValidPayload(9, 99);
        bad.image_data_url = "data:image/jpeg;base64,INVALID_DATA";
        await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(bad) });
      } else if (routeMode === "stall") {
        await route.continue();
      } else if (routeMode === "recover10") {
        await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(makeValidPayload(10, 76)) });
      }
    });

    await pageA.click("#btn-car-live-snap");
    await pageA.waitForFunction(() => document.querySelector("#hw-seq-count")?.textContent.includes("#0008"));
    const hwBefore = await pageA.locator("#hw-infer-fps").textContent();
    const liveBefore = await pageA.locator("#live-infer-ms").textContent();
    assert.ok(hwBefore.includes("88 ms") && liveBefore.includes("88 ms"));

    routeMode = "corrupt9";
    await pageA.click("#btn-car-live-snap");
    await pageA.waitForFunction(() => document.querySelector("#hw-seq-count")?.textContent.includes("解码失败"));
    assert.equal(await pageA.locator("#hw-infer-fps").textContent(), hwBefore);
    assert.equal(await pageA.locator("#live-infer-ms").textContent(), liveBefore);
    assert.ok((await pageA.locator("#hw-seq-count").textContent()).includes("#0008"));
    assert.ok((await pageA.evaluate(() => document.querySelector("#stage-live-img").naturalWidth)) > 0);
    console.log("[PASS P3-DECODE] Decode failure kept frame #0008 and 88 ms untouched");

    await pageA.evaluate(() => {
      window.__CABIN_CAPTURE_TIMEOUT_MS = 350;
    });
    routeMode = "stall";
    await control("stall");
    const partialResponse = pageA.waitForResponse(r => r.url().endsWith("/api/device/capture") && r.status() === 200);
    const t0 = Date.now();
    await pageA.click("#btn-car-live-snap");
    const partial = await partialResponse;
    assert.equal(partial.headers()["content-length"], "200");
    await pageA.waitForFunction(() => (document.querySelector("#hud-banner")?.textContent || "").includes("抓拍失败，请重试"), null, { timeout: 2500 });
    const elapsed = Date.now() - t0;
    assert.ok(elapsed < 1500, `Half-open stall timeout should trigger promptly (got ${elapsed}ms)`);

    routeMode = "recover10";
    await pageA.click("#btn-car-live-snap");
    await pageA.waitForFunction(() => document.querySelector("#hw-seq-count")?.textContent.includes("#0010"), null, { timeout: 2000 });
    console.log(`[PASS TIMEOUT] Half-open stalled stream timed out in ${elapsed}ms and recovered to #0010`);

    assert.deepEqual(pageErrors, [], `Unexpected page errors: ${pageErrors.join("; ")}`);
    const live = await ctx.newPage();
    await live.addInitScript(() => {
      window.EventSource = class {
        constructor() { window.testEvents = this; }
        close() {}
      };
    });
    await live.route("**/api/device/status", route => route.fulfill({
      json: {
        online: true,
        mode: "local_v4l2",
        mode_label: "树莓派 5 本机摄像头就绪",
        camera: "本机 USB 摄像头 /dev/video1",
        capture_enabled: true,
        sse_stream: true,
        vision_available: true,
        mjpeg_stream: false,
        terminal_mode: "car_screen",
        hardware: { cpu_temp_c: 48.5, rss_mb: 210.0, cpu_freq_ghz: 2.4, power_w: 2.56 },
        active_backend: "cpu_fp16_s",
        backend_label: "CPU 高精",
        backends: [
          { id: "cpu_fp16_tiny", label: "CPU 极速", available: true },
          { id: "cpu_fp16_s", label: "CPU 高精", available: true },
          { id: "gpu_v3d_hetero", label: "GPU·异构", available: true },
          { id: "cpu_ort_fp32", label: "ORT 基线", available: true }
        ]
      }
    }));
    await live.route("**/api/device/capture", route => route.fulfill({ json: makeValidPayload(1, 88) }));
    await live.goto(basePiUrl + "/?mode=car#camera");
    await live.waitForFunction(() => typeof window.testEvents?.onmessage === "function");
    const devBadgeTxt = await live.locator("#device-text").textContent();
    assert.ok(devBadgeTxt.includes("2.56W") && devBadgeTxt.includes("48.5°C"), `Expected live power & temp in device badge, got: ${devBadgeTxt}`);
    await live.evaluate(payload => {
      window.testEvents.onmessage({ data: JSON.stringify(payload) });
      window.testEvents.onmessage({ data: JSON.stringify({ ok: false, error: "camera offline" }) });
    }, makeValidPayload(15, 55));
    await live.waitForFunction(() => document.querySelector("#hud-banner").textContent === "camera offline");
    assert.ok((await live.locator("#hw-seq-count").textContent()).includes("#1"));
    await live.evaluate(payload => window.testEvents.onmessage({ data: JSON.stringify(payload) }), makeValidPayload(16, 53));
    await live.waitForFunction(() => document.querySelector("#hw-seq-count").textContent.includes("#0016"));
    assert.notEqual(await live.locator("#car-cam-source-text").textContent(), "camera offline");

    const visionCommands = [];
    await live.route("**/api/device/vision", route => {
      visionCommands.push(route.request().postDataJSON());
      return route.fulfill({json: {ok: true}});
    });
    await live.click("#vision-trial", {timeout: 4000});
    await live.click("#vision-cancel", {timeout: 3000});
    assert.equal(visionCommands.length, 0);
    await live.click("#vision-trial");
    await live.click("#vision-enable");
    await live.waitForSelector("#vision-once:visible", {timeout: 4000});
    assert.equal(visionCommands[0].action, "auto");
    assert.equal(visionCommands[0].consent, true);
    for (const [width, height] of [[1506,941],[1280,800]]) {
      await live.setViewportSize({width,height});
      assert.ok(await live.evaluate(() => {
        const button = document.querySelector("#vision-once").getBoundingClientRect();
        const switches = document.querySelector(".mini-switches").getBoundingClientRect();
        return button.right <= switches.left && button.x >= 0 && button.bottom <= innerHeight;
      }), "Camera controls overlap at " + width);
    }
    const cameraReview = live.locator("#vision-trial");
    assert.equal(await cameraReview.innerText(), "千问智能识别 · 开");
    const widthBeforeReview = (await cameraReview.boundingBox()).width;
    await live.evaluate(payload => window.testEvents.onmessage({ data: JSON.stringify(payload) }),
      {...makeValidPayload(15, 53), vision: {seq:15, state:"loading", auto:true}});
    await live.waitForSelector('#vision-trial[data-phase="loading"]');
    assert.equal(await cameraReview.innerText(), "千问识别中…");
    assert.equal((await cameraReview.boundingBox()).width, widthBeforeReview);
    const reviewFrame = {...makeValidPayload(16, 53), vision: {
      seq: 15, state: "match", auto: true, ms: 1650, labels: ["单手托头", "单手握盘"]}};
    await live.evaluate(payload => window.testEvents.onmessage({ data: JSON.stringify(payload) }), reviewFrame);
    await live.waitForFunction(() => document.querySelector("#vision-result").textContent.includes("疑似单手托头、单手握盘"));
    await live.evaluate(payload => window.testEvents.onmessage({ data: JSON.stringify(payload) }),
      {...makeValidPayload(16, 53), vision: {seq:16, state:"unclear", auto:true, detail:"采集中断，未发送"}});
    await live.waitForFunction(() => document.querySelector("#vision-result").textContent.includes("采集中断"));
    assert.equal(await live.textContent("#car-vision-meta"), "本地检查 · 未发送");
    assert.equal(await live.locator('#car-behavior-grid [data-hit="true"]').count(), 0);
    await live.click("#vision-trial");
    await live.waitForSelector("#vision-result", {state: "hidden"});
    await live.click("#vision-trial");
    await live.click("#vision-single");
    await live.waitForFunction(() => document.querySelector("#vision-trial").textContent === "取消识别");
    await live.evaluate(payload => window.testEvents.onmessage({ data: JSON.stringify(payload) }), reviewFrame);
    await live.waitForFunction(() => document.querySelector("#vision-trial").textContent === "千问智能识别 · 关");
    assert.equal(await live.isVisible("#vision-result"), true);
    await live.click("#vision-trial");
    await live.click("#vision-cancel");
    assert.deepEqual(visionCommands.map(c => c.action).filter(a => a !== "ping"), ["auto", "off", "once", "off"]);
    console.log("[PASS] Pi-only visual consent, cancellation, automatic and single review, dual viewport layouts");

    // 双手告警与三位数倾角不得推移下方双视口，覆盖车载屏原尺寸和 0.85 缩放。
    for (const [width, height] of [[1506, 941], [1280, 800]]) {
      await live.setViewportSize({ width, height });
      const positions = await live.evaluate(async () => {
        await document.fonts.ready;
        const main = document.querySelector("#kpi-gesture");
        const sub = document.querySelector("#kpi-gesture-sub");
        const original = [main.textContent, sub.textContent];
        const states = [
          ["无人待机", "静默巡检"],
          ["正常握盘", "脊柱倾角 0.00°"],
          ["危险抬手告警", "离盘 >0.25s · 倾角 10.01°"],
          ["危险抬手告警", "双手离盘 >0.25s · 倾角 180.00°"],
          ["未触发抬手告警", "脊柱倾角 9.98°"],
          original
        ];
        return states.map(([status, detail]) => {
          main.textContent = status;
          sub.textContent = detail;
          const row = main.parentElement;
          return {
            top: document.querySelector(".dual-stage-grid").getBoundingClientRect().top,
            singleLine: main.getBoundingClientRect().right <= sub.getBoundingClientRect().left,
            overflow: row.scrollWidth - row.clientWidth
          };
        });
      });
      for (const pos of positions) {
        assert.equal(pos.top, positions[0].top, `${width}px gesture moved the camera view`);
        assert.ok(pos.singleLine && pos.overflow <= 1, `${width}px gesture wrapped or overflowed`);
      }
      // 树莓派车载屏专属底部双舱工作台 (#car-ai-console) 必须在 1506×941 与 1280×800 均可见、满屏贴底且零纵向滚动溢出
      const carConsoleFit = await live.evaluate(() => {
        const c = document.querySelector("#car-ai-console");
        const w = document.querySelector("#web-ai-dock");
        const cr = c.getBoundingClientRect();
        const lTop = document.querySelector("#viewport-frame").getBoundingClientRect().top;
        const rTop = document.querySelector("#twin-frame").getBoundingClientRect().top;
        const hitPills = [...document.querySelectorAll('#car-behavior-grid .behavior-pill[data-hit="true"]')].map(n => n.dataset.behavior);
        return {
          carVisible: getComputedStyle(c).display !== "none" && cr.height >= 80,
          webHidden: getComputedStyle(w).display === "none",
          scrollH: document.documentElement.scrollHeight,
          innerH: window.innerHeight,
          bottomGap: window.innerHeight - cr.bottom,
          paneDiff: Math.abs(lTop - rTop),
          pillCount: document.querySelectorAll("#car-behavior-grid .behavior-pill").length,
          hitPills
        };
      });
      assert.ok(carConsoleFit.carVisible && carConsoleFit.webHidden, `${width}x${height} car console visibility mismatch`);
      assert.equal(carConsoleFit.pillCount, 7, "7 driver distraction behavior pills expected");
      assert.ok(carConsoleFit.scrollH <= carConsoleFit.innerH + 1, `${width}x${height} overflowed vertically (${carConsoleFit.scrollH} > ${carConsoleFit.innerH})`);
      assert.ok(carConsoleFit.bottomGap >= 4 && carConsoleFit.bottomGap <= 28, `${width}x${height} bottom space not filled cleanly (gap=${carConsoleFit.bottomGap}px)`);
      assert.ok(carConsoleFit.paneDiff <= 0.5, `${width}x${height} dual stage panes misaligned by ${carConsoleFit.paneDiff}px`);
    }
    console.log("[PASS] Gesture alerts and full-viewport Car AI Console fit cleanly at 1280x800 and 1506x941");

    // 校验「感知时序定位」与「板载功率 / 能效」跨位数剧烈变化（8ms/9.4fps/2.56W -> 32.4ms/29.8fps/4.77W -> 108.6ms/14.2fps/10.25W）时，CPU 高精与后续仪表 0.0px 不抖动且 1280×800 单行零溢出
    const tagRects = [];
    const tempRects = [];
    for (const [s, ms, avg, pw] of [[17, 8, 9.4, 2.56], [18, 32, 26.5, 4.33], [19, 32.4, 29.8, 4.77], [20, 108.6, 14.2, 10.25]]) {
      const p = Object.assign(makeValidPayload(s, ms), { avg_fps: avg, backend_label: "CPU 高精" });
      p.hardware = Object.assign({}, p.hardware, { power_w: pw });
      await live.evaluate(payload => window.testEvents.onmessage({ data: JSON.stringify(payload) }), p);
      await live.waitForFunction(seq => document.querySelector("#hw-seq-count").textContent.includes(String(seq).padStart(4, "0")), s);
      const layout = await live.evaluate(() => {
        const node = document.querySelector("#kpi-frame-sub .kpi-backend-tag");
        const tempNode = document.querySelector("#hw-cpu-temp");
        const strip = document.querySelector("#live-hw-strip");
        const pwrTxt = document.querySelector("#hw-power-w")?.textContent || "";
        if (!node || !tempNode || !strip) return null;
        const r = node.getBoundingClientRect();
        const tr = tempNode.getBoundingClientRect();
        return {
          tag: { left: Math.round(r.left * 100) / 100, top: Math.round(r.top * 100) / 100 },
          temp: { left: Math.round(tr.left * 100) / 100, top: Math.round(tr.top * 100) / 100 },
          overflowX: strip.scrollWidth - strip.clientWidth,
          pwrTxt
        };
      });
      assert.ok(layout !== null, "kpi-backend-tag and hw-power-w rendered");
      assert.ok(layout.pwrTxt.includes(`${pw.toFixed(2)} W`) && layout.pwrTxt.includes("FPS/W"), `Expected W & FPS/W in #hw-power-w, got: ${layout.pwrTxt}`);
      assert.ok(layout.overflowX <= 1, `1280x800 #live-hw-strip overflowed horizontally by ${layout.overflowX}px`);
      tagRects.push(layout.tag);
      tempRects.push(layout.temp);
    }
    for (let i = 1; i < tagRects.length; i++) {
      assert.ok(Math.abs(tagRects[i].left - tagRects[0].left) <= 0.05, `CPU 高精 shifted horizontally: ${JSON.stringify(tagRects)}`);
      assert.ok(Math.abs(tagRects[i].top - tagRects[0].top) <= 0.05, `CPU 高精 wrapped vertically: ${JSON.stringify(tagRects)}`);
      assert.ok(Math.abs(tempRects[i].left - tempRects[0].left) <= 0.05, `hw-cpu-temp shifted horizontally when power_w digits changed: ${JSON.stringify(tempRects)}`);
    }
    console.log(`[PASS] Perception Timing & PMIC Power Gauge locked coordinates (${tagRects[0].left}, temp=${tempRects[0].left}) with 0px overflow on 1280x800`);

    const interventions = [];
    live.on("request", request => {
      if (!request.url().endsWith("/api/copilot/analyze")) return;
      const data = request.postDataJSON();
      if (data.mode === "intervene") interventions.push(data.frame.time);
    });
    await live.click("#copilot-open");
    await live.waitForSelector("#assistant-cloud:visible");
    assert.equal(await live.getAttribute("#assistant-cloud", "aria-checked"), "true");
    assert.equal(await live.inputValue("#assistant-budget"), "0");
    await live.selectOption("#assistant-budget", "1");
    await live.click("#assistant-cloud");
    assert.equal(await live.getAttribute("#assistant-cloud", "aria-checked"), "false");
    assert.ok(await live.isHidden("#assistant-brief"));
    await live.click("#assistant-cloud");
    await live.waitForSelector("#assistant-brief:visible");
    assert.equal(await live.inputValue("#assistant-budget"), "0");
    await live.selectOption("#assistant-budget", "3");
    await live.click("#assistant-close");
    assert.deepEqual(interventions, []);

    // Real HTTP handlers with controlled frame times. Pausing must not manufacture a new episode.
    for (const seq of [21, 22, 23]) {
      const message = makeValidPayload(seq, 40);
      Object.assign(message.frame, { time: seq - 20, driver_hand_raised: seq !== 22,
        codriver_present: true, codriver_belt_status: "unfastened" });
      await live.evaluate(m => window.testEvents.onmessage({data: JSON.stringify(m)}), message);
      await live.waitForFunction(n => document.querySelector("#hw-seq-count").textContent.includes("#00" + n), seq);
      if (seq === 22) {
        await live.waitForFunction(() => document.querySelector("#copilot-label").textContent.includes("副驾"));
      } else {
        await live.waitForFunction(() => document.querySelector("#copilot-intervention").textContent.includes("保留本地提醒"));
      }
    }
    assert.deepEqual(interventions, [1, 3], "Ending one alert must not count as a new one");
    console.log("[PASS] Shared model switch resets opt-in and only new alerts consume an explanation");

    const seed = await ctx.request.post(basePiUrl + "/test/visual-match",
      {data: {client_id: visionCommands[0].client_id}});
    assert.ok(seed.ok());
    await live.click("#vision-trial");
    await live.click("#vision-enable");
    await live.waitForSelector("#vision-once:visible");
    for (const seq of [24,25,26]) {
      const message = makeValidPayload(seq, 40);
      Object.assign(message.frame, {time: 3.1, driver_hand_raised: true,
        codriver_present: true, codriver_belt_status: "unfastened"});
      message.vision = {state:"match", auto:true, seq:22, start:2.5, ref:"test-match",
        labels:["手机贴耳","单手握盘"]};
      await live.evaluate(m => window.testEvents.onmessage({data:JSON.stringify(m)}), message);
      await live.waitForFunction(n => document.querySelector("#hw-seq-count").textContent.includes("#00"+n), seq);
    }
    await live.waitForFunction(() => document.querySelector("#twin-ai-hud").textContent.includes("疑似手机贴耳"),
      null, {timeout:4000});
    assert.match(await live.innerText("#twin-ai-hud"), /单手握盘/);
    const activeBehaviors = await live.locator('#car-behavior-grid .behavior-pill[data-hit="true"]').evaluateAll(
      nodes => nodes.map(n => n.dataset.behavior).sort());
    assert.deepEqual(activeBehaviors, ["单手握盘", "手机贴耳"]);
    assert.deepEqual(interventions, [1,3,3.1], "One visual pair gets just one intervention");
    console.log("[PASS] Two visual labels and duplicate SSE updates spend one explanation");
    await live.click("#btn-car-live-pause");
    await live.click("#copilot-open");
    await live.waitForSelector("#assistant-form button:enabled");
    assert.equal(await live.innerText("#assistant-video"), "摄像头快照");
    assert.match(await live.innerText("#assistant-answer"), /疑似手机贴耳、单手握盘/);
    assert.match(await live.innerText("#assistant-links"), /手机贴耳.*#22 采样/);
    await live.fill("#assistant-input", "刚才主驾打电话了吗？");
    await live.click("#assistant-form button");
    await live.waitForSelector("#assistant-form button:enabled");
    assert.match(await live.innerText("#assistant-answer"), /2\.50 秒.*疑似手机贴耳.*不等于/);
    console.log("[PASS] Frozen visual evidence and phone question cite the source frame");
    const touchTargets = await live.locator("#cabin-assistant footer button:visible").evaluateAll(
      buttons => buttons.map(button => button.getBoundingClientRect().height));
    assert.ok(touchTargets.length && touchTargets.every(h => h >= 48));
    await live.fill("#assistant-input", "主驾抬手几次？");
    await live.click("#assistant-form button");
    await live.waitForSelector("#assistant-form button:enabled");
    assert.match(await live.innerText("#assistant-answer"), /2 次.*1\.00、3\.00/);
    await live.click("#assistant-connection summary");
    assert.equal(await live.inputValue("#assistant-provider"), "qwen");
    assert.match(await live.innerText("#assistant-key-info"), /dashscope\.aliyuncs\.com/);
    await live.selectOption("#assistant-provider", "cpa");
    assert.match(await live.innerText("#assistant-key-info"), /api\.twzz\.top/);
    await live.fill("#assistant-secret", "fixture-browser-cpa");
    await live.click("#assistant-connect");
    await live.waitForFunction(() => document.querySelector("#assistant-status").textContent.includes("CPA"));
    assert.equal(await live.inputValue("#assistant-secret"), "");
    await live.fill("#assistant-input", "当前副驾有人吗？");
    await live.click("#assistant-form button");
    await live.waitForSelector("#assistant-form button:enabled");
    assert.match(await live.innerText("#assistant-origin"), /额度已用完/);
    assert.equal(await live.evaluate(() => [document.body.innerText, JSON.stringify(localStorage),
      JSON.stringify(sessionStorage)].some(x => x.includes("fixture-browser-cpa"))), false);
    await live.click("#assistant-disconnect");
    assert.match(await live.innerText("#assistant-status"), /本地规则/);
    await live.click("#assistant-cloud");
    assert.match(await live.innerText("#assistant-status"), /Qwen/);
    assert.equal(await live.inputValue("#assistant-budget"), "0");
    await live.click("#assistant-close");
    console.log("[PASS] Tab-scoped CPA, zero budget fallback, no key in browser storage");
    await live.click('[data-car-mode="playback"]');
    await live.waitForSelector("#clip-strip:visible");
    console.log("[PASS] Freeze keeps both hand episodes, playback remains accessible");

    // A failed local request must recover without a change in seat state or user action.
    let attempts = 0;
    await live.route("**/api/copilot/analyze", async route => {
      const data = route.request().postDataJSON();
      if (data.mode === "local" && !data.frame.driver_present && !data.frame.codriver_present) {
        if (++attempts === 1) return route.fulfill({status: 503, json: {}});
      }
      return route.continue();
    });
    await live.click('[data-clip-id="empty"]');
    await live.waitForFunction(() => document.querySelector("#copilot-label").textContent.includes("空"), null, { timeout: 5500 });
    assert.equal(attempts, 2);
    assert.ok(await live.isEnabled("#copilot-open"));
    console.log("[PASS] Local copilot recovers from 503 on an unchanged frame");

    // 校验主舞台一键开启「自动解读」、孪生视口全息浮层卡零位移弹出，以及弹窗内双席快照卡 + 多轮对话历史流 + 智能追问胶囊
    assert.equal(await live.getAttribute("#btn-stage-auto-ai", "aria-pressed"), "false");
    await live.click("#btn-stage-auto-ai");
    assert.equal(await live.getAttribute("#btn-stage-auto-ai", "aria-pressed"), "true");
    await live.click("#btn-stage-auto-ai");
    assert.equal(await live.getAttribute("#btn-stage-auto-ai", "aria-pressed"), "false");

    await live.click('[data-clip-id="driver-gesture"]');
    await live.waitForFunction(() => !document.querySelector("#copilot-open").disabled);
    await live.click("#copilot-open");
    await live.waitForSelector("#assistant-form button:enabled");
    assert.equal(await live.locator("#assistant-seat-cards .seat-mini-card").count(), 2);
    assert.equal(await live.locator("#assistant-pipeline .pipeline-step").count(), 3);
    await live.waitForSelector("#assistant-followups .followup-chip:visible");
    const firstQ = await live.innerText("#assistant-question");
    await live.locator("#assistant-followups .followup-chip").first().click();
    await live.waitForSelector("#assistant-form button:enabled");
    assert.equal(await live.locator("#assistant-chat-stream .chat-prev-turn").count(), 1);
    assert.match(await live.innerText("#assistant-chat-stream"), new RegExp(firstQ.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").slice(0, 4)));
    await live.click("#assistant-close");
    // 验证车载屏底部免弹窗快捷追问按钮直接在 #car-copilot-readout 渲染回答且不弹出遮挡对话框
    await live.click('.car-ask-btn[data-car-ask-mode="review"]');
    await live.waitForFunction(() => (document.querySelector("#car-copilot-readout")?.textContent || "").includes("[刚才发生了什么？]"));
    assert.equal(await live.evaluate(() => document.querySelector("#cabin-assistant").open), false);
    console.log("[PASS] Stage auto-AI toggle, dual-seat cards, 3-tier pipeline, inline car quick-ask and multi-turn visible chat stream verified");

    await live.close();
    console.log("[PASS] SSE coalesces the latest error and resumes on a fresh frame");
    console.log("ALL_CABIN_PLATFORM_BROWSER_REGRESSION_PASSED");
  } finally {
    if (browser) await browser.close();
    srvEnabled.child.kill();
    srvDisabled.child.kill();
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
