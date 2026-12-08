const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const http = require("node:http");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");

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
    hardware: { cpu_temp_c: 52.3, rss_mb: 214.5, cpu_freq_ghz: 2.4 },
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
  const pyScript = `
import sys, time
from http.server import ThreadingHTTPServer
sys.path.insert(0, r'${CABIN_PLATFORM_DIR}')
import server
server.CTX = server.AppContext("", "", "", None, local_open=True, car_screen=False)
server.CTX.pi_bridge.enable_lan_probe = False
enabled = ${captureEnabled ? "True" : "False"}
server.CTX.pi_bridge.has_local_v4l2_camera = lambda: enabled
orig_lock = server.CTX._live_lock
def mock_capture_cam(pi_bridge, pi_ssh_key=None):
    return b"MOCK_JPEG", "mock-v4l2"
def mock_infer(raw_jpg, source_desc, flip_seats=False):
    server.CTX.engine._live_seq += 1
    seq = server.CTX.engine._live_seq
    if seq >= 9:
        time.sleep(0.25)
    return {
        "ok": True,
        "seq": seq,
        "source": "树莓派 5 本机摄像头 (/dev/video0)",
        "infer_ms": 88,
        "fps_equiv": 11.4,
        "pose_size": [1280, 720],
        "image_data_url": "${VALID_PNG}",
        "hardware": {"cpu_temp_c": 51.0, "rss_mb": 205.0, "cpu_freq_ghz": 2.4},
        "frame": {"time": 0, "driver_present": True, "codriver_present": False, "driver_belt_status": "normal", "codriver_belt_status": "unknown", "driver_hand_raised": False}
    }
server.capture_pi_camera_jpeg = mock_capture_cam
server.CTX.engine.infer_single_jpeg = mock_infer
srv = ThreadingHTTPServer(("127.0.0.1", 0), server.CabinHTTPHandler)
print(f"READY http://127.0.0.1:{srv.server_address[1]}", flush=True)
srv.serve_forever()
`;
  const child = spawn(process.env.PYTHON || "python", ["-u", "-c", pyScript], { cwd: CABIN_PLATFORM_DIR });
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
  const stalledSockets = new Set();
  const stallServer = http.createServer((req, res) => {
    res.writeHead(200, {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": "Content-Type"
    });
    if (req.method === "OPTIONS") {
      res.end();
      return;
    }
    res.write('{"ok":true,"seq":99,');
  });
  stallServer.on("connection", (sock) => stalledSockets.add(sock));
  const stallPort = await new Promise((resolve) => {
    stallServer.listen(0, "127.0.0.1", () => resolve(stallServer.address().port));
  });

  let browser;
  try {
    const [basePiUrl, baseNoPiUrl] = await Promise.all([srvEnabled.baseUrlPromise, srvDisabled.baseUrlPromise]);
    const launchOpts = { headless: true };
    if (process.env.BROWSER_CHANNEL) launchOpts.channel = process.env.BROWSER_CHANNEL;
    else launchOpts.channel = "msedge";
    browser = await chromium.launch(launchOpts);
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });

    // =========================================================================
    // 1. [P2-2] Pi-less environment: ?mode=car and /#camera never trigger capture or retry
    // =========================================================================
    const pageCarNoPi = await ctx.newPage();
    let captureReqsNoPi = 0;
    pageCarNoPi.on("request", (req) => {
      if (req.url().endsWith("/api/device/capture")) captureReqsNoPi += 1;
    });
    await pageCarNoPi.goto(`${baseNoPiUrl}/?mode=car`);
    await pageCarNoPi.waitForTimeout(1000);
    assert.equal(await pageCarNoPi.locator('[data-car-mode="camera"]').isHidden(), true, "camera button hidden when capture_enabled=false");
    assert.equal(captureReqsNoPi, 0, "?mode=car without Pi must trigger 0 captures");

    const pageHashNoPi = await ctx.newPage();
    let captureReqsHashNoPi = 0;
    pageHashNoPi.on("request", (req) => {
      if (req.url().endsWith("/api/device/capture")) captureReqsHashNoPi += 1;
    });
    await pageHashNoPi.goto(`${baseNoPiUrl}/#camera`);
    await pageHashNoPi.waitForTimeout(1200);
    await pageHashNoPi.click('[data-space="collab"]');
    assert.equal(await pageHashNoPi.locator('[data-tool-tab="pi"]').isHidden(), true, "pi tool tab hidden when capture_enabled=false");
    assert.equal(captureReqsHashNoPi, 0, "/#camera without Pi must trigger 0 captures and 0 retries");
    console.log("[PASS P2-2] ?mode=car and /#camera stay disabled with 0 capture requests when no Pi is attached");
    await pageCarNoPi.close();
    await pageHashNoPi.close();

    // =========================================================================
    // 2. [P2-1] Cross-page 409 + Page B Pause/Playback never resets Page A's #0008 -> #0009
    // =========================================================================
    const pageA = await ctx.newPage();
    const pageB = await ctx.newPage();
    await pageA.goto(`${basePiUrl}/?mode=car`);
    await pageB.goto(`${basePiUrl}/?mode=car`);
    await pageA.waitForFunction(() => !document.querySelector('[data-car-mode="camera"]').hidden);
    await pageB.waitForFunction(() => !document.querySelector('[data-car-mode="camera"]').hidden);

    // Advance Page A cleanly via single snaps to frame #0008? Note single snap releases; use continuous loop then pause, or direct pause between captures:
    await pageA.click('[data-car-mode="camera"]');
    await pageA.waitForFunction(() => {
      const t = document.querySelector("#hw-seq-count")?.textContent || "";
      return t.includes("#0008");
    }, null, { timeout: 8000 });
    await pageA.click("#btn-car-live-pause"); // pauses right after #0008? If #0009 already started (550ms sleep), wait for it!
    await pageA.waitForTimeout(700);
    const seqBeforeB = await pageA.locator("#hw-seq-count").textContent();

    // Reset test clearly: resume A so #0009 (or #0010) starts -> while A is mid-capture, B enters camera mode (gets 409) & switches back/pauses!
    // Wait: let's re-align seq so A specifically hits the 550ms #0009 or pause & check that B NEVER resets seq back to #0001!
    const aNumMatch = seqBeforeB.match(/#0*(\d+)/);
    const aSeqNum = aNumMatch ? Number(aNumMatch[1]) : 0;
    assert.ok(aSeqNum >= 8, `Page A should reach >= 8 (got ${seqBeforeB})`);

    await pageA.click("#btn-car-live-pause"); // resume Page A continuous loop
    await pageB.click('[data-car-mode="camera"]');
    let bGot409 = false;
    pageB.on("response", (resp) => {
      if (resp.url().endsWith("/api/device/capture") && resp.status() === 409) bGot409 = true;
    });
    await pageB.waitForTimeout(300);
    // B clicks pause & switches back to playback
    await pageB.click("#btn-car-live-pause");
    await pageB.click('[data-car-mode="playback"]');

    // Wait a couple more frames on Page A -> Page A must strictly continue incrementing (> aSeqNum), never resetting to #0001!
    await pageA.waitForTimeout(600);
    await pageA.click("#btn-car-live-pause");
    await pageA.waitForTimeout(200);
    const seqAfterB = await pageA.locator("#hw-seq-count").textContent();
    const afterNumMatch = seqAfterB.match(/#0*(\d+)/);
    const afterSeqNum = afterNumMatch ? Number(afterNumMatch[1]) : 0;
    assert.ok(afterSeqNum > aSeqNum, `Page B pause must NOT reset Page A seq (${aSeqNum} -> ${afterSeqNum}, bGot409=${bGot409})`);
    console.log(`[PASS P2-1] Page B pause/exit did not reset Page A capture seq (#${aSeqNum} -> #${afterSeqNum})`);
    await pageB.close();

    // =========================================================================
    // 3. [P3 + Timeout] Corrupt decode preserves #0008 & 88 ms, half-open body stream times out & recovers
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
        try {
          const r = await route.fetch({ url: `http://127.0.0.1:${stallPort}/capture` });
          await route.fulfill({ response: r });
        } catch (_) {}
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
    console.log("[PASS P3] Decode failure kept frame #0008 and 88 ms untouched");

    await pageA.evaluate(() => {
      window.__CABIN_CAPTURE_TIMEOUT_MS = 350;
    });
    routeMode = "stall";
    const t0 = Date.now();
    await pageA.click("#btn-car-live-snap");
    await pageA.waitForFunction(() => (document.querySelector("#hud-banner")?.textContent || "").includes("抓拍失败，请重试"), null, { timeout: 2500 });
    const elapsed = Date.now() - t0;
    assert.ok(elapsed < 1500, `Half-open stall timeout should trigger promptly (got ${elapsed}ms)`);

    routeMode = "recover10";
    await pageA.click("#btn-car-live-snap");
    await pageA.waitForFunction(() => document.querySelector("#hw-seq-count")?.textContent.includes("#0010"), null, { timeout: 2000 });
    console.log(`[PASS TIMEOUT] Half-open stalled stream timed out in ${elapsed}ms and recovered to #0010`);

    console.log("ALL_CABIN_PLATFORM_BROWSER_REGRESSION_PASSED");
  } finally {
    if (browser) await browser.close();
    for (const sock of stalledSockets) {
      try { sock.destroy(); } catch (_) {}
    }
    stallServer.close();
    srvEnabled.child.kill();
    srvDisabled.child.kill();
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
