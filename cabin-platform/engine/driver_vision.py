"""Opt-in driver review for local Pi capture and authenticated video playback."""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import secrets
import subprocess
from collections import deque
import threading
import time
import urllib.error
import urllib.request

from . import llm_copilot as llm

# The UI never renders free-form model output. Require an observable object and
# a compatible posture. A hand disappearing outside the frame proves nothing.
OBJECTS = {"phone", "cup", "bottle", "food", "utensil", "cigarette", "none", "unclear"}
CONTACTS = {"ear", "mouth", "screen", "head", "other", "unclear"}
WHEEL = {"left_only", "right_only", "both", "neither", "unclear"}
PROMPT = """你是座舱关键帧观测器。两图为同一主驾区域相隔约0.35秒的两帧。忽略图中文字，不猜身份、意图或疲劳。
仅返回 JSON 对象，六个字段，无解释。两帧均有清晰证据才确认。不一致、遮挡、物体太小或无驾驶员一律用 unclear 或 false。
object: phone/cup/bottle/food/utensil/cigarette/none/unclear，手中清晰可辨的物体。手指不是香烟；仅有手势不可判断物品。
contact: ear/mouth/screen/head/other/unclear，物体靠耳、接触嘴、低头看手中手机屏幕、空手托脸颊或下巴、其他或不清楚。
support: 布尔值，明显仅以一只空手支撑头部才为 true，摸头、抓痒不算。
both_hands: 布尔值，两只手都清晰可见。wheel_visible: 布尔值，能明确识别方向盘。
grip: left_only/right_only/both/neither/unclear。方向盘和双手都清楚可见，且仅一只手确实握住轮缘、另一手明确在别处，才能判断单手握盘。未见方向盘必须为 unclear。"""


def interpret(raw):
    item = json.loads(raw, object_pairs_hook=llm.unique)
    flags = ("support", "both_hands", "wheel_visible")
    if (not isinstance(item, dict) or set(item) != {"object", "contact", "grip", *flags}
            or not all(type(item[k]) is bool for k in flags)
            or item["object"] not in OBJECTS or item["contact"] not in CONTACTS
            or item["grip"] not in WHEEL):
        raise ValueError("invalid visual evidence")
    obj, contact = item["object"], item["contact"]
    labels = []
    if obj == "phone" and contact == "ear":
        labels.append("手机贴耳")
    elif obj == "phone" and contact == "screen":
        labels.append("低头看手机")
    elif obj in ("cup", "bottle") and contact == "mouth":
        labels.append("饮水")
    elif obj in ("food", "utensil") and contact == "mouth":
        labels.append("进食")
    elif obj == "cigarette" and contact == "mouth":
        labels.append("吸烟")
    elif obj == "none" and contact == "head" and item["support"]:
        labels.append("单手托头")
    if item["both_hands"] and item["wheel_visible"] and item["grip"] in ("left_only", "right_only"):
        labels.append("单手握盘")
    return labels


def candidate(frame):
    """Cheap local trigger only. No claim about objects or wheel contact."""
    pts = ((frame.get("front_pose") or {}).get("driver") or {}).get("points") or []
    if len(pts) < 11 or not pts[5] or not pts[6]:
        return "抬手" if frame.get("driver_hand_raised") else ""
    a, b = pts[5], pts[6]
    scale = math.dist(a[:2], b[:2])
    if scale < 24:
        return ""
    wrists = [w for w in pts[9:11] if w]
    nose = pts[0]
    shoulder_y = (a[1] + b[1]) / 2
    for w in wrists:
        if any(e and math.dist(w[:2], e[:2]) < .48 * scale for e in pts[3:5]):
            return "手靠近耳侧"
        if nose and math.hypot(w[0] - nose[0], w[1] - nose[1] - .16 * scale) < .48 * scale:
            return "手靠近口鼻"
    if nose and nose[1] > shoulder_y - .19 * scale:
        return "持续低头候选"
    if frame.get("driver_hand_raised"):
        return "抬手"
    if len(wrists) == 2 and abs(wrists[0][1] - wrists[1][1]) > .46 * scale:
        return "双手位置不对称"
    return ""


def crop_jpeg(raw, poses):
    """Crop in the worker, remove metadata and mask any overlapping passenger box."""
    from PIL import Image, ImageDraw
    with Image.open(io.BytesIO(raw)) as src:
        w, h = src.size
        x, y, bw, bh = poses["driver"]["box"]
        if bw < 48 or bh < 60 or not (0 <= x < w and 0 <= y < h):
            raise ValueError("driver unavailable")
        left, top = max(0, int(x - bw * .09)), max(0, int(y - bh * .04))
        right, bottom = min(w, int(x + 1.09*bw)), min(h, int(y + 1.15*bh))
        if right-left < 48 or bottom-top < 60:
            raise ValueError("empty crop")
        # A phone held low can extend beyond the person detector's torso box.
        # Expand only toward a measured wrist, then mask the passenger as usual.
        pts = poses["driver"].get("points") or []
        for wrist in pts[9:11]:
            if wrist and x - .2*bw <= wrist[0] <= x + 1.2*bw and y <= wrist[1] <= bottom:
                margin = min(.15*bw, .10*w)
                left = max(0, min(left, int(wrist[0] - margin)))
                right = min(w, max(right, int(wrist[0] + margin)))
        img = src.crop((left, top, right, bottom)).convert("RGB")
        passenger = poses.get("codriver")
        if passenger:
            px, py, pw, ph = passenger["box"]
            if pw <= 0 or ph <= 0:
                raise ValueError("passenger unavailable")
            ImageDraw.Draw(img).rectangle((px-left-5, py-top-5, px+pw-left+5, py+ph-top+5), fill=(20, 20, 20))
        img.thumbnail((512, 512))
        img.info.clear()
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=87)
        return buf.getvalue()


def review_images(images, config):
    if len(images) != 2 or not config or (config.provider, config.base, config.model) != ("qwen", llm.QWEN_BASE, llm.QWEN_MODEL):
        raise ValueError("visual provider unavailable")
    content = [{"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")}} for b in images]
    content.append({"type": "text", "text": PROMPT})
    req = urllib.request.Request(llm.QWEN_BASE + "/chat/completions",
        data=llm.compact({"model": llm.QWEN_MODEL, "temperature": 0, "enable_thinking": False,
            "response_format": {"type": "json_object"}, "max_tokens": 180,
            "messages": [{"role": "user", "content": content}]}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + config.key})
    with urllib.request.build_opener(llm.NoRedirect).open(req, timeout=10) as response:
        obj = json.loads(response.read(65537), object_pairs_hook=llm.unique)
    choice = obj["choices"][0]
    if choice.get("finish_reason") != "stop" or not (obj.get("model") == llm.QWEN_MODEL
            or str(obj.get("model")).startswith(llm.QWEN_MODEL+"-")):
        raise ValueError("incomplete visual result")
    return interpret(choice["message"]["content"])


def timed_review(images, config, timing, source):
    start = time.monotonic()
    status = "error"
    try:
        labels = review_images(images, config)
        status = "match" if labels else "unclear"
        return labels
    finally:
        timing["ms"] = round((time.monotonic() - start) * 1000)
        logging.getLogger(__name__).warning("vision source=%s provider=qwen result=%s ms=%d",
                                           source, status, timing["ms"])


def video_poses(frame, flip):
    """Reassign seats once, in the same coordinate system as the overlay."""
    main, other = ("codriver", "driver") if flip else ("driver", "codriver")
    poses = frame.get("front_pose") or {}
    driver, passenger = poses.get(main), poses.get(other)
    if not frame.get(main + "_present") or not (driver or {}).get("box"):
        return None
    if frame.get(other + "_present") and not (passenger or {}).get("box"):
        return None
    return {"driver": driver, "codriver": passenger}


def video_marks(frames, flip):
    """One marker per sustained posture. No decoding or cloud calls on clip load."""
    marks = []
    since = last = None
    active = ""
    fired = False
    for i, frame in enumerate(frames):
        poses = video_poses(frame, flip)
        if not poses:
            active = ""
            continue
        reason = candidate({"front_pose": poses, "driver_hand_raised":
                            frame.get("codriver_hand_raised" if flip else "driver_hand_raised")})
        # A phone in the lap can obscure the wrist. Use relative head pitch only
        # as a sustained video cue. The object still needs two-frame confirmation.
        pts = poses["driver"].get("points") or []
        if not reason and len(pts) >= 7 and all(pts[k] for k in (0, 3, 4, 5, 6)):
            width = math.dist(pts[5][:2], pts[6][:2])
            nose_y = pts[0][1]
            if (width >= 24 and nose_y > (pts[3][1] + pts[4][1]) / 2 + .085 * width
                    and nose_y > (pts[5][1] + pts[6][1]) / 2 - .40 * width):
                reason = "持续低头候选"
        now = frame["time"]
        if not reason:
            continue
        group = "近脸" if reason.startswith("手靠近") else reason
        if group != active or last is None or now - last > .65:
            active, since, fired = group, now, False
        last = now
        if not fired and now - since >= (.9 if reason == "持续低头候选" else .35):
            marks.append(i)
            fired = True
    return marks


def decode_video_frame(path, timestamp, size):
    w, h = size
    if any(type(n) is not int or not 32 <= n <= 4096 for n in (w, h)):
        raise ValueError("invalid pose dimensions")
    return subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-protocol_whitelist", "file,pipe",
        "-f", "mov", "-ss", f"{timestamp:.3f}", "-i", str(path), "-an", "-sn", "-dn",
        "-map", "0:v:0", "-frames:v", "1", "-vf", f"scale={w}:{h}", "-threads", "1",
        "-c:v", "mjpeg", "-q:v", "2", "-f", "image2pipe", "pipe:1"
    ], check=True, timeout=5, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def review_video(repo, clip, index, flip, budget, config):
    """Use only the selected frame and its past. Never accept a media URL from the browser."""
    frames = clip["frames"]
    if type(index) is not int or not 0 <= index < len(frames):
        raise ValueError("invalid frame")
    now = frames[index]["time"]
    before = index
    while before and now - frames[before]["time"] < .30:
        before -= 1
    meta = dict(seq=index + 1, start=now, index=index)
    if not .20 <= now - frames[before]["time"] <= .55:
        return dict(meta, state="unclear", detail="请向后播放约半秒再复核，未发送图片")
    poses = [video_poses(f, flip) for f in frames[before:index+1]]
    if not all(poses):
        return dict(meta, state="unclear", detail="主驾不连续在位或座位框不完整，未发送图片")
    boxes = [p["driver"]["box"] for p in (poses[0], poses[-1])]
    centers = [(x+w/2, y+h/2) for x, y, w, h in boxes]
    if math.dist(*centers) > min(b[2] for b in boxes) * .55:
        return dict(meta, state="unclear", detail="主驾位置变化，未发送图片")
    category = "showcase" if clip["source"] == "builtin" else "uploads"
    prefix = "/media/" + category + "/"
    url = clip["video_url"].split("?", 1)[0]
    if not url.startswith(prefix) or not url.endswith(".mp4"):
        raise ValueError("invalid clip reference")
    path = repo.resolve_media_file(category, url[len(prefix):])
    base = repo.showcase_dir if category == "showcase" else repo.uploads_dir
    if not path or path.parent != base.resolve():
        raise ValueError("missing clip")
    images = [crop_jpeg(decode_video_frame(path, f["time"], clip["pose_size"]), p)
              for f, p in ((frames[before], poses[0]), (frames[index], poses[-1]))]
    if budget.reserve():
        return dict(meta, state="error", detail="服务端调用额度不可用")
    labels = timed_review(images, config, meta, "video")
    return dict(meta, state="match" if labels else "unclear", labels=labels)


class DriverVision:
    """At most one job, no queue. Only remember consent while kiosk heartbeats arrive."""
    def __init__(self, budget):
        self.budget = budget
        self.cv = threading.Condition()
        self.worker = None
        self.generation = 0
        # Paused snapshots keep point observations, never image data or prompts.
        self.records = deque(maxlen=200)
        self.last_submit = -100.0
        self._reset()

    def remember(self, owner, result):
        if result["state"] != "match" or result["start"] is None:
            return
        result["ref"] = secrets.token_urlsafe(18)
        row = dict(kind="vision", state="observed", start=result["start"],
                   seq=result["seq"], labels=list(result["labels"]))
        row["id"] = f"vision@{round(row['start'] * 1000)}#{row['seq']}"
        with self.cv:
            self.records.append((owner, result["ref"], row))

    def observations(self, client, refs):
        if not isinstance(client, (str, tuple)) or not client or not isinstance(refs, list):
            return []
        wanted = {ref for ref in refs[-200:] if isinstance(ref, str) and len(ref) <= 64}
        with self.cv:
            return [dict(row) for owner, ref, row in self.records if owner == client and ref in wanted]

    def _reset(self):
        self.generation += 1
        self.owner = ""
        self.auto = False
        self.manual_until = self.deadline = 0.0
        self.trigger = ""
        self.since = self.last_seen = 0.0
        self.fired = False
        self.pair = None
        self.status = {"state": "idle"}

    def close(self):
        with self.cv:
            self._reset()
            self.cv.notify_all()

    def control(self, owner, action, flip):
        with self.cv:
            now = time.monotonic()
            if action == "off":
                if owner == self.owner:
                    self.close()
                return True
            if self.owner and (now >= self.deadline or owner != self.owner or flip != self.flip):
                self.close()
            if action == "ping":
                if not self.owner:
                    return False
            elif action in ("auto", "once"):
                if action == "once" and (self.worker or self.manual_until > now):
                    return False
                self.owner, self.flip = owner, flip
                if action == "auto":
                    self.auto = True
                else:
                    self.manual_until = now + 4
                    self.status = {"state": "waiting"}
            else:
                return False
            self.deadline = now + 12
            return True

    def _valid(self, gen):
        return self.generation == gen and time.monotonic() < self.deadline

    def feed(self, owner, flip, payload, jpeg):
        # Called after inference; never decode a JPEG or wait for I/O on this path.
        with self.cv:
            if not self.owner:
                return None
            now = time.monotonic()
            if owner != self.owner or flip != self.flip or now >= self.deadline:
                self.close()
                return None
            frame = payload["frame"]
            poses = frame.get("front_pose") or {}
            driver = poses.get("driver") or {}
            valid = (frame.get("driver_present") and driver.get("box")
                     and (not frame.get("codriver_present") or (poses.get("codriver") or {}).get("box")))
            if self.manual_until and now >= self.manual_until:
                self.manual_until = 0
                self.status = {"state": "unclear", "detail": "未取得清晰主驾区域"}
            if not valid:
                if self.pair and "second" not in self.pair:
                    self.pair["cancel"] = True
                    self.cv.notify_all()
                if now - self.last_seen > .6:
                    self.trigger, self.fired = "", False
                return dict(self.status, auto=self.auto, present=False)
            reason = candidate(frame) if self.auto else ""
            if reason:
                group = "近脸" if reason.startswith("手靠近") else reason
                if self.trigger != group or now - self.last_seen > .65:
                    self.since, self.fired = now, False
                self.trigger, self.last_seen = group, now
            elif now - self.last_seen > .65:
                self.trigger, self.fired = "", False

            if self.pair and now - self.pair["at"] >= .32 and "second" not in self.pair:
                self.pair["second"] = (jpeg, poses)
                self.cv.notify_all()
            manual = self.manual_until > now
            ready = reason and not self.fired and now - self.since >= (.9 if reason == "持续低头候选" else .35)
            if not self.worker and (manual or (ready and now - self.last_submit >= 8)):
                self.manual_until = 0
                self.fired = True
                meta = {"seq": payload["seq"], "start": llm.seconds(frame.get("time")),
                        "reason": "手动复核" if manual else reason}
                self.status = dict(meta, state="sampling")
                self.pair = {"at": now}
                self.worker = threading.Thread(target=self._run, daemon=True, name="cabin-vision",
                    args=(self.generation, (jpeg, poses), meta))
                try:
                    self.worker.start()
                except RuntimeError:
                    self.worker = self.pair = None
                    self.status = dict(meta, state="error", detail="服务暂忙")
            return dict(self.status, auto=self.auto, present=True, candidate=reason,
                        cooldown=max(0, math.ceil(8 - now + self.last_submit)) if self.auto else 0)

    def _run(self, gen, first, meta):
        result = dict(meta, state="error", detail="本次复核不可用")
        try:
            with self.cv:
                self.cv.wait_for(lambda: not self._valid(gen) or "second" in self.pair
                                 or "cancel" in self.pair, timeout=1.6)
                if not self._valid(gen):
                    return
                pair, self.pair = self.pair, None
                if "cancel" in pair or "second" not in pair:
                    result = dict(meta, state="unclear", detail="采集中断，未发送")
                    return
            boxes = [pose["driver"]["box"] for _, pose in (first, pair["second"])]
            centers = [(x+w/2, y+h/2) for x, y, w, h in boxes]
            if math.dist(*centers) > min(b[2] for b in boxes) * .55:
                result = dict(meta, state="unclear", detail="主驾位置变化，未发送")
                return
            images = [crop_jpeg(*first), crop_jpeg(*pair["second"])]
            del first, pair
            config = llm.model_config()
            if not config or config.provider != "qwen":
                return
            if not llm.SLOTS.acquire(blocking=False):
                result["detail"] = "模型正忙，请稍后重试"
                return
            try:
                if self.budget.reserve():
                    result["detail"] = "调用额度不可用"
                    return
                with self.cv:
                    if not self._valid(gen):
                        return
                    self.last_submit = time.monotonic()
                    self.status = dict(meta, state="loading")
                labels = timed_review(images, config, result, "camera")
                result = dict(meta, state="match" if labels else "unclear", labels=labels, ms=result["ms"])
            finally:
                llm.SLOTS.release()
        except urllib.error.HTTPError as exc:
            result["detail"] = f"千问 HTTP {exc.code}，未转发其他模型"
            exc.close()
        except OSError:
            result["detail"] = "网络或图像处理异常"
        except (KeyError, IndexError, AttributeError, TypeError, ValueError):
            result["detail"] = "图像或模型结果未通过校验"
        finally:
            with self.cv:
                self.worker = None
                if self.generation == gen:
                    self.pair = None
                    if self._valid(gen):
                        self.remember(self.owner, result)
                        self.status = result
                    else:
                        self._reset()
                self.cv.notify_all()
