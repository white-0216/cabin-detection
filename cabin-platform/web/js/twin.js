/*
 * 前排双席数字孪生姿态座舱引擎 v2（生物力学刚体约束防跳变版：web/js/twin.js）
 * 彻底解决单帧关键点抖动与头部/躯干异常跳变的四层机制：
 * 1. 强惯性平滑躯干参考系：单肩掉点时用平滑肩宽矢量推算，杜绝坐标原点与尺度突变
 * 2. 五点融合颈椎定长头部刚体（鼻+双眼+双耳 -> 受生理角速度限幅的颈部摆角 θ_head）：
 *    头部以恒定解剖学颈长锚定于锁骨中心，物理上彻底杜绝头部忽高忽低、缩入胸口或瞬移跳变
 * 3. 刚体躯干梯形与上肢骨骼定长限幅：每帧施加人体生理最大角速度钳位（Slew-Rate Limiter），单帧毛刺无法拉偏骨架
 * 4. 帧索引去重 + 60Hz 帧间平滑渲染：同一视频帧不重复步进滤波，相邻帧间丝滑过渡
 */
(function () {
  "use strict";

  const BELT_TEXT = {
    fastened: "斜挎安全带已锁止",
    waist_only: "仅系腰带 · 肩带缺失",
    unfastened: "未系安全带",
    unknown: "织带状态待确认"
  };

  const AGE_TEXT = {
    "0-6": "儿童",
    "8-16": "青少年",
    "18-100": "成人",
    unknown: ""
  };

  const GENDER_TEXT = {
    male: "男",
    female: "女",
    unknown: ""
  };

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  // 带单步生理最大位移钳位（Slew-Rate Clamp）的一阶平滑：单帧大毛刺被硬限幅拦截，连续真实运动顺滑跟进
  function slewSmooth(current, target, alpha, maxStep) {
    const rawStep = (target - current) * alpha;
    const step = clamp(rawStep, -maxStep, maxStep);
    return current + step;
  }

  class BiomechanicalSeatModel {
    constructor() {
      this.reset();
    }

    reset() {
      this.initialized = false;
      this.presentHold = 0;
      this.lastFrameKey = null;
      this.lastTime = -999;

      // 图像空间平滑躯干基准（强阻尼防坐标原点跳变）
      this.refShX = 0;
      this.refShY = 0;
      this.refSpan = 180;

      // 归一化数字孪生空间刚体姿态参数（以座椅躯干中心为基准）
      this.spineDeg = 0;       // 躯干侧倾角 [-20°, +20°]
      this.headTiltDeg = 0;    // 颈部头部偏摆角 [-22°, +22°]
      this.hipMix = 0;         // 腰髋倾角连续融合权重（消除髋点闪烁导致脊柱左右抽动）

      // 左右手臂肘、腕平滑局部坐标（屏幕右侧肩为 L=5，屏幕左侧肩为 R=6）
      this.limbs = {
        lElb: { x: 0.62, y: 0.48, active: true, alpha: 1 },
        lWri: { x: 0.36, y: 0.72, active: true, alpha: 1 },
        rElb: { x: -0.62, y: 0.48, active: true, alpha: 1 },
        rWri: { x: -0.36, y: 0.72, active: true, alpha: 1 }
      };
    }

    // 约束单侧手臂骨骼长度在合理人体解剖比例内，防止单点飞出屏幕
    _regularizeArm(shX, shY, elb, wri, minUpper, maxUpper, minFore, maxFore) {
      let ux = elb.x - shX;
      let uy = elb.y - shY;
      let uLen = Math.hypot(ux, uy) || 0.001;
      const clampedU = clamp(uLen, minUpper, maxUpper);
      ux = (ux / uLen) * clampedU;
      uy = (uy / uLen) * clampedU;
      const ex = shX + ux;
      const ey = shY + uy;

      let fx = wri.x - ex;
      let fy = wri.y - ey;
      let fLen = Math.hypot(fx, fy) || 0.001;
      const clampedF = clamp(fLen, minFore, maxFore);
      fx = (fx / fLen) * clampedF;
      fy = (fy / fLen) * clampedF;

      return {
        elb: [ex, ey],
        wri: [ex + fx, ey + fy]
      };
    }

    ingestFrame(pose, present, frameTime, frameKey, liveLowLatency = false) {
      const prevTime = this.lastTime;
      const timeJump = !liveLowLatency && Math.abs(frameTime - prevTime) > 0.55;
      const rawDt = (this.initialized && frameTime > prevTime) ? (frameTime - prevTime) : (liveLowLatency ? 0.085 : 0.033);
      // 将原 30FPS 基准步长按真实帧间隔自适应放大，消除树莓派 8~14FPS 实时流下的慢动作滞后
      const dtFrames = clamp(rawDt * 30.0, 1.0, 7.5);
      this.lastTime = frameTime;

      if (!present || !pose || !Array.isArray(pose.points)) {
        if (timeJump) {
          this.reset();
          return false;
        }
        if (this.presentHold > 0) {
          this.presentHold -= 1;
          return this.initialized;
        }
        this.reset();
        return false;
      }

      this.presentHold = liveLowLatency ? 2 : 5;

      // 同一视频帧在 60Hz 刷新下不重复叠加滤波步长
      if (!timeJump && this.initialized && frameKey !== undefined && frameKey === this.lastFrameKey) {
        return true;
      }
      this.lastFrameKey = frameKey;

      const pts = pose.points;
      const box = pose.box || [0, 0, 260, 340];
      const p5 = pts[5]; // 解剖左肩（正视画面偏右）
      const p6 = pts[6]; // 解剖右肩（正视画面偏左）

      // 1. 更新躯干参考锚点 (refShX, refShY, refSpan)
      let obsShX, obsShY, obsSpan;
      if (p5 && p6) {
        obsShX = (p5[0] + p6[0]) * 0.5;
        obsShY = (p5[1] + p6[1]) * 0.5;
        obsSpan = clamp(Math.hypot(p5[0] - p6[0], p5[1] - p6[1]), 48, 520);
      } else if (p5 && this.initialized) {
        obsSpan = this.refSpan;
        obsShX = p5[0] - 0.48 * obsSpan;
        obsShY = p5[1];
      } else if (p6 && this.initialized) {
        obsSpan = this.refSpan;
        obsShX = p6[0] + 0.48 * obsSpan;
        obsShY = p6[1];
      } else if (this.initialized && !timeJump) {
        // 双肩同时瞬时遮挡时直接锁定上一帧参考系，绝不跳变到粗糙检测框
        obsShX = this.refShX;
        obsShY = this.refShY;
        obsSpan = this.refSpan;
      } else {
        obsSpan = clamp(box[2] * 0.42, 56, 460);
        obsShX = box[0] + box[2] * 0.5;
        obsShY = box[1] + box[3] * 0.38;
      }

      if (!this.initialized || timeJump) {
        this.refShX = obsShX;
        this.refShY = obsShY;
        this.refSpan = obsSpan;
      } else if (liveLowLatency) {
        // 实时流：静止死区强锁参考原点与肩宽尺度（杜绝归一化四肢随肩宽呼吸伸缩），大幅侧倾主动位移快速顺滑跟进
        const curSpanRef = Math.max(48, this.refSpan);
        const moveRatio = Math.hypot(obsShX - this.refShX, obsShY - this.refShY) / curSpanRef;
        if (moveRatio <= 0.022) {
          this.refShX += (obsShX - this.refShX) * 0.08;
          this.refShY += (obsShY - this.refShY) * 0.08;
        } else {
          const rAlpha = moveRatio >= 0.085 ? 0.86 : (0.22 + 0.64 * ((moveRatio - 0.022) / 0.063));
          this.refShX += (obsShX - this.refShX) * rAlpha;
          this.refShY += (obsShY - this.refShY) * rAlpha;
        }
        const spanDiffRatio = Math.abs(obsSpan - this.refSpan) / curSpanRef;
        if (spanDiffRatio <= 0.038) {
          this.refSpan += (obsSpan - this.refSpan) * 0.06;
        } else {
          this.refSpan = slewSmooth(this.refSpan, obsSpan, 0.26, curSpanRef * 0.055);
        }
      } else {
        this.refShX = slewSmooth(this.refShX, obsShX, Math.min(0.52, 0.14 * dtFrames), this.refSpan * 0.045 * dtFrames);
        this.refShY = slewSmooth(this.refShY, obsShY, Math.min(0.52, 0.14 * dtFrames), this.refSpan * 0.04 * dtFrames);
        this.refSpan = slewSmooth(this.refSpan, obsSpan, Math.min(0.40, 0.09 * dtFrames), this.refSpan * 0.022 * dtFrames);
      }

      const span = Math.max(48, this.refSpan);

      // 2. 躯干脊柱侧倾角（双肩基准连续融合腰髋，彻底杜绝底边单髋闪烁引发的脊柱公式切换抽动）
      const p11 = pts[11];
      const p12 = pts[12];
      let shSpineDeg = this.spineDeg;
      if (p5 && p6) {
        const sdx = Math.max(36, Math.abs(p5[0] - p6[0]));
        const sdy = p5[1] - p6[1];
        shSpineDeg = clamp(((Math.atan2(sdy, sdx) * 180) / Math.PI) * 0.85, -16, 16);
      }
      const validPelvis = Boolean(
        p11 && p12 &&
        ((p11[1] + p12[1]) * 0.5 - this.refShY) > span * 0.62 &&
        Math.hypot(p11[0] - p12[0], p11[1] - p12[1]) >= span * 0.34
      );
      this.hipMix = (!this.initialized || timeJump)
        ? (validPelvis ? 1 : 0)
        : (this.hipMix + ((validPelvis ? 1 : 0) - this.hipMix) * 0.16);
      let targetSpineDeg = shSpineDeg;
      if (validPelvis && p11 && p12) {
        const hipX = (p11[0] + p12[0]) * 0.5;
        const hipY = (p11[1] + p12[1]) * 0.5;
        const dy = Math.max(36, hipY - this.refShY);
        const dx = this.refShX - hipX;
        const hipSpineDeg = clamp((Math.atan2(dx, dy) * 180) / Math.PI, -18, 18);
        targetSpineDeg = shSpineDeg * (1 - this.hipMix) + hipSpineDeg * this.hipMix;
      }
      if (!this.initialized || timeJump) {
        this.spineDeg = targetSpineDeg;
      } else if (liveLowLatency) {
        const spDiff = Math.abs(targetSpineDeg - this.spineDeg);
        if (spDiff > 0.35) {
          const spAlpha = spDiff <= 1.1 ? 0.10 : (spDiff >= 5.5 ? 0.78 : (0.22 + 0.56 * ((spDiff - 1.1) / 4.4)));
          this.spineDeg = slewSmooth(this.spineDeg, targetSpineDeg, spAlpha, 4.2);
        }
      } else {
        this.spineDeg = slewSmooth(this.spineDeg, targetSpineDeg, Math.min(0.55, 0.16 * dtFrames), 0.95 * dtFrames);
      }

      // 3. 头部刚体融合 -> 恒定颈长偏摆角（优先使用鼻+双眼稳定三角，免疫单耳掉点横向跳变）
      const triadCount = [pts[0], pts[1], pts[2]].filter((hp) => hp && Number.isFinite(hp[0]) && Number.isFinite(hp[1])).length;
      const maxHeadIdx = triadCount >= 2 ? 2 : 4;
      const headWeights = [1.5, 1.0, 1.0, 0.65, 0.65];
      let sumW = 0, sumHx = 0, sumHy = 0;
      for (let hi = 0; hi <= maxHeadIdx; hi++) {
        const hp = pts[hi];
        if (hp && Number.isFinite(hp[0]) && Number.isFinite(hp[1])) {
          const w = headWeights[hi];
          sumHx += hp[0] * w;
          sumHy += hp[1] * w;
          sumW += w;
        }
      }

      if (sumW > 0) {
        const hx = sumHx / sumW;
        const hy = sumHy / sumW;
        const neckDy = Math.max(span * 0.30, this.refShY - hy);
        const neckDx = hx - this.refShX;
        const obsHeadDeg = clamp((Math.atan2(neckDx, neckDy) * 180) / Math.PI, -22, 22);
        if (!this.initialized || timeJump) {
          this.headTiltDeg = obsHeadDeg;
        } else if (liveLowLatency) {
          const hdDiff = Math.abs(obsHeadDeg - this.headTiltDeg);
          if (hdDiff > 0.35) {
            const hdAlpha = hdDiff <= 1.2 ? 0.10 : (hdDiff >= 6.0 ? 0.82 : (0.24 + 0.58 * ((hdDiff - 1.2) / 4.8)));
            this.headTiltDeg = slewSmooth(this.headTiltDeg, obsHeadDeg, hdAlpha, 5.0);
          }
        } else {
          this.headTiltDeg = slewSmooth(this.headTiltDeg, obsHeadDeg, Math.min(0.58, 0.16 * dtFrames), 1.15 * dtFrames);
        }
      }

      // 4. 左右手臂肘腕自适应跟手（静止死区锁死消除微颤，大动作连续提增益 + 生理角速度限幅防飞点）
      const updateLimbJoint = (slot, rawPt, defX, defY, baseMaxStep) => {
        if (rawPt && Number.isFinite(rawPt[0]) && Number.isFinite(rawPt[1])) {
          const tx = clamp((rawPt[0] - this.refShX) / span, -1.25, 1.25);
          const ty = clamp((rawPt[1] - this.refShY) / span, -1.05, 1.35);
          if (!this.initialized || timeJump) {
            slot.x = tx;
            slot.y = ty;
          } else if (liveLowLatency) {
            const jDist = Math.hypot(tx - slot.x, ty - slot.y);
            if (jDist > 0.008) {
              if (jDist <= 0.026) {
                slot.x += (tx - slot.x) * 0.09;
                slot.y += (ty - slot.y) * 0.09;
              } else {
                const lAlpha = jDist >= 0.11 ? 0.88 : (0.22 + 0.66 * ((jDist - 0.026) / 0.084));
                slot.x = slewSmooth(slot.x, tx, lAlpha, 0.42);
                slot.y = slewSmooth(slot.y, ty, lAlpha, 0.42);
              }
            }
          } else {
            const jDist = Math.hypot(tx - slot.x, ty - slot.y);
            const boost = jDist > 0.22 ? 1.8 : 1.0;
            const lAlpha = Math.min(0.76, 0.34 * dtFrames * (boost > 1 ? 1.25 : 1.0));
            const lMax = baseMaxStep * dtFrames * boost;
            slot.x = slewSmooth(slot.x, tx, lAlpha, lMax);
            slot.y = slewSmooth(slot.y, ty, lAlpha, lMax);
          }
          slot.active = true;
          slot.alpha = 1.0;
        } else if (!this.initialized || timeJump) {
          slot.x = defX;
          slot.y = defY;
          slot.active = true;
          slot.alpha = 0.72;
        } else {
          const decayStep = liveLowLatency ? 0.035 : (0.015 * dtFrames);
          slot.x = slewSmooth(slot.x, defX, liveLowLatency ? 0.10 : 0.04 * dtFrames, decayStep);
          slot.y = slewSmooth(slot.y, defY, liveLowLatency ? 0.10 : 0.04 * dtFrames, decayStep);
          slot.alpha = Math.max(0.55, slot.alpha * 0.96);
        }
      };

      updateLimbJoint(this.limbs.lElb, pts[7], 0.62, 0.48, 0.055);
      const lWriDefX = (pts[7] && this.limbs.lElb.y < 0.20) ? clamp(this.limbs.lElb.x * 1.05, -1.15, 1.15) : 0.36;
      const lWriDefY = (pts[7] && this.limbs.lElb.y < 0.20) ? clamp(this.limbs.lElb.y - 0.36, -0.95, 0.20) : 0.72;
      updateLimbJoint(this.limbs.lWri, pts[9], lWriDefX, lWriDefY, 0.068);
      updateLimbJoint(this.limbs.rElb, pts[8], -0.62, 0.48, 0.055);
      const rWriDefX = (pts[8] && this.limbs.rElb.y < 0.20) ? clamp(this.limbs.rElb.x * 1.05, -1.15, 1.15) : -0.36;
      const rWriDefY = (pts[8] && this.limbs.rElb.y < 0.20) ? clamp(this.limbs.rElb.y - 0.36, -0.95, 0.20) : 0.72;
      updateLimbJoint(this.limbs.rWri, pts[10], rWriDefX, rWriDefY, 0.068);

      this.initialized = true;
      return true;
    }

    // 输出当前刚体约束后的标准座舱局部骨架坐标（单位为 unit）
    getRigCoordinates() {
      const spineRad = (this.spineDeg * Math.PI) / 180;
      const headRad = ((this.spineDeg * 0.45 + this.headTiltDeg * 0.85) * Math.PI) / 180;

      // 骨盆中心固定在虚拟桶椅座垫中心，躯干绕骨盆按 spineRad 自然侧倾
      const pelvisX = 0;
      const pelvisY = 1.04;
      const torsoLen = 1.04;

      const neckX = pelvisX + Math.sin(spineRad) * torsoLen;
      const neckY = pelvisY - Math.cos(spineRad) * torsoLen;

      // 双肩刚体横梁（恒定肩宽 0.96 * unit，绝不忽宽忽窄）
      const halfSh = 0.48;
      const cosS = Math.cos(spineRad * 0.65);
      const sinS = Math.sin(spineRad * 0.65);
      const shR = [neckX - cosS * halfSh, neckY - sinS * halfSh]; // 画面左肩 (对应 j6)
      const shL = [neckX + cosS * halfSh, neckY + sinS * halfSh]; // 画面右肩 (对应 j5)

      const hipR = [pelvisX - 0.35, pelvisY];
      const hipL = [pelvisX + 0.35, pelvisY];

      // 恒定解剖学颈长 0.56 * unit -> 头部绝对平滑零跳变！
      const neckLen = 0.56;
      const headCenter = [
        neckX + Math.sin(headRad) * neckLen,
        neckY - Math.cos(headRad) * neckLen
      ];

      // 左右上肢定长正则化
      const leftArm = this._regularizeArm(
        shL[0], shL[1],
        { x: this.limbs.lElb.x + neckX * 0.5, y: this.limbs.lElb.y },
        { x: this.limbs.lWri.x + neckX * 0.5, y: this.limbs.lWri.y },
        0.44, 0.68, 0.40, 0.66
      );
      const rightArm = this._regularizeArm(
        shR[0], shR[1],
        { x: this.limbs.rElb.x + neckX * 0.5, y: this.limbs.rElb.y },
        { x: this.limbs.rWri.x + neckX * 0.5, y: this.limbs.rWri.y },
        0.44, 0.68, 0.40, 0.66
      );

      return {
        neck: [neckX, neckY],
        pelvis: [pelvisX, pelvisY],
        head: headCenter,
        headRad,
        shL, shR,
        hipL, hipR,
        lElb: leftArm.elb,
        lWri: leftArm.wri,
        rElb: rightArm.elb,
        rWri: rightArm.wri
      };
    }
  }

  class CabinDigitalTwinRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.flip = false;
      this.frame = null;
      this.pulseClock = 0;
      this.driverFilter = new BiomechanicalSeatModel();
      this.codriverFilter = new BiomechanicalSeatModel();
      this._startAmbientLoop();
    }

    setFlip(flip) {
      if (this.flip !== Boolean(flip)) {
        this.flip = Boolean(flip);
        this.driverFilter.reset();
        this.codriverFilter.reset();
      }
    }

    setFrame(frame, liveLowLatency = false) {
      this.frame = frame;
      if (!frame) return;
      this._lastSetFrameTs = performance.now();
      if (liveLowLatency) {
        this.pulseClock += 0.14;
      }
      const fp = frame.front_pose || {};
      const drvKey = this.flip ? "codriver" : "driver";
      const codKey = this.flip ? "driver" : "codriver";
      const t = Number(frame.time || 0);
      const fKey = frame.index !== undefined ? frame.index : t;

      this.driverActive = this.driverFilter.ingestFrame(fp[drvKey], Boolean(frame[`${drvKey}_present`]), t, fKey, Boolean(liveLowLatency));
      this.codriverActive = this.codriverFilter.ingestFrame(fp[codKey], Boolean(frame[`${codKey}_present`]), t, fKey, Boolean(liveLowLatency));
      this.draw();
    }

    _startAmbientLoop() {
      let lastDrawTs = 0;
      const step = (ts) => {
        if (this.frame && !document.hidden) {
          // 实时 SSE 连续推帧期间（<160ms）已由 setFrame 高频驱动重绘与呼吸相位，暂停环境循环消除双倍软件光栅开销
          const liveDriving = (ts - (this._lastSetFrameTs || 0)) < 160;
          if (!liveDriving) {
            const drvKey = this.flip ? "codriver" : "driver";
            const codKey = this.flip ? "driver" : "codriver";
            const needPulse =
              Boolean(this.frame[`${drvKey}_hand_raised`]) ||
              (this.driverActive && (this.frame[`${drvKey}_belt_status`] === "unfastened" || this.frame[`${drvKey}_belt_status`] === "waist_only")) ||
              (this.codriverActive && (this.frame[`${codKey}_belt_status`] === "unfastened" || this.frame[`${codKey}_belt_status`] === "waist_only"));
            if (needPulse && ts - lastDrawTs >= 65) {
              this.pulseClock += 0.14;
              lastDrawTs = ts;
              this.draw();
            }
          }
        }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }

    _drawBucketSeatWireframe(ctx, cx, cy, unit, accent, occupied) {
      ctx.save();
      const baseAlpha = occupied ? 0.34 : (0.14 + Math.sin(this.pulseClock) * 0.03);
      ctx.strokeStyle = accent;
      ctx.globalAlpha = baseAlpha;
      ctx.lineWidth = 1.35;

      const hrW = unit * 0.72;
      const hrH = unit * 0.42;
      ctx.beginPath();
      ctx.roundRect(cx - hrW * 0.5, cy - unit * 1.34, hrW, hrH, 10);
      ctx.stroke();

      ctx.globalAlpha = baseAlpha * 0.55;
      ctx.beginPath();
      ctx.moveTo(cx - hrW * 0.28, cy - unit * 1.13);
      ctx.lineTo(cx + hrW * 0.28, cy - unit * 1.13);
      ctx.stroke();

      ctx.globalAlpha = baseAlpha;
      ctx.beginPath();
      ctx.moveTo(cx - unit * 0.56, cy - unit * 0.86);
      ctx.quadraticCurveTo(cx - unit * 0.92, cy - unit * 0.22, cx - unit * 0.76, cy + unit * 1.10);
      ctx.lineTo(cx + unit * 0.76, cy + unit * 1.10);
      ctx.quadraticCurveTo(cx + unit * 0.92, cy - unit * 0.22, cx + unit * 0.56, cy - unit * 0.86);
      ctx.closePath();
      ctx.stroke();

      ctx.globalAlpha = baseAlpha * 0.48;
      ctx.beginPath();
      ctx.moveTo(cx - unit * 0.40, cy - unit * 0.76);
      ctx.lineTo(cx - unit * 0.46, cy + unit * 0.98);
      ctx.moveTo(cx + unit * 0.40, cy - unit * 0.76);
      ctx.lineTo(cx + unit * 0.46, cy + unit * 0.98);
      ctx.moveTo(cx - unit * 0.42, cy - unit * 0.15);
      ctx.lineTo(cx + unit * 0.42, cy - unit * 0.15);
      ctx.moveTo(cx - unit * 0.44, cy + unit * 0.42);
      ctx.lineTo(cx + unit * 0.44, cy + unit * 0.42);
      ctx.stroke();

      ctx.globalAlpha = baseAlpha * 0.9;
      ctx.beginPath();
      ctx.roundRect(cx - unit * 0.84, cy + unit * 1.12, unit * 1.68, unit * 0.30, 8);
      ctx.stroke();
      ctx.restore();
    }

    _drawSeatbeltVector(ctx, cx, cy, unit, beltStatus, isOuterLeft, rig) {
      const anchorTop = isOuterLeft
        ? [cx - unit * 0.74, cy - unit * 0.74]
        : [cx + unit * 0.74, cy - unit * 0.74];
      const hipY = cy + rig.pelvis[1] * unit;
      const buckleBot = isOuterLeft
        ? [cx + unit * 0.46, hipY]
        : [cx - unit * 0.46, hipY];
      const lapOuter = isOuterLeft
        ? [cx - unit * 0.50, hipY]
        : [cx + unit * 0.50, hipY];

      const shAnchor = isOuterLeft ? rig.shR : rig.shL;
      const shoulderPass = [
        cx + shAnchor[0] * 0.55 * unit,
        cy + shAnchor[1] * unit + unit * 0.06
      ];

      ctx.save();
      ctx.lineCap = "round";

      if (beltStatus === "fastened") {
        ctx.strokeStyle = "rgba(52, 211, 153, 0.24)";
        ctx.lineWidth = 8;
        ctx.beginPath();
        ctx.moveTo(anchorTop[0], anchorTop[1]);
        ctx.quadraticCurveTo(shoulderPass[0], shoulderPass[1], buckleBot[0], buckleBot[1]);
        ctx.stroke();

        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        ctx.moveTo(anchorTop[0], anchorTop[1]);
        ctx.quadraticCurveTo(shoulderPass[0], shoulderPass[1], buckleBot[0], buckleBot[1]);
        ctx.moveTo(lapOuter[0], lapOuter[1]);
        ctx.lineTo(buckleBot[0], buckleBot[1]);
        ctx.stroke();
      } else if (beltStatus === "waist_only") {
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(lapOuter[0], lapOuter[1]);
        ctx.lineTo(buckleBot[0], buckleBot[1]);
        ctx.stroke();

        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = `rgba(251, 191, 36, ${0.38 + Math.sin(this.pulseClock * 2) * 0.16})`;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(anchorTop[0], anchorTop[1]);
        ctx.quadraticCurveTo(shoulderPass[0], shoulderPass[1], buckleBot[0], buckleBot[1]);
        ctx.stroke();
      } else if (beltStatus === "unfastened") {
        const pulse = 0.48 + Math.sin(this.pulseClock * 2.5) * 0.24;
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = `rgba(255, 93, 108, ${pulse})`;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(anchorTop[0], anchorTop[1]);
        ctx.quadraticCurveTo(shoulderPass[0], shoulderPass[1], buckleBot[0], buckleBot[1]);
        ctx.moveTo(lapOuter[0], lapOuter[1]);
        ctx.lineTo(buckleBot[0], buckleBot[1]);
        ctx.stroke();
      }

      ctx.setLineDash([]);
      ctx.fillStyle = beltStatus === "fastened" ? "#34d399" : (beltStatus === "waist_only" ? "#fbbf24" : "#ff5d6c");
      ctx.beginPath();
      ctx.arc(buckleBot[0], buckleBot[1], 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    _drawRiggedOccupant(ctx, cx, cy, unit, accent, model, rig, handAlert, handSide, isDriver) {
      const S = (pt) => [cx + pt[0] * unit, cy + pt[1] * unit];

      const pShR = S(rig.shR);
      const pShL = S(rig.shL);
      const pHipR = S(rig.hipR);
      const pHipL = S(rig.hipL);
      const pNeck = S(rig.neck);
      const pPelvis = S(rig.pelvis);
      const pHead = S(rig.head);
      const pLElb = S(rig.lElb);
      const pLWri = S(rig.lWri);
      const pRElb = S(rig.rElb);
      const pRWri = S(rig.rWri);

      // 1. 刚体躯干微光面与脊柱中轴线
      ctx.save();
      ctx.fillStyle = accent;
      ctx.globalAlpha = 0.08;
      ctx.beginPath();
      ctx.moveTo(pShR[0], pShR[1]);
      ctx.lineTo(pShL[0], pShL[1]);
      ctx.lineTo(pHipL[0], pHipL[1]);
      ctx.lineTo(pHipR[0], pHipR[1]);
      ctx.closePath();
      ctx.fill();

      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = Math.abs(model.spineDeg) >= 12 ? "#fbbf24" : accent;
      ctx.globalAlpha = 0.62;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pNeck[0], pNeck[1]);
      ctx.lineTo(pPelvis[0], pPelvis[1]);
      ctx.stroke();
      ctx.restore();

      // 2. 恒定颈长颈椎连杆 + 头部姿态球（丝滑摆动、绝对零跳变）
      const headR = unit * 0.26;
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.globalAlpha = 0.78;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(pNeck[0], pNeck[1]);
      ctx.lineTo(pHead[0] - Math.sin(rig.headRad) * headR * 0.85, pHead[1] + Math.cos(rig.headRad) * headR * 0.85);
      ctx.stroke();

      ctx.globalAlpha = 1.0;
      ctx.fillStyle = "rgba(8, 13, 22, 0.85)";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(pHead[0], pHead[1], headR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // 头部水平视线基准轴（随 headRad 自然微倾）
      const eyeHalf = headR * 0.56;
      const ex = Math.cos(rig.headRad * 0.65) * eyeHalf;
      const ey = Math.sin(rig.headRad * 0.65) * eyeHalf;
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pHead[0] - ex, pHead[1] - ey - 2);
      ctx.lineTo(pHead[0] + ex, pHead[1] + ey - 2);
      ctx.stroke();
      ctx.restore();

      // 3. 躯干外框与单侧/双侧抬手高亮骨骼（融合后端 handSide="left"|"right"|"both" 与相对肩高离盘几何判定）
      const lOffWheel = (rig.lWri[1] - rig.shL[1]) < 0.36 || (rig.lElb[1] - rig.shL[1]) < 0.12;
      const rOffWheel = (rig.rWri[1] - rig.shR[1]) < 0.36 || (rig.rElb[1] - rig.shR[1]) < 0.12;
      const hasSide = ["left", "right", "both"].includes(handSide);
      const lRaised = handAlert && (hasSide ? handSide !== "right" : lOffWheel);
      const rRaised = handAlert && (hasSide ? handSide !== "left" : rOffWheel);
      const fallbackAlert = handAlert && !lRaised && !rRaised;

      const drawBone = (a, b, isAlert) => {
        ctx.save();
        ctx.strokeStyle = isAlert ? "#ff5d6c" : accent;
        ctx.lineWidth = isAlert ? 3.3 : 2.3;
        ctx.lineCap = "round";
        if (isAlert) {
          ctx.shadowColor = "#ff5d6c";
          ctx.shadowBlur = 10;
        }
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
        ctx.restore();
      };

      drawBone(pShR, pShL, false);
      drawBone(pShR, pHipR, false);
      drawBone(pShL, pHipL, false);
      drawBone(pHipR, pHipL, false);

      drawBone(pShL, pLElb, lRaised || fallbackAlert);
      drawBone(pLElb, pLWri, lRaised || fallbackAlert);
      drawBone(pShR, pRElb, rRaised || fallbackAlert);
      drawBone(pRElb, pRWri, rRaised || fallbackAlert);

      // 4. 主驾方向盘感应包络环
      if (isDriver) {
        const wheelY = cy + unit * 0.74;
        const wheelRx = unit * 0.45;
        const wheelRy = unit * 0.23;
        ctx.save();
        ctx.strokeStyle = handAlert
          ? `rgba(255, 93, 108, ${0.65 + Math.sin(this.pulseClock * 3) * 0.25})`
          : "rgba(78, 227, 212, 0.40)";
        ctx.lineWidth = handAlert ? 2.4 : 1.8;
        ctx.beginPath();
        ctx.ellipse(cx, wheelY, wheelRx, wheelRy, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 0.32;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(cx, wheelY, 4.5, 0, Math.PI * 2);
        ctx.moveTo(cx - wheelRx, wheelY);
        ctx.lineTo(cx + wheelRx, wheelY);
        ctx.moveTo(cx, wheelY);
        ctx.lineTo(cx, wheelY + wheelRy);
        ctx.stroke();
        ctx.restore();
      }

      // 5. 骨骼关节点
      const joints = [
        { p: pShR, alert: false },
        { p: pShL, alert: false },
        { p: pHipR, alert: false },
        { p: pHipL, alert: false },
        { p: pLElb, alert: lRaised || fallbackAlert },
        { p: pLWri, alert: lRaised || fallbackAlert },
        { p: pRElb, alert: rRaised || fallbackAlert },
        { p: pRWri, alert: rRaised || fallbackAlert }
      ];

      for (const jt of joints) {
        ctx.save();
        if (jt.alert) {
          ctx.beginPath();
          ctx.arc(jt.p[0], jt.p[1], 8, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255, 93, 108, 0.28)";
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(jt.p[0], jt.p[1], jt.alert ? 4.3 : 3.3, 0, Math.PI * 2);
        ctx.fillStyle = jt.alert ? "#ff5d6c" : "#f4f7fb";
        ctx.strokeStyle = jt.alert ? "#ff5d6c" : accent;
        ctx.lineWidth = 1.6;
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    draw() {
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width < 20 || rect.height < 20) return;

      const targetW = Math.round(rect.width * dpr);
      const targetH = Math.round(rect.height * dpr);
      if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
        this.canvas.width = targetW;
        this.canvas.height = targetH;
      }

      const ctx = this.ctx;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      ctx.save();
      ctx.strokeStyle = "rgba(229, 184, 105, 0.045)";
      ctx.lineWidth = 1;
      for (let gx = 32; gx < rect.width; gx += 40) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, rect.height); ctx.stroke();
      }
      for (let gy = 28; gy < rect.height; gy += 40) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(rect.width, gy); ctx.stroke();
      }
      ctx.restore();

      const midX = rect.width * 0.5;
      const grad = ctx.createLinearGradient(midX, 14, midX, rect.height - 14);
      grad.addColorStop(0, "rgba(229, 184, 105, 0)");
      grad.addColorStop(0.22, "rgba(229, 184, 105, 0.42)");
      grad.addColorStop(0.5, "rgba(246, 213, 142, 0.85)");
      grad.addColorStop(0.78, "rgba(229, 184, 105, 0.42)");
      grad.addColorStop(1, "rgba(229, 184, 105, 0)");
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(midX, 12);
      ctx.lineTo(midX, rect.height - 12);
      ctx.stroke();

      const frame = this.frame || {};
      const drvKey = this.flip ? "codriver" : "driver";
      const codKey = this.flip ? "driver" : "codriver";
      const unit = Math.min(rect.width * 0.162, rect.height * 0.252);
      const seatCy = rect.height * 0.46;

      const cabins = [
        {
          title: "主驾数字孪生舱",
          cx: rect.width * 0.25,
          accent: "#4ee3d4",
          active: this.driverActive,
          model: this.driverFilter,
          belt: frame[`${drvKey}_belt_status`] || "unknown",
          age: frame[`${drvKey}_age`] || "unknown",
          gender: frame[`${drvKey}_gender`] || "unknown",
          handAlert: Boolean(frame[`${drvKey}_hand_raised`]),
          handSide: frame[`${drvKey}_hand_side`] || null,
          isOuterLeft: true,
          isDriver: true
        },
        {
          title: "副驾数字孪生舱",
          cx: rect.width * 0.75,
          accent: "#ffb754",
          active: this.codriverActive,
          model: this.codriverFilter,
          belt: frame[`${codKey}_belt_status`] || "unknown",
          age: frame[`${codKey}_age`] || "unknown",
          gender: frame[`${codKey}_gender`] || "unknown",
          handAlert: false,
          handSide: null,
          isOuterLeft: false,
          isDriver: false
        }
      ];

      for (const cb of cabins) {
        ctx.save();
        ctx.font = "600 12.5px 'AlimamaFangYuanTiVF', 'Plus Jakarta Sans', sans-serif";
        ctx.fillStyle = cb.accent;
        ctx.fillText(cb.title, cb.cx - unit * 0.92, 24);

        const stateTxt = cb.active
          ? (cb.handAlert ? (cb.handSide === "both" ? "双手离盘告警" : "离盘告警") : "乘员在位")
          : "空座待机";
        ctx.font = "500 11px 'JetBrains Mono', 'AlimamaFangYuanTiVF', sans-serif";
        ctx.fillStyle = cb.handAlert ? "#ff5d6c" : (cb.active ? "#34d399" : "rgba(160, 174, 192, 0.65)");
        const tw = ctx.measureText(stateTxt).width;
        ctx.fillText(stateTxt, cb.cx + unit * 0.92 - tw, 24);
        ctx.restore();

        this._drawBucketSeatWireframe(ctx, cb.cx, seatCy, unit, cb.accent, cb.active);

        if (cb.active) {
          const rig = cb.model.getRigCoordinates();
          this._drawRiggedOccupant(ctx, cb.cx, seatCy - unit * 0.16, unit, cb.accent, cb.model, rig, cb.handAlert, cb.handSide, cb.isDriver);
          this._drawSeatbeltVector(ctx, cb.cx, seatCy - unit * 0.16, unit, cb.belt, cb.isOuterLeft, rig);

          const bioParts = [AGE_TEXT[cb.age], GENDER_TEXT[cb.gender]].filter(Boolean).join("·");
          const bioStr = bioParts ? `${bioParts}  |  ` : "";
          const tiltStr = `倾角 ${Math.abs(cb.model.spineDeg).toFixed(2)}°`;
          const beltStr = BELT_TEXT[cb.belt] || "织带待检";

          ctx.save();
          ctx.font = "500 11.5px 'AlimamaFangYuanTiVF', 'JetBrains Mono', sans-serif";
          ctx.fillStyle = cb.belt === "unfastened" ? "#ff8b96" : (cb.belt === "waist_only" ? "#fcd34d" : "#d6dde8");
          ctx.fillText(beltStr, cb.cx - ctx.measureText(beltStr).width * 0.5, rect.height - 26);

          ctx.font = "400 11px 'JetBrains Mono', 'AlimamaFangYuanTiVF', sans-serif";
          ctx.fillStyle = "rgba(163, 177, 198, 0.82)";
          const line2 = `${bioStr}脊柱${tiltStr}`;
          ctx.fillText(line2, cb.cx - ctx.measureText(line2).width * 0.5, rect.height - 10);
          ctx.restore();
        } else {
          ctx.save();
          ctx.font = "500 12px 'AlimamaFangYuanTiVF', sans-serif";
          ctx.fillStyle = "rgba(163, 177, 198, 0.45)";
          const idleTxt = "前排席位未检出乘员";
          ctx.fillText(idleTxt, cb.cx - ctx.measureText(idleTxt).width * 0.5, seatCy + 4);
          ctx.font = "400 11px 'JetBrains Mono', sans-serif";
          const subTxt = "低功耗周期静默巡检";
          ctx.fillText(subTxt, cb.cx - ctx.measureText(subTxt).width * 0.5, rect.height - 14);
          ctx.restore();
        }
      }
    }
  }

  window.CabinDigitalTwinRenderer = CabinDigitalTwinRenderer;
})();
