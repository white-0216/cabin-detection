/*
 * 左侧光学实景视口 AR 上半身人体骨骼与辅助取景渲染器（web/js/stage.js）
 * - 默认开启「实景人体骨架」：在真实视频回放与树莓派 30fps 实时摄像头画面上同步绘制高贴合度上半身驾驶骨架
 * - 自动屏蔽车内/桌面遮挡严重的下半身膝踝点（13..16），仅渲染头部视线环、锁骨肩线、躯干中轴与双臂肘腕关节
 * - 内置帧间自适应插值平滑（收敛后自动休眠零空转），主驾离盘抬手时在真实手腕叠加脉冲告警靶圈
 */
(function () {
  "use strict";

  const BELT_SHORT = {
    fastened: "已系带",
    belt: "已系带",
    waist_only: "仅系腰带",
    unfastened: "未系带",
    no_belt: "未系带",
    unknown: ""
  };

  function drawViewfinderTicks(ctx, x, y, w, h, color) {
    const L = 14;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(x, y + L); ctx.lineTo(x, y); ctx.lineTo(x + L, y);
    ctx.moveTo(x + w - L, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + L);
    ctx.moveTo(x, y + h - L); ctx.lineTo(x, y + h); ctx.lineTo(x + L, y + h);
    ctx.moveTo(x + w - L, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - L);
    ctx.stroke();
    ctx.restore();
  }

  function drawGlowBone(ctx, p1, p2, color, coreWidth) {
    if (!p1 || !p2) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.28;
    ctx.lineWidth = coreWidth + 4.5;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();

    ctx.globalAlpha = 0.94;
    ctx.lineWidth = coreWidth;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();
    ctx.restore();
  }

  function drawJointNode(ctx, pt, color, radius) {
    if (!pt) return;
    ctx.save();
    ctx.fillStyle = "rgba(7, 11, 19, 0.82)";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], Math.max(1.6, radius * 0.42), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  class CabinStageRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.showSkeleton = true;
      this.showRefBoxes = false;
      this.flip = false;
      this._lastFrame = null;
      this._lastPoseSize = null;
      this._preFlipped = false;
      this._smoothPts = { driver: null, codriver: null };
      this._structState = { driver: null, codriver: null };
      this._rafId = 0;
    }

    setOptions(opts) {
      if (opts.showSkeleton !== undefined) this.showSkeleton = Boolean(opts.showSkeleton);
      if (opts.showRefBoxes !== undefined) this.showRefBoxes = Boolean(opts.showRefBoxes);
      if (opts.flip !== undefined) this.flip = Boolean(opts.flip);
    }

    resetSmoothing() {
      this._smoothPts = { driver: null, codriver: null };
      this._structState = { driver: null, codriver: null };
      if (this._rafId) {
        cancelAnimationFrame(this._rafId);
        this._rafId = 0;
      }
    }

    clear() {
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      if (this.canvas.width !== Math.round(rect.width * dpr) || this.canvas.height !== Math.round(rect.height * dpr)) {
        this.canvas.width = Math.round(rect.width * dpr);
        this.canvas.height = Math.round(rect.height * dpr);
      }
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.ctx.clearRect(0, 0, rect.width, rect.height);
      return rect;
    }

    _stepSmoothPoints(seatRole, targetPts, srcW) {
      if (!Array.isArray(targetPts) || !targetPts.length) {
        this._smoothPts[seatRole] = null;
        return { pts: null, moving: false };
      }
      let cur = this._smoothPts[seatRole];
      const jumpResetDist = Math.max(80, srcW * 0.24);
      if (!cur || cur.length !== targetPts.length) {
        cur = targetPts.map((p) => (Array.isArray(p) && p.length >= 2 ? [Number(p[0]), Number(p[1])] : null));
        this._smoothPts[seatRole] = cur;
        return { pts: cur, moving: false };
      }

      let maxDelta = 0;
      // 实时流（_preFlipped=true）后端已完成施密特滞回与同向运动学门控，前端叠加静止微死区锁死 + 大动作高增益渐进贴合
      if (this._preFlipped) {
        const holdDist = Math.max(1.2, srcW * 0.002);
        const microDistLive = Math.max(3.6, srcW * 0.0058);
        const fastDistLive = Math.max(14.0, srcW * 0.024);
        for (let i = 0; i < Math.min(13, targetPts.length); i++) {
          const tp = targetPts[i];
          if (!Array.isArray(tp) || tp.length < 2) {
            cur[i] = null;
            continue;
          }
          const tx = Number(tp[0]);
          const ty = Number(tp[1]);
          if (!cur[i]) {
            cur[i] = [tx, ty];
            continue;
          }
          const dist = Math.hypot(tx - cur[i][0], ty - cur[i][1]);
          if (dist > jumpResetDist || dist >= fastDistLive) {
            cur[i][0] = tx;
            cur[i][1] = ty;
          } else if (dist > holdDist) {
            const ratio = dist <= microDistLive
              ? 0
              : Math.min(1, (dist - microDistLive) / Math.max(1, fastDistLive - microDistLive));
            const alpha = 0.20 + ratio * 0.72;
            cur[i][0] += (tx - cur[i][0]) * alpha;
            cur[i][1] += (ty - cur[i][1]) * alpha;
          }
        }
        for (let i = 13; i < cur.length; i++) {
          cur[i] = null;
        }
        return { pts: cur, moving: false };
      }

      const microDist = Math.max(3.0, srcW * 0.007);
      const fastDist = Math.max(15.0, srcW * 0.028);
      for (let i = 0; i < Math.min(13, targetPts.length); i++) {
        const tp = targetPts[i];
        if (!Array.isArray(tp) || tp.length < 2) {
          cur[i] = null;
          continue;
        }
        const tx = Number(tp[0]);
        const ty = Number(tp[1]);
        if (!cur[i]) {
          cur[i] = [tx, ty];
          continue;
        }
        const dist = Math.hypot(tx - cur[i][0], ty - cur[i][1]);
        if (dist > jumpResetDist) {
          cur[i] = [tx, ty];
          continue;
        }
        // 微幅抖动保持阻尼平滑，主动挥手/转头自动拉高响应系数至 0.90 实现零拖尾紧贴实景
        const ratio = dist <= microDist ? 0 : Math.min(1, (dist - microDist) / Math.max(1, fastDist - microDist));
        const alpha = 0.48 + ratio * 0.42;
        cur[i][0] += (tx - cur[i][0]) * alpha;
        cur[i][1] += (ty - cur[i][1]) * alpha;
        if (dist > maxDelta) maxDelta = dist;
      }
      for (let i = 13; i < cur.length; i++) {
        cur[i] = null;
      }
      return { pts: cur, moving: maxDelta > 0.65 };
    }

    _drawSeatSkeleton(ctx, pts, mapPt, spec) {
      if (!pts) return;
      const P = (idx) => (pts[idx] ? mapPt(pts[idx]) : null);

      const nose = P(0);
      const lEye = P(1);
      const rEye = P(2);
      const lEar = P(3);
      const rEar = P(4);
      const lSh = P(5);
      const rSh = P(6);
      const lElb = P(7);
      const rElb = P(8);
      const lWri = P(9);
      const rWri = P(10);
      const lHip = P(11);
      const rHip = P(12);

      const accent = spec.color;
      const alertColor = "#ff5e62";
      let st = this._structState[spec.seatRole];
      if (!st) {
        st = { hipMix: 0, headCenter: null, headR: 0 };
        this._structState[spec.seatRole] = st;
      }

      // 1. 完整上半身躯干梯形与脊柱中轴（平滑渐变融合腰髋与双肩解剖推算，彻底消除底边髋点显隐闪烁导致的躯干跳变）
      let neckBase = null;
      if (lSh && rSh) {
        drawGlowBone(ctx, lSh, rSh, accent, 2.6);
        neckBase = [(lSh[0] + rSh[0]) * 0.5, (lSh[1] + rSh[1]) * 0.5];

        const sdx = lSh[0] - rSh[0];
        const sdy = lSh[1] - rSh[1];
        const shSpan = Math.max(26, Math.hypot(sdx, sdy));
        const uSh = [sdx / shSpan, sdy / shSpan];
        let downVec = [-uSh[1], uSh[0]];
        if (downVec[1] < 0) {
          downVec = [uSh[1], -uSh[0]];
        }

        const viewBot = spec.viewBottom || (neckBase[1] + shSpan * 1.25);
        const bothHipsClean = Boolean(
          lHip && rHip &&
          lHip[1] > lSh[1] + shSpan * 0.54 &&
          rHip[1] > rSh[1] + shSpan * 0.54 &&
          lHip[1] < viewBot - 12 &&
          rHip[1] < viewBot - 12 &&
          Math.hypot(lHip[0] - rHip[0], lHip[1] - rHip[1]) >= shSpan * 0.34 &&
          Math.hypot(lHip[0] - rHip[0], lHip[1] - rHip[1]) <= shSpan * 1.38
        );
        st.hipMix += ((bothHipsClean ? 1 : 0) - st.hipMix) * 0.16;

        const maxVisLen = Math.max(shSpan * 0.48, (viewBot - 7 - neckBase[1]) / Math.max(0.35, downVec[1]));
        const torsoLen = Math.min(shSpan * 1.14, maxVisLen);
        const estHipMid = [neckBase[0] + downVec[0] * torsoLen, neckBase[1] + downVec[1] * torsoLen];
        const hipHalf = shSpan * 0.37;
        const estLHip = [estHipMid[0] + uSh[0] * hipHalf, estHipMid[1] + uSh[1] * hipHalf];
        const estRHip = [estHipMid[0] - uSh[0] * hipHalf, estHipMid[1] - uSh[1] * hipHalf];

        const mix = (bothHipsClean || (lHip && rHip)) ? st.hipMix : 0;
        const effLHip = (mix > 0.01 && lHip)
          ? [estLHip[0] * (1 - mix) + lHip[0] * mix, estLHip[1] * (1 - mix) + lHip[1] * mix]
          : estLHip;
        const effRHip = (mix > 0.01 && rHip)
          ? [estRHip[0] * (1 - mix) + rHip[0] * mix, estRHip[1] * (1 - mix) + rHip[1] * mix]
          : estRHip;
        const hipMid = [(effLHip[0] + effRHip[0]) * 0.5, (effLHip[1] + effRHip[1]) * 0.5];
        const chestMid = [neckBase[0] * 0.55 + hipMid[0] * 0.45, neckBase[1] * 0.55 + hipMid[1] * 0.45];

        // 躯干微光填充面（增强实景躯干立体辨识度且不遮挡衣物安全带细节）
        ctx.save();
        ctx.fillStyle = accent;
        ctx.globalAlpha = 0.08;
        ctx.beginPath();
        ctx.moveTo(lSh[0], lSh[1]);
        ctx.lineTo(rSh[0], rSh[1]);
        ctx.lineTo(effRHip[0], effRHip[1]);
        ctx.lineTo(effLHip[0], effLHip[1]);
        ctx.closePath();
        ctx.fill();
        ctx.restore();

        drawGlowBone(ctx, lSh, effLHip, accent, 2.1);
        drawGlowBone(ctx, rSh, effRHip, accent, 2.1);
        drawGlowBone(ctx, effLHip, effRHip, accent, 1.9);

        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = accent;
        ctx.globalAlpha = 0.72;
        ctx.lineWidth = 1.9;
        ctx.beginPath();
        ctx.moveTo(neckBase[0], neckBase[1]);
        ctx.lineTo(hipMid[0], hipMid[1]);
        ctx.stroke();
        ctx.restore();

        drawJointNode(ctx, neckBase, accent, 3.3);
        drawJointNode(ctx, chestMid, accent, 2.7);
        drawJointNode(ctx, effLHip, accent, 3.2);
        drawJointNode(ctx, effRHip, accent, 3.2);
      } else if (lSh || rSh) {
        neckBase = lSh || rSh;
      }

      // 2. 头部融合定位环（优先锁定鼻+双眼刚体三角，彻底消除侧脸单耳掉点导致的头环横向跳动与半径突变）
      const coreFacePts = [nose, lEye, rEye].filter(Boolean);
      const headPts = coreFacePts.length >= 2 ? coreFacePts : [nose, lEye, rEye, lEar, rEar].filter(Boolean);
      let headCenter = null;
      if (headPts.length >= 1) {
        let sx = 0;
        let sy = 0;
        headPts.forEach((p) => { sx += p[0]; sy += p[1]; });
        const rawCenter = [sx / headPts.length, sy / headPts.length];
        if (!st.headCenter) {
          st.headCenter = rawCenter;
        } else {
          const hd = Math.hypot(rawCenter[0] - st.headCenter[0], rawCenter[1] - st.headCenter[1]);
          if (hd > 1.0) {
            const hAlpha = hd >= 10.0 ? 0.92 : (0.24 + 0.68 * Math.min(1, (hd - 1.0) / 9.0));
            st.headCenter = [
              st.headCenter[0] + (rawCenter[0] - st.headCenter[0]) * hAlpha,
              st.headCenter[1] + (rawCenter[1] - st.headCenter[1]) * hAlpha
            ];
          }
        }
        headCenter = st.headCenter;
        const shSpan = (lSh && rSh) ? Math.hypot(lSh[0] - rSh[0], lSh[1] - rSh[1]) : 56;
        let rawHeadR = Math.max(13, Math.min(42, shSpan * 0.34));
        if (lEar && rEar) {
          rawHeadR = Math.max(rawHeadR, Math.hypot(lEar[0] - rEar[0], lEar[1] - rEar[1]) * 0.54);
        }
        if (!st.headR) {
          st.headR = rawHeadR;
        } else if (Math.abs(rawHeadR - st.headR) > 0.8) {
          st.headR += (rawHeadR - st.headR) * 0.16;
        }
        const headR = st.headR;

        if (neckBase) {
          const dx = headCenter[0] - neckBase[0];
          const dy = headCenter[1] - neckBase[1];
          const dist = Math.hypot(dx, dy) || 1;
          const rimPt = dist > headR
            ? [headCenter[0] - (dx / dist) * headR * 0.85, headCenter[1] - (dy / dist) * headR * 0.85]
            : headCenter;
          drawGlowBone(ctx, neckBase, rimPt, accent, 2.2);
        }

        ctx.save();
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.8;
        ctx.globalAlpha = 0.82;
        ctx.beginPath();
        ctx.arc(headCenter[0], headCenter[1], headR, 0, Math.PI * 2);
        ctx.stroke();

        if (lEye && rEye) {
          ctx.globalAlpha = 0.72;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(lEye[0], lEye[1]);
          ctx.lineTo(rEye[0], rEye[1]);
          ctx.stroke();
          drawJointNode(ctx, lEye, accent, 2.6);
          drawJointNode(ctx, rEye, accent, 2.6);
        }
        if (nose) {
          drawJointNode(ctx, nose, accent, 3.1);
        }
        ctx.restore();
      }

      // 3. 左右双臂骨骼与单手/双手离盘抬手脉冲告警高亮（支持左右独立或双手同时变红）
      const shSpanRef = (lSh && rSh) ? Math.hypot(lSh[0] - rSh[0], lSh[1] - rSh[1]) : 56;
      const lArmRef = (lSh && lElb) ? Math.max(18, Math.hypot(lSh[0] - lElb[0], lSh[1] - lElb[1])) : Math.max(24, shSpanRef * 0.82);
      const rArmRef = (rSh && rElb) ? Math.max(18, Math.hypot(rSh[0] - rElb[0], rSh[1] - rElb[1])) : Math.max(24, shSpanRef * 0.82);
      const lGeomRaised =
        (lSh && lWri && ((lSh[1] - lWri[1]) / lArmRef >= -0.15)) ||
        (!lWri && lSh && lElb && ((lSh[1] - lElb[1]) / Math.max(24, shSpanRef * 0.82) >= 0.10));
      const rGeomRaised =
        (rSh && rWri && ((rSh[1] - rWri[1]) / rArmRef >= -0.15)) ||
        (!rWri && rSh && rElb && ((rSh[1] - rElb[1]) / Math.max(24, shSpanRef * 0.82) >= 0.10));

      let highlightLeft = false;
      let highlightRight = false;
      if (spec.handAlert) {
        if (["left", "right", "both"].includes(spec.handSide)) {
          highlightLeft = spec.handSide !== "right";
          highlightRight = spec.handSide !== "left";
        } else {
          highlightLeft = Boolean(lGeomRaised);
          highlightRight = Boolean(rGeomRaised);
        }
        if (!highlightLeft && !highlightRight) {
          if (lWri && rWri) {
            if (lWri[1] <= rWri[1]) highlightLeft = true;
            if (rWri[1] <= lWri[1]) highlightRight = true;
          } else {
            highlightLeft = Boolean(lWri || lElb);
            highlightRight = Boolean(rWri || rElb);
          }
          if (!highlightLeft && !highlightRight) {
            highlightLeft = true;
            highlightRight = true;
          }
        }
      }

      const lArmColor = highlightLeft ? alertColor : accent;
      const rArmColor = highlightRight ? alertColor : accent;

      drawGlowBone(ctx, lSh, lElb, lArmColor, 2.6);
      drawGlowBone(ctx, lElb, lWri, lArmColor, 2.6);
      drawGlowBone(ctx, rSh, rElb, rArmColor, 2.6);
      drawGlowBone(ctx, rElb, rWri, rArmColor, 2.6);

      drawJointNode(ctx, lSh, accent, 4.2);
      drawJointNode(ctx, rSh, accent, 4.2);
      drawJointNode(ctx, lElb, lArmColor, 3.8);
      drawJointNode(ctx, rElb, rArmColor, 3.8);
      drawJointNode(ctx, lWri, lArmColor, highlightLeft ? 4.8 : 3.8);
      drawJointNode(ctx, rWri, rArmColor, highlightRight ? 4.8 : 3.8);

      // 危险抬手手腕脉冲靶圈（双手同时抬起时双腕同步显示红色脉冲靶圈）
      const alertWrists = [];
      if (highlightLeft && (lWri || lElb)) alertWrists.push(lWri || lElb);
      if (highlightRight && (rWri || rElb)) alertWrists.push(rWri || rElb);
      if (alertWrists.length > 0) {
        const pulse = 0.5 + 0.5 * Math.sin(performance.now() * 0.01);
        const rOuter = 11 + pulse * 5;
        ctx.save();
        ctx.strokeStyle = alertColor;
        ctx.lineWidth = 1.8;
        ctx.globalAlpha = 0.85 - pulse * 0.35;
        for (const aw of alertWrists) {
          ctx.beginPath();
          ctx.arc(aw[0], aw[1], rOuter, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;
        ctx.font = "600 11px 'AlimamaFangYuanTiVF', 'Plus Jakarta Sans', sans-serif";
        const drawAlertTag = (anchorPt, tagText) => {
          const tw = ctx.measureText(tagText).width;
          const tx = Math.max(6, Math.min(spec.stageW - tw - 16, anchorPt[0] - tw * 0.5 - 5));
          const ty = Math.max(20, anchorPt[1] - rOuter - 8);
          ctx.fillStyle = "rgba(32, 8, 12, 0.84)";
          ctx.strokeStyle = "rgba(255, 94, 98, 0.85)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(tx, ty - 13, tw + 10, 17, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#ff9ea1";
          ctx.fillText(tagText, tx + 5, ty - 1);
        };
        if (alertWrists.length === 2 && Math.abs(alertWrists[0][0] - alertWrists[1][0]) < 92) {
          const midPt = [
            (alertWrists[0][0] + alertWrists[1][0]) * 0.5,
            Math.min(alertWrists[0][1], alertWrists[1][1])
          ];
          drawAlertTag(midPt, "双手离盘告警");
        } else if (alertWrists.length === 2) {
          drawAlertTag(alertWrists[0], "离盘告警");
          drawAlertTag(alertWrists[1], "离盘告警");
        } else {
          drawAlertTag(alertWrists[0], (highlightLeft && highlightRight) ? "双手离盘告警" : "离盘告警");
        }
        ctx.restore();
      }

      // 4. 席位状态悬浮微标（位于头顶上方，不遮挡面部）
      const anchor = headCenter || neckBase;
      if (anchor) {
        const beltTxt = BELT_SHORT[spec.belt] || "";
        const pillText = beltTxt ? `${spec.shortRole} · ${beltTxt}` : spec.shortRole;
        ctx.save();
        ctx.font = "600 11px 'AlimamaFangYuanTiVF', 'Plus Jakarta Sans', sans-serif";
        const pw = ctx.measureText(pillText).width + 12;
        const px = Math.max(8, Math.min(spec.stageW - pw - 8, anchor[0] - pw * 0.5));
        const py = Math.max(10, anchor[1] - (headCenter ? 36 : 22));
        ctx.fillStyle = "rgba(7, 11, 19, 0.74)";
        ctx.strokeStyle = accent;
        ctx.globalAlpha = 0.92;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(px, py, pw, 18, 9);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = spec.belt === "unfastened" ? "#ff9ea1" : (spec.belt === "waist_only" ? "#fcd34d" : accent);
        ctx.fillText(pillText, px + 6, py + 13);
        ctx.restore();
      }
    }

    _drawCurrent(stepSmoothing) {
      const rect = this.clear();
      const frame = this._lastFrame;
      if (!frame || rect.width < 10 || rect.height < 10) return false;

      const poseSize = this._lastPoseSize;
      const srcW = (poseSize && poseSize[0]) || (frame.pose_size && frame.pose_size[0]) || 1280;
      const srcH = (poseSize && poseSize[1]) || (frame.pose_size && frame.pose_size[1]) || 720;
      const scale = Math.min(rect.width / srcW, rect.height / srcH);
      const rw = srcW * scale;
      const rh = srcH * scale;
      const ox = (rect.width - rw) * 0.5;
      const oy = (rect.height - rh) * 0.5;
      const mapPt = (pt) => [ox + pt[0] * scale, oy + pt[1] * scale];

      drawViewfinderTicks(this.ctx, ox + 10, oy + 10, rw - 20, rh - 20, "rgba(229, 184, 105, 0.34)");

      const fp = frame.front_pose || {};
      const effFlip = this._preFlipped ? false : this.flip;
      const drvKey = effFlip ? "codriver" : "driver";
      const codKey = effFlip ? "driver" : "codriver";

      const specs = [
        {
          seatRole: "driver",
          shortRole: "主驾",
          boxLabel: "主驾定位框",
          key: drvKey,
          color: "#4ee3d4",
          boxColor: "rgba(78, 227, 212, 0.72)",
          belt: frame[`${drvKey}_belt_status`] || "unknown",
          handAlert: Boolean(frame[`${drvKey}_hand_raised`]),
          handSide: frame[`${drvKey}_hand_side`] || null,
          stageW: rect.width,
          viewBottom: oy + rh
        },
        {
          seatRole: "codriver",
          shortRole: "副驾",
          boxLabel: "副驾定位框",
          key: codKey,
          color: "#ffb754",
          boxColor: "rgba(255, 183, 84, 0.72)",
          belt: frame[`${codKey}_belt_status`] || "unknown",
          handAlert: false,
          handSide: null,
          stageW: rect.width,
          viewBottom: oy + rh
        }
      ];

      let needNextTick = false;

      if (this.showSkeleton) {
        for (const sp of specs) {
          const pose = fp[sp.key];
          const present = Boolean(frame[`${sp.key}_present`]);
          if (!present || !pose || !Array.isArray(pose.points)) {
            this._smoothPts[sp.seatRole] = null;
            this._structState[sp.seatRole] = null;
            continue;
          }
          const res = stepSmoothing
            ? this._stepSmoothPoints(sp.seatRole, pose.points, srcW)
            : { pts: this._smoothPts[sp.seatRole] || pose.points, moving: false };
          if (res.moving || sp.handAlert) needNextTick = true;
          this._drawSeatSkeleton(this.ctx, res.pts, mapPt, sp);
        }
      }

      if (this.showRefBoxes) {
        for (const sp of specs) {
          const pose = fp[sp.key];
          if (!pose || !pose.box) continue;
          const bx = ox + pose.box[0] * scale;
          const by = oy + pose.box[1] * scale;
          const bw = pose.box[2] * scale;
          const bh = pose.box[3] * scale;
          drawViewfinderTicks(this.ctx, bx, by, bw, bh, sp.boxColor);
          this.ctx.font = "500 11px 'AlimamaFangYuanTiVF', sans-serif";
          this.ctx.fillStyle = sp.boxColor;
          this.ctx.fillText(sp.boxLabel, bx + 6, Math.max(18, by - 6));
        }
      }

      return needNextTick;
    }

    render(frame, poseSize, preFlipped = false) {
      this._lastFrame = frame;
      this._lastPoseSize = poseSize;
      this._preFlipped = Boolean(preFlipped);
      if (this._rafId) {
        cancelAnimationFrame(this._rafId);
        this._rafId = 0;
      }
      const tick = () => {
        this._rafId = 0;
        const keepGoing = this._drawCurrent(true);
        if (keepGoing && !document.hidden) {
          this._rafId = requestAnimationFrame(tick);
        }
      };
      tick();
    }
  }

  window.CabinStageRenderer = CabinStageRenderer;
})();
