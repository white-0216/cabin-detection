/*
 * 左侧光学实景视口轻量辅助渲染（web/js/stage.js）
 * 默认保持纯净无遮挡原片观感（仅绘制极克制的四角光学取景刻度），
 * 可选开启「原片参考框」在研发比对时查看原始检测框位置。
 */
(function () {
  "use strict";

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

  class CabinStageRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.showRefBoxes = false;
      this.flip = false;
    }

    setOptions(opts) {
      if (opts.showRefBoxes !== undefined) this.showRefBoxes = Boolean(opts.showRefBoxes);
      if (opts.flip !== undefined) this.flip = Boolean(opts.flip);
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

    render(frame, poseSize) {
      const rect = this.clear();
      if (!frame || rect.width < 10 || rect.height < 10) return;

      const srcW = (poseSize && poseSize[0]) || (frame.pose_size && frame.pose_size[0]) || 1280;
      const srcH = (poseSize && poseSize[1]) || (frame.pose_size && frame.pose_size[1]) || 720;
      const scale = Math.min(rect.width / srcW, rect.height / srcH);
      const rw = srcW * scale;
      const rh = srcH * scale;
      const ox = (rect.width - rw) * 0.5;
      const oy = (rect.height - rh) * 0.5;

      // 极简光学视口四角取景微标（完全不遮挡人脸与动作）
      drawViewfinderTicks(this.ctx, ox + 10, oy + 10, rw - 20, rh - 20, "rgba(229, 184, 105, 0.34)");

      if (!this.showRefBoxes) return;

      const fp = frame.front_pose || {};
      const specs = [
        { label: "主驾定位框", key: this.flip ? "codriver" : "driver", color: "rgba(78, 227, 212, 0.72)" },
        { label: "副驾定位框", key: this.flip ? "driver" : "codriver", color: "rgba(255, 183, 84, 0.72)" }
      ];

      for (const sp of specs) {
        const pose = fp[sp.key];
        if (!pose || !pose.box) continue;
        const bx = ox + pose.box[0] * scale;
        const by = oy + pose.box[1] * scale;
        const bw = pose.box[2] * scale;
        const bh = pose.box[3] * scale;
        drawViewfinderTicks(this.ctx, bx, by, bw, bh, sp.color);
        this.ctx.font = "500 11px 'AlimamaFangYuanTiVF', sans-serif";
        this.ctx.fillStyle = sp.color;
        this.ctx.fillText(sp.label, bx + 6, Math.max(18, by - 6));
      }
    }
  }

  window.CabinStageRenderer = CabinStageRenderer;
})();
