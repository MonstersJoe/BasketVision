(function () {
  "use strict";

  const state = {
    matches: [],
    activeClipId: "",
    activeMatch: null,
    activePlayers: [],
    runtimePresets: {},
    recommendedModels: [],
    presetCatalog: [],
    modelConfig: {
      runtime: "ollama",
      model: "qwen3:4b",
      base_url: "http://127.0.0.1:11434/v1",
      temperature: 0.2,
      max_tool_steps: 5,
      backend_status: "deferred_ui_preview",
      inference_enabled: false
    },
    desktop: null,
    lastDesktopClip: "",
    lastAckId: "",
    lightboxMeta: null,
    pollTimer: null,
    exportingClip: false,
    batchExporting: false,
    analyzingContext: false,
    activeBookmarks: [],
    activeTab: "overview",
    lbTeamFilter: "ALL",
    studioSummary: null,
    studioPossessions: [],
    studioLoading: false,
    studioError: "",
    feedCount: 0
  };

  // Strict HTML escaping for XSS safety everywhere
  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeLocalUrl(url, prefix) {
    if (typeof url !== "string") return "";
    if (!url.startsWith(prefix)) return "";
    if (url.includes("..") || url.includes("\\")) return "";
    return url;
  }

  function fmtNum(v, digits) {
    if (typeof v !== "number" || !Number.isFinite(v)) return "—";
    return v.toFixed(digits);
  }

  function fmtPct(v) {
    if (typeof v !== "number" || !Number.isFinite(v)) return "—";
    return v.toFixed(1) + "%";
  }

  function fmtTime(frameIdx, fps) {
    if (typeof frameIdx !== "number" || typeof fps !== "number" || fps <= 0 || frameIdx < 0) return "00:00";
    const totalSec = Math.max(0, Math.round(frameIdx / fps));
    const h = Math.floor(totalSec / 3600);
    const m = Math.floor((totalSec % 3600) / 60);
    const s = totalSec % 60;
    const pad = (n) => (n < 10 ? "0" + n : String(n));
    return h > 0 ? h + ":" + pad(m) + ":" + pad(s) : pad(m) + ":" + pad(s);
  }

  function nowClock() {
    const d = new Date();
    return d.toTimeString().slice(0, 8);
  }

  function toast(message, level) {
    const box = document.getElementById("toastContainer");
    const el = document.createElement("div");
    el.className = "toast " + (level === "good" ? "toast-good" : level === "warn" ? "toast-warn" : level === "danger" ? "toast-danger" : "");
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, 3600);
  }

  function updateLatencyPill(msNum, cacheHdr, url) {
    if (typeof url === "string" && url.includes("/api/desktop/state")) return;
    const el = document.getElementById("latencyPill");
    if (!el || !Number.isFinite(msNum)) return;
    const tag = cacheHdr ? (" · " + cacheHdr) : "";
    el.textContent = "⚡ " + (msNum < 10 ? msNum.toFixed(1) : msNum.toFixed(0)) + " ms" + tag;
    el.className = "pill latency-pill mono" + (cacheHdr === "HIT" ? " hit" : "");
  }

  async function apiJson(url, options) {
    const opts = Object.assign({ headers: {} }, options || {});
    if (opts.body !== undefined && typeof opts.body !== "string") {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const t0 = performance.now();
    const resp = await fetch(url, opts);
    const srvMsRaw = resp.headers.get("X-Response-Time-Ms");
    const srvMs = srvMsRaw !== null ? parseFloat(srvMsRaw) : NaN;
    const elapsedMs = Number.isFinite(srvMs) ? srvMs : (performance.now() - t0);
    updateLatencyPill(elapsedMs, resp.headers.get("X-Cache") || "", url);
    let data = null;
    try {
      data = await resp.json();
    } catch (_) {
      data = { ok: false, error: "HTTP " + resp.status };
    }
    if (!resp.ok || (data && data.ok === false)) {
      const msg = (data && data.error) ? data.error : ("Request failed (HTTP " + resp.status + ")");
      const err = new Error(msg);
      err.status = resp.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  // Safe inline Markdown formatting (escapes raw text FIRST!)
  function renderInlineMd(rawText) {
    let s = esc(rawText);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return s;
  }

  // Safe block Markdown renderer (headings, lists, tables, blockquotes, paragraphs)
  function renderSafeMarkdown(mdText) {
    if (!mdText) return "";
    const lines = String(mdText).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) { i++; continue; }

      // Fenced code block (``` ... ```)
      if (trimmed.startsWith("```")) {
        i++;
        const codeLines = [];
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < lines.length && lines[i].trim().startsWith("```")) i++;
        out.push('<pre class="json-pre">' + esc(codeLines.join("\n")) + "</pre>");
        continue;
      }

      // Markdown pipe table
      if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const parseRow = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(trimmed);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
          rows.push(parseRow(lines[i]));
          i++;
        }
        const toolbar = buildTableToolbarHtml("", rows.length);
        let html = '<div class="table-wrap">' + toolbar + '<table class="data-table"><thead><tr>';
        headers.forEach((h, idx) => {
          html += '<th class="sortable-th" data-col-idx="' + idx + '" title="点击排序">' + renderInlineMd(h) + '<span class="sort-ind"></span></th>';
        });
        html += "</tr></thead><tbody>";
        for (const row of rows) {
          html += "<tr>";
          for (let c = 0; c < headers.length; c++) {
            const cell = row[c] !== undefined ? row[c] : "";
            const isNum = parseSortableNum(cell) !== null;
            html += '<td class="' + (isNum ? "num-cell" : "") + '">' + renderInlineMd(cell) + "</td>";
          }
          html += "</tr>";
        }
        html += "</tbody></table></div>";
        out.push(html);
        continue;
      }

      if (/^---+$/.test(trimmed)) {
        out.push("<hr>");
        i++;
        continue;
      }
      if (trimmed.startsWith("#### ")) {
        out.push("<h4>" + renderInlineMd(trimmed.slice(5)) + "</h4>");
        i++;
        continue;
      }
      if (trimmed.startsWith("### ")) {
        out.push("<h3>" + renderInlineMd(trimmed.slice(4)) + "</h3>");
        i++;
        continue;
      }
      if (trimmed.startsWith("## ") || trimmed.startsWith("# ")) {
        const txt = trimmed.replace(/^#+\s+/, "");
        out.push("<h2>" + renderInlineMd(txt) + "</h2>");
        i++;
        continue;
      }
      if (trimmed.startsWith("> ")) {
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith("> ")) {
          qLines.push(renderInlineMd(lines[i].trim().slice(2)));
          i++;
        }
        out.push("<blockquote>" + qLines.join("<br>") + "</blockquote>");
        continue;
      }
      if (/^[-*]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items.push("<li>" + renderInlineMd(lines[i].trim().replace(/^[-*]\s+/, "")) + "</li>");
          i++;
        }
        out.push("<ul>" + items.join("") + "</ul>");
        continue;
      }

      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !/^(```|#{1,4}\s+|[-*]\s+|>\s+|---+$)/.test(lines[i].trim())
      ) {
        if (lines[i].trim().includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
          break;
        }
        pLines.push(renderInlineMd(lines[i].trim()));
        i++;
      }
      out.push("<p>" + pLines.join("<br>") + "</p>");
    }
    return out.join("\n");
  }

  // Pure Built-In Offline SVG Charts (100% XSS-safe, zero CDN)
  function safeHexColor(val, fallback) {
    return (typeof val === "string" && /^#[0-9A-Fa-f]{6}$/.test(val.trim())) ? val.trim() : fallback;
  }

  function safeCoord(val, fallback) {
    const n = Number(val);
    return Number.isFinite(n) ? n.toFixed(1) : String(fallback !== undefined ? fallback : 0);
  }

  function truncLbl(str, maxLen) {
    const s = String(str || "");
    return s.length > maxLen ? (s.slice(0, Math.max(1, maxLen - 1)) + "…") : s;
  }

  function renderTeamCompareSvg(chart) {
    const metrics = Array.isArray(chart.metrics) ? chart.metrics : [];
    if (metrics.length === 0) return "";
    const colA = safeHexColor(chart.seriesA && chart.seriesA.color, "#4C7FE8");
    const colB = safeHexColor(chart.seriesB && chart.seriesB.color, "#F2713D");
    const lblA = (chart.seriesA && chart.seriesA.label) || "Team A";
    const lblB = (chart.seriesB && chart.seriesB.label) || "Team B";
    const W = 680, rowH = 38, padL = 96, padR = 78, padT = 8, barH = 12;
    const barMax = W - padL - padR;
    const H = padT + metrics.length * rowH + 8;
    let body = "";
    metrics.forEach((m, idx) => {
      const y = padT + idx * rowH;
      const va = Number.isFinite(Number(m.a)) ? Number(m.a) : 0;
      const vb = Number.isFinite(Number(m.b)) ? Number(m.b) : 0;
      const unit = m.unit || "";
      const scale = Math.max(va, vb, Number(m.scaleMax) || 0, 0.1);
      const wa = Math.max(2, Math.min(barMax, (Math.max(0, va) / scale) * barMax));
      const wb = Math.max(2, Math.min(barMax, (Math.max(0, vb) / scale) * barMax));
      const fmtV = (v) => v.toFixed(unit === "%" ? 1 : 2) + (unit ? " " + unit : "");
      const tip = (m.label || m.key) + ": " + lblA + " " + fmtV(va) + " vs " + lblB + " " + fmtV(vb);
      body +=
        '<g><title>' + esc(tip) + "</title>" +
        '<text x="' + safeCoord(padL - 8) + '" y="' + safeCoord(y + 18) + '" text-anchor="end" fill="#B6BEC9" font-size="11" font-weight="600">' + esc(truncLbl(m.label || m.key, 13)) + "</text>" +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 2) + '" width="' + safeCoord(barMax) + '" height="' + safeCoord(barH) + '" rx="3" fill="#131924"/>' +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 2) + '" width="' + safeCoord(wa) + '" height="' + safeCoord(barH) + '" rx="3" fill="' + colA + '"/>' +
        '<text x="' + safeCoord(padL + wa + 6) + '" y="' + safeCoord(y + 12) + '" fill="#CFE0FF" font-size="10" class="mono">' + esc(fmtV(va)) + "</text>" +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 17) + '" width="' + safeCoord(barMax) + '" height="' + safeCoord(barH) + '" rx="3" fill="#131924"/>' +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 17) + '" width="' + safeCoord(wb) + '" height="' + safeCoord(barH) + '" rx="3" fill="' + colB + '"/>' +
        '<text x="' + safeCoord(padL + wb + 6) + '" y="' + safeCoord(y + 27) + '" fill="#FFC5AB" font-size="10" class="mono">' + esc(fmtV(vb)) + "</text>" +
        "</g>";
    });
    const legend =
      '<div class="chart-legend">' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:' + colA + '"></span>' + esc(lblA) + "</span>" +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:' + colB + '"></span>' + esc(lblB) + "</span>" +
      "</div>";
    return (
      '<div class="chart-card">' +
        '<div class="chart-head"><span class="chart-title">' + esc(chart.title || "Team Comparison") + "</span>" + legend + "</div>" +
        '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(chart.title || "Team Comparison") + '">' + body + "</svg>" +
      "</div>"
    );
  }

  function renderPlayerZoneSvg(chart) {
    const players = Array.isArray(chart.players) ? chart.players.slice(0, 8) : [];
    if (players.length === 0) return "";
    const W = 720, rowH = 28, padT = 22, nameW = 148, distW = 210, gap = 58, zoneW = 240;
    const distX = nameW + 6, zoneX = distX + distW + gap;
    const H = padT + players.length * rowH + 8;
    const maxDist = Math.max(10, ...players.map((p) => Number(p.distanceM) || 0));
    let body =
      '<text x="' + safeCoord(distX) + '" y="13" fill="#878B94" font-size="10" font-weight="700">DISTANCE (m)</text>' +
      '<text x="' + safeCoord(zoneX) + '" y="13" fill="#878B94" font-size="10" font-weight="700">COURT ZONES (Paint / 3PT / Corner)</text>';
    players.forEach((p, idx) => {
      const y = padT + idx * rowH;
      const dist = Math.max(0, Number(p.distanceM) || 0);
      const dw = Math.max(2, (dist / maxDist) * distW);
      const tCol = p.team === "A" ? "#4C7FE8" : p.team === "B" ? "#F2713D" : "#6E7781";
      const paint = Math.max(0, Number(p.paintPct) || 0);
      const three = Math.max(0, Number(p.threePct) || 0);
      const corner = Math.max(0, Math.min(three, Number(p.cornerPct) || 0));
      const arc3 = Math.max(0, three - corner);
      const rawSum = paint + arc3 + corner;
      const norm = rawSum > 100 ? (100 / rawSum) : 1;
      const wp = (paint * norm / 100) * zoneW;
      const wa = (arc3 * norm / 100) * zoneW;
      const wc = (corner * norm / 100) * zoneW;
      const wo = Math.max(0, zoneW - wp - wa - wc);
      const tip = (p.label || "") + " — Dist " + dist.toFixed(1) + " m | Paint " + paint.toFixed(1) + "% | 3PT " + three.toFixed(1) + "% (Corner " + corner.toFixed(1) + "%)";
      body +=
        '<g><title>' + esc(tip) + "</title>" +
        '<text x="' + safeCoord(nameW) + '" y="' + safeCoord(y + 15) + '" text-anchor="end" fill="#ECEEF0" font-size="11">' + esc(truncLbl(p.label, 21)) + "</text>" +
        '<rect x="' + safeCoord(distX) + '" y="' + safeCoord(y + 4) + '" width="' + safeCoord(distW) + '" height="14" rx="3" fill="#131924"/>' +
        '<rect x="' + safeCoord(distX) + '" y="' + safeCoord(y + 4) + '" width="' + safeCoord(dw) + '" height="14" rx="3" fill="' + tCol + '"/>' +
        '<text x="' + safeCoord(distX + dw + 5) + '" y="' + safeCoord(y + 15) + '" fill="#B6BEC9" font-size="10" class="mono">' + esc(dist.toFixed(0) + "m") + "</text>" +
        '<rect x="' + safeCoord(zoneX) + '" y="' + safeCoord(y + 4) + '" width="' + safeCoord(wp) + '" height="14" fill="#F2713D"/>' +
        '<rect x="' + safeCoord(zoneX + wp) + '" y="' + safeCoord(y + 4) + '" width="' + safeCoord(wa) + '" height="14" fill="#4C7FE8"/>' +
        '<rect x="' + safeCoord(zoneX + wp + wa) + '" y="' + safeCoord(y + 4) + '" width="' + safeCoord(wc) + '" height="14" fill="#3FB950"/>' +
        '<rect x="' + safeCoord(zoneX + wp + wa + wc) + '" y="' + safeCoord(y + 4) + '" width="' + safeCoord(wo) + '" height="14" fill="#252E3D"/>' +
        '<text x="' + safeCoord(zoneX + zoneW + 6) + '" y="' + safeCoord(y + 15) + '" fill="#878B94" font-size="9.5" class="mono">' + esc(paint.toFixed(0) + "/" + three.toFixed(0) + "%") + "</text>" +
        "</g>";
    });
    const legend =
      '<div class="chart-legend">' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#F2713D"></span>Paint</span>' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#4C7FE8"></span>Arc 3PT</span>' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#3FB950"></span>Corner 3</span>' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#252E3D"></span>Mid/Other</span>' +
      "</div>";
    return (
      '<div class="chart-card">' +
        '<div class="chart-head"><span class="chart-title">' + esc(chart.title || "Player Workload & Zones") + "</span>" + legend + "</div>" +
        '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(chart.title || "Player Workload") + '">' + body + "</svg>" +
      "</div>"
    );
  }

  function renderOnOffDivergingSvg(chart) {
    const metrics = Array.isArray(chart.metrics) ? chart.metrics : [];
    if (metrics.length === 0) return "";
    const W = 680, rowH = 30, padL = 104, padR = 24, padT = 18;
    const plotW = W - padL - padR;
    const midX = padL + plotW / 2;
    const halfW = Math.max(60, plotW / 2 - 68);
    const H = padT + metrics.length * rowH + 10;
    let body =
      '<line x1="' + safeCoord(midX) + '" y1="' + safeCoord(padT - 4) + '" x2="' + safeCoord(midX) + '" y2="' + safeCoord(H - 6) + '" stroke="#3B465A" stroke-width="1.2" stroke-dasharray="3 3"/>' +
      '<text x="' + safeCoord(midX) + '" y="12" text-anchor="middle" fill="#878B94" font-size="10" class="mono">0 (ON - OFF)</text>';
    metrics.forEach((m, idx) => {
      const y = padT + idx * rowH;
      const d = (m.delta === null || m.delta === undefined) ? null : Number(m.delta);
      const unit = m.unit || "";
      const onStr = Number.isFinite(Number(m.on)) ? Number(m.on).toFixed(unit === "%" ? 1 : 2) : "—";
      const offStr = Number.isFinite(Number(m.off)) ? Number(m.off).toFixed(unit === "%" ? 1 : 2) : "—";
      if (d === null || !Number.isFinite(d)) {
        const tip = (m.label || m.key) + ": ON " + onStr + " / OFF " + offStr + " (Delta N/A)";
        body +=
          '<g><title>' + esc(tip) + "</title>" +
          '<text x="' + safeCoord(padL - 8) + '" y="' + safeCoord(y + 17) + '" text-anchor="end" fill="#B6BEC9" font-size="11">' + esc(truncLbl(m.label || m.key, 13)) + "</text>" +
          '<text x="' + safeCoord(midX + 8) + '" y="' + safeCoord(y + 17) + '" fill="#878B94" font-size="10" class="mono">N/A (single split)</text></g>';
        return;
      }
      const scale = Math.max(Math.abs(d), Number(m.scaleMax) || 1, 0.1);
      const bw = Math.max(3, Math.min(halfW, (Math.abs(d) / scale) * halfW));
      const pos = d >= 0;
      const bx = pos ? midX : (midX - bw);
      const col = pos ? "#3FB950" : "#F85149";
      const dTxt = (pos && d > 0 ? "+" : "") + d.toFixed(unit === "%" ? 1 : 2) + (unit ? " " + unit : "");
      const tx = pos ? (midX + bw + 6) : (midX - bw - 6);
      const anchor = pos ? "start" : "end";
      const tip = (m.label || m.key) + ": ON " + onStr + unit + " vs OFF " + offStr + unit + " (Delta " + dTxt + ")";
      body +=
        '<g><title>' + esc(tip) + "</title>" +
        '<text x="' + safeCoord(padL - 8) + '" y="' + safeCoord(y + 17) + '" text-anchor="end" fill="#B6BEC9" font-size="11" font-weight="600">' + esc(truncLbl(m.label || m.key, 13)) + "</text>" +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 5) + '" width="' + safeCoord(plotW) + '" height="16" rx="3" fill="#131924"/>' +
        '<rect x="' + safeCoord(bx) + '" y="' + safeCoord(y + 5) + '" width="' + safeCoord(bw) + '" height="16" rx="3" fill="' + col + '"/>' +
        '<text x="' + safeCoord(tx) + '" y="' + safeCoord(y + 17) + '" text-anchor="' + anchor + '" fill="' + (pos ? "#7EE787" : "#FF7B72") + '" font-size="10" class="mono">' + esc(dTxt) + "</text>" +
        "</g>";
    });
    const legend =
      '<div class="chart-legend">' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#3FB950"></span>ON 提升 (+)</span>' +
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#F85149"></span>ON 下降 (-)</span>' +
      "</div>";
    return (
      '<div class="chart-card">' +
        '<div class="chart-head"><span class="chart-title">' + esc(chart.title || "On/Off Delta") + "</span>" + legend + "</div>" +
        '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(chart.title || "On/Off Delta") + '">' + body + "</svg>" +
      "</div>"
    );
  }

  function renderCrossMatchSvg(chart) {
    const items = Array.isArray(chart.items) ? chart.items.slice(0, 16) : [];
    if (items.length === 0) return "";
    const unit = chart.unit || "";
    const W = 680, rowH = 26, padL = 178, padR = 72, padT = 16;
    const barMax = W - padL - padR;
    const H = padT + items.length * rowH + 10;
    const maxVal = Math.max(0.1, ...items.map((it) => Math.max(0, Number(it.value) || 0)));
    let body = "";
    items.forEach((it, idx) => {
      const y = padT + idx * rowH;
      const v = Math.max(0, Number(it.value) || 0);
      const bw = Math.max(2, (v / maxVal) * barMax);
      const col = it.team === "B" ? "#F2713D" : "#4C7FE8";
      const valStr = v.toFixed(unit === "%" ? 1 : 2) + (unit ? " " + unit : "");
      const tip = (it.label || it.clipId || "") + " — " + (chart.metric || "") + ": " + valStr;
      body +=
        '<g><title>' + esc(tip) + "</title>" +
        '<text x="' + safeCoord(padL - 8) + '" y="' + safeCoord(y + 15) + '" text-anchor="end" fill="#ECEEF0" font-size="11">' + esc(truncLbl(it.label || it.clipId, 25)) + "</text>" +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 3) + '" width="' + safeCoord(barMax) + '" height="15" rx="3" fill="#131924"/>' +
        '<rect x="' + safeCoord(padL) + '" y="' + safeCoord(y + 3) + '" width="' + safeCoord(bw) + '" height="15" rx="3" fill="' + col + '"/>' +
        '<text x="' + safeCoord(padL + bw + 6) + '" y="' + safeCoord(y + 14) + '" fill="#B6BEC9" font-size="10" class="mono">' + esc(valStr) + "</text>" +
        "</g>";
    });
    if (typeof chart.mean === "number" && Number.isFinite(chart.mean) && chart.mean >= 0) {
      const mx = padL + Math.min(barMax, (chart.mean / maxVal) * barMax);
      body +=
        '<line x1="' + safeCoord(mx) + '" y1="' + safeCoord(padT - 2) + '" x2="' + safeCoord(mx) + '" y2="' + safeCoord(H - 6) + '" stroke="#E0AE46" stroke-width="1.3" stroke-dasharray="4 3"/>' +
        '<text x="' + safeCoord(mx) + '" y="11" text-anchor="middle" fill="#F2CC60" font-size="9.5" class="mono">Mean ' + esc(chart.mean.toFixed(2) + unit) + "</text>";
    }
    return (
      '<div class="chart-card">' +
        '<div class="chart-head"><span class="chart-title">' + esc(chart.title || "Cross-Match Comparison") + "</span></div>" +
        '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(chart.title || "Cross-Match Comparison") + '">' + body + "</svg>" +
      "</div>"
    );
  }

  function renderChartsSection(charts) {
    if (!Array.isArray(charts) || charts.length === 0) return "";
    const parts = charts.map((ch) => {
      if (!ch || typeof ch !== "object") return "";
      if (ch.type === "team_compare_bars") return renderTeamCompareSvg(ch);
      if (ch.type === "player_zone_bars") return renderPlayerZoneSvg(ch);
      if (ch.type === "on_off_diverging") return renderOnOffDivergingSvg(ch);
      if (ch.type === "cross_match_bars") return renderCrossMatchSvg(ch);
      return "";
    }).filter(Boolean);
    if (parts.length === 0) return "";
    return '<div class="charts-stack">' + parts.join("") + "</div>";
  }

  function parseSortableNum(rawText) {
    if (rawText === null || rawText === undefined) return null;
    const s = String(rawText).trim();
    if (!s || s === "—" || s === "--" || s === "N/A") return null;
    const stripped = s
      .replace(/,/g, "")
      .replace(/\s*(?:m²|m2|m\/s|mps|sec|m|%|s)$/i, "")
      .trim();
    if (!/^[-+]?(?:\d+(?:\.\d+)?|\.\d+)$/.test(stripped)) return null;
    const n = Number(stripped);
    return Number.isFinite(n) ? n : null;
  }

  function buildTableToolbarHtml(captionText, rowCount) {
    const hasFilter = rowCount >= 5;
    if (!captionText && !hasFilter) return "";
    if (!hasFilter) {
      return '<div class="table-caption">' + esc(captionText) + "</div>";
    }
    const cap = captionText ? '<div class="table-caption">' + esc(captionText) + "</div>" : "";
    return (
      '<div class="table-toolbar">' + cap +
        '<div class="table-filter-wrap">' +
          '<input type="search" class="table-filter-input" placeholder="筛选行..." aria-label="Filter table rows">' +
          '<span class="table-row-count mono">' + esc(rowCount) + " / " + esc(rowCount) + "</span>" +
        "</div>" +
      "</div>"
    );
  }

  function sortDataTable(th) {
    const table = th.closest("table.data-table");
    if (!table) return;
    const tbody = table.querySelector("tbody");
    if (!tbody) return;
    const colIdx = parseInt(th.getAttribute("data-col-idx") || "-1", 10);
    if (Number.isNaN(colIdx) || colIdx < 0) return;

    const rows = Array.from(tbody.querySelectorAll("tr"));
    if (rows.length <= 1) return;

    let nonEmpty = 0, numericCnt = 0;
    const keyed = rows.map((tr, origIdx) => {
      const td = tr.children[colIdx];
      const txt = td ? td.textContent.trim() : "";
      const num = parseSortableNum(txt);
      if (txt && txt !== "—" && txt !== "--") {
        nonEmpty++;
        if (num !== null) numericCnt++;
      }
      return { tr, origIdx, txt, num };
    });
    const isNumericCol = nonEmpty > 0 && (numericCnt / nonEmpty) >= 0.6;
    const prevDir = th.getAttribute("data-sort-dir") || "";
    const nextDir = prevDir === "asc" ? "desc" : prevDir === "desc" ? "asc" : (isNumericCol ? "desc" : "asc");

    Array.from(table.querySelectorAll("th.sortable-th")).forEach((other) => {
      other.setAttribute("data-sort-dir", other === th ? nextDir : "");
      const ind = other.querySelector(".sort-ind");
      if (ind) ind.textContent = other === th ? (nextDir === "asc" ? "▲" : "▼") : "";
    });

    const mult = nextDir === "asc" ? 1 : -1;
    keyed.sort((a, b) => {
      if (isNumericCol) {
        if (a.num === null && b.num === null) return a.origIdx - b.origIdx;
        if (a.num === null) return 1;
        if (b.num === null) return -1;
        if (a.num !== b.num) return (a.num - b.num) * mult;
        return a.origIdx - b.origIdx;
      }
      const cmp = a.txt.localeCompare(b.txt, undefined, { numeric: true, sensitivity: "base" });
      return cmp !== 0 ? cmp * mult : (a.origIdx - b.origIdx);
    });
    const frag = document.createDocumentFragment();
    keyed.forEach((k) => frag.appendChild(k.tr));
    tbody.appendChild(frag);
  }

  function filterDataTable(inputEl) {
    const wrap = inputEl.closest(".table-wrap");
    if (!wrap) return;
    const tbody = wrap.querySelector("table.data-table tbody");
    if (!tbody) return;
    const q = inputEl.value.trim().toLowerCase();
    const rows = Array.from(tbody.querySelectorAll("tr"));
    let shown = 0;
    rows.forEach((tr) => {
      const ok = !q || tr.textContent.toLowerCase().includes(q);
      tr.style.display = ok ? "" : "none";
      if (ok) shown++;
    });
    const cnt = wrap.querySelector(".table-row-count");
    if (cnt) cnt.textContent = shown + " / " + rows.length;
  }

  function renderStructuredTables(tables, clipId) {
    if (!Array.isArray(tables) || tables.length === 0) return "";
    return tables.map((tbl) => {
      if (!tbl || !Array.isArray(tbl.columns) || !Array.isArray(tbl.rows)) return "";
      const toolbar = buildTableToolbarHtml(tbl.title || "", tbl.rows.length);
      const cols = tbl.columns;
      let html = '<div class="table-wrap">' + toolbar + '<table class="data-table"><thead><tr>';
      cols.forEach((col, idx) => {
        html += '<th class="sortable-th" data-col-idx="' + idx + '" title="点击排序">' + esc(col) + '<span class="sort-ind"></span></th>';
      });
      html += "</tr></thead><tbody>";
      for (const row of tbl.rows) {
        const isObjRow = row && !Array.isArray(row) && typeof row === "object";
        const cells = Array.isArray(row) ? row : cols.map((c) => (isObjRow && row[c] !== undefined ? row[c] : ""));
        html += "<tr>";
        for (let idx = 0; idx < cols.length; idx++) {
          const val = cells[idx];
          const colName = String(cols[idx] || "").toLowerCase();
          if (
            (colName === "sid" || colName === "selectionid" || colName === "selection_id") &&
            typeof val === "number" &&
            val >= 0
          ) {
            html += '<td><button class="btn btn-sm mono" data-action="select-player" data-sid="' +
              esc(val) + '" data-clip="' + esc(clipId || "") + '">SID ' + esc(val) + "</button></td>";
          } else if (
            isObjRow &&
            colName === "displayname" &&
            typeof row.selectionId === "number" &&
            row.selectionId >= 0
          ) {
            html += '<td><button class="btn btn-sm" data-action="select-player" data-sid="' +
              esc(row.selectionId) + '" data-clip="' + esc(clipId || "") +
              '" title="点击在桌面端选中该球员 · Select in MiniProject.exe">⌖ ' + esc(val) + "</button></td>";
          } else if (
            isObjRow &&
            colName === "offensedisplay" &&
            typeof row.offenseSid === "number" &&
            row.offenseSid >= 0
          ) {
            html += '<td><button class="btn btn-sm" data-action="select-player" data-sid="' +
              esc(row.offenseSid) + '" data-clip="' + esc(clipId || "") +
              '" title="点击在桌面端选中进攻球员">⌖ ' + esc(val) + "</button></td>";
          } else if (
            isObjRow &&
            colName === "defenderdisplay" &&
            typeof row.defenderSid === "number" &&
            row.defenderSid >= 0
          ) {
            html += '<td><button class="btn btn-sm" data-action="select-player" data-sid="' +
              esc(row.defenderSid) + '" data-clip="' + esc(clipId || "") +
              '" title="点击在桌面端选中防守球员">⌖ ' + esc(val) + "</button></td>";
          } else if (typeof val === "number" && Number.isFinite(val)) {
            const disp = Number.isInteger(val) ? String(val) : val.toFixed(2);
            html += '<td class="num-cell">' + esc(disp) + "</td>";
          } else {
            html += "<td>" + esc(val === null || val === undefined ? "—" : val) + "</td>";
          }
        }
        html += "</tr>";
      }
      html += "</tbody></table></div>";
      return html;
    }).join("");
  }

  function renderCitationsSection(citations, fallbackClipId) {
    if (!Array.isArray(citations) || citations.length === 0) return "";
    const chips = citations.map((c) => {
      if (!c) return "";
      const clipId = c.clipId || c.clip_id || fallbackClipId || state.activeClipId;
      const frame = (typeof c.frameIndex === "number") ? c.frameIndex :
                    (typeof c.frame_index === "number") ? c.frame_index :
                    (typeof c.frame === "number") ? c.frame : null;
      if (frame === null || !clipId) return "";
      const label = c.label || c.title || ("Frame #" + frame);
      const timeStr = c.timeStr || c.time_str || "";
      const sid = (typeof c.selectSid === "number") ? c.selectSid :
                  (typeof c.selectionId === "number") ? c.selectionId : "";
      const jerseys = Array.isArray(c.matchupJerseys) ? c.matchupJerseys.join(",") : "";
      const sf = (typeof c.startFrame === "number") ? c.startFrame :
                 (typeof c.start_frame === "number") ? c.start_frame : null;
      const ef = (typeof c.endFrame === "number") ? c.endFrame :
                 (typeof c.end_frame === "number") ? c.end_frame : null;
      const segLbl = c.segLabel || c.seg_label || label;
      const clipBtn = (sf !== null && ef !== null && Number.isFinite(sf) && Number.isFinite(ef) && sf >= 0 && ef >= sf)
        ? ('<button class="btn btn-sm btn-orange" data-action="export-clip" data-clip="' + esc(clipId) +
           '" data-start-frame="' + esc(sf) + '" data-end-frame="' + esc(ef) +
           '" data-label="' + esc(segLbl) + '">🎬 导出回合 MP4</button>')
        : "";
      return (
        '<div class="citation-chip">' +
          '<span class="cit-label">' + esc(label) + "</span>" +
          '<span class="cit-frame mono">#' + esc(frame) + (timeStr ? " · " + esc(timeStr) : "") + "</span>" +
          '<button class="btn btn-sm" data-action="jump-frame" data-clip="' + esc(clipId) +
            '" data-frame="' + esc(frame) + '" data-sid="' + esc(sid) + '">▶ 跳转桌面帧</button>' +
          '<button class="btn btn-sm btn-primary" data-action="render-card" data-clip="' + esc(clipId) +
            '" data-frame="' + esc(frame) + '" data-jerseys="' + esc(jerseys) + '">🖼 渲染 1600×900 证据图</button>' +
          clipBtn +
        "</div>"
      );
    }).filter(Boolean).join("");
    if (!chips) return "";
    return '<div><div class="section-label">帧引用与桌面联动 · Frame Citations</div><div class="citations-grid">' + chips + "</div></div>";
  }

  function renderCardTileHtml(card) {
    if (!card) return "";
    const url = safeLocalUrl(card.url || ("/api/card/" + encodeURIComponent(card.filename || "")), "/api/card/");
    if (!url) return "";
    const clipId = card.clipId || card.clip_id || state.activeClipId;
    const frame = card.frameIndex !== undefined ? card.frameIndex : card.frame_index;
    const timeStr = card.timeStr || card.time_str || "";
    const cap = esc(clipId) + " · Frame #" + esc(frame) + (timeStr ? " (" + esc(timeStr) + ")" : "") +
                " · " + esc(card.width || 1600) + "×" + esc(card.height || 900);
    return (
      '<div class="evidence-card">' +
        '<img src="' + esc(url) + '" alt="Tactical Evidence Card" data-action="open-lightbox" ' +
          'data-src="' + esc(url) + '" data-caption="' + cap + '" data-clip="' + esc(clipId) +
          '" data-frame="' + esc(frame) + '">' +
        '<div class="evidence-card-foot">' +
          '<span class="mono">' + cap + "</span>" +
          '<button class="btn btn-sm" data-action="jump-frame" data-clip="' + esc(clipId) +
            '" data-frame="' + esc(frame) + '">▶ 跳转</button>' +
        "</div>" +
      "</div>"
    );
  }

  function renderClipTileHtml(clip) {
    if (!clip) return "";
    const url = safeLocalUrl(clip.url || ("/api/clip/" + encodeURIComponent(clip.filename || "")), "/api/clip/");
    if (!url) return "";
    const bytes = typeof clip.bytes === "number" ? clip.bytes : 0;
    const sizeTxt = bytes >= 1048576 ? ((bytes / 1048576).toFixed(2) + " MB") : bytes > 0 ? ((bytes / 1024).toFixed(1) + " KB") : "";
    const cap = esc(clip.label || "seg") + " · f=" + esc(clip.startFrame) + ".." + esc(clip.endFrame) +
                (typeof clip.durationSec === "number" ? " (" + clip.durationSec.toFixed(1) + "s)" : "") +
                (sizeTxt ? " · " + sizeTxt : "") +
                (clip.cached ? " · cached" : (clip.encoder ? " · " + esc(clip.encoder) : ""));
    return (
      '<div class="clip-card" data-clip-url="' + esc(url) + '">' +
        '<video controls preload="metadata" src="' + esc(url) + '"></video>' +
        '<div class="clip-card-foot">' +
          '<span class="mono">' + cap + "</span>" +
          '<a class="btn btn-sm" href="' + esc(url) + '?download=1" download="' + esc(clip.filename || "clip.mp4") + '">⬇ 下载 MP4</a>' +
        "</div>" +
      "</div>"
    );
  }

  function renderExportsSection(exportsList) {
    if (!Array.isArray(exportsList) || exportsList.length === 0) return "";
    const items = exportsList.map((ex) => {
      if (!ex) return "";
      const url = safeLocalUrl(ex.url || ("/api/export/" + encodeURIComponent(ex.filename || "")), "/api/export/");
      if (!url) return "";
      if (ex.isHtmlReport || (typeof ex.filename === "string" && ex.filename.toLowerCase().endsWith(".html"))) {
        return (
          '<a class="btn btn-primary btn-sm" href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">🔗 在新标签页打开报告</a>' +
          '<a class="export-chip mono" href="' + esc(url) + '?download=1" download="' + esc(ex.filename || "report.html") + '">⬇ 下载 .html 文件</a>'
        );
      }
      const label = (ex.filename || "download") + (ex.rowCount !== undefined ? " (" + ex.rowCount + " rows)" : "");
      return '<a class="export-chip mono" href="' + esc(url) + '" download="' + esc(ex.filename || "") + '">⬇ ' + esc(label) + "</a>";
    }).filter(Boolean).join("");
    if (!items) return "";
    return '<div><div class="section-label">导出文件 · Exported Files</div><div class="exports-row">' + items + "</div></div>";
  }

  function appendFeedEntry(opts) {
    const feed = document.getElementById("feed");
    const welcome = document.getElementById("welcomeCard");
    if (welcome) welcome.style.display = "none";
    state.feedCount += 1;
    const fcEl = document.getElementById("feedCountBadge");
    if (fcEl) fcEl.textContent = String(state.feedCount);
    switchStudioTab("feed");

    const article = document.createElement("article");
    article.className = "entry" + (opts.kind === "user" ? " entry-user" : "") +
                        (opts.mode === "ui_preview_deferred" ? " entry-preview" : "");

    if (opts.kind === "user") {
      article.innerHTML =
        '<div class="entry-header">' +
          '<div class="entry-meta"><span class="pill pill-team-a">User Query</span>' +
            (opts.clipId ? '<span class="pill pill-muted mono">' + esc(opts.clipId) + "</span>" : "") +
          "</div>" +
          '<span class="entry-time mono">' + esc(nowClock()) + "</span>" +
        "</div>" +
        '<div class="md-body">' + renderInlineMd(opts.text || "") + "</div>";
      feed.appendChild(article);
      feed.scrollTop = feed.scrollHeight;
      return article;
    }

    const modeBadge = opts.mode === "ui_preview_deferred"
      ? '<span class="pill pill-warn">UI Preview · Deferred LLM</span>'
      : '<span class="pill pill-good">Deterministic SQLite</span>';
    const titlePill = opts.title ? '<span class="pill pill-accent">' + esc(opts.title) + "</span>" : "";
    const clipPill = opts.clipId ? '<span class="pill pill-muted mono">' + esc(opts.clipId) + "</span>" : "";

    let qualityHtml = "";
    if (opts.quality && typeof opts.quality === "object") {
      const q = opts.quality;
      const tr = typeof q.trustedPct === "number" ? q.trustedPct : null;
      const bc = typeof q.resolvedBallCovPct === "number" ? q.resolvedBallCovPct : null;
      if (tr !== null && tr < 75) {
        qualityHtml = '<div class="deferred-banner" style="margin:0;">⚠ 数据可信度提示：本场标定可信帧 ' +
          esc(fmtPct(tr)) + (bc !== null ? " · 球轨迹覆盖率 " + esc(fmtPct(bc)) : "") + "</div>";
      }
    }

    const mdHtml = opts.markdown ? '<div class="md-body">' + renderSafeMarkdown(opts.markdown) + "</div>" : "";
    const chartsHtml = renderChartsSection(opts.charts);
    const tablesHtml = renderStructuredTables(opts.tables, opts.clipId);
    const exportsHtml = renderExportsSection(opts.exports);
    const citationsHtml = renderCitationsSection(opts.citations, opts.clipId);
    let recPresetsHtml = "";
    if (Array.isArray(opts.recommendedPresets) && opts.recommendedPresets.length > 0) {
      const recBtns = opts.recommendedPresets.map((rp) => {
        const pid = typeof rp === "string" ? rp : (rp && (rp.id || rp.preset_id)) || "";
        const cat = state.presetCatalog.find((item) => item && item.id === pid);
        const lbl = typeof rp === "string"
          ? (cat ? ((cat.title_zh || cat.title) + " · " + pid) : pid)
          : (rp && (rp.label || rp.title || rp.id || rp.preset_id)) || pid;
        if (!pid) return "";
        return '<button class="btn btn-sm btn-primary" data-preset="' + esc(pid) + '">▶ ' + esc(lbl) + "</button>";
      }).filter(Boolean).join("");
      if (recBtns) {
        recPresetsHtml = '<div><div class="section-label">推荐立即执行的确定性报告 · Recommended Deterministic Presets</div><div class="starter-row">' + recBtns + "</div></div>";
      }
    }
    const cardsHtml = (Array.isArray(opts.cards) && opts.cards.length > 0)
      ? opts.cards.map(renderCardTileHtml).join("")
      : "";
    const clipsHtml = (Array.isArray(opts.clips) && opts.clips.length > 0)
      ? opts.clips.map(renderClipTileHtml).join("")
      : "";
    const summaryBadgesHtml = (Array.isArray(opts.summaryBadges) && opts.summaryBadges.length > 0)
      ? '<div class="report-badges">' + opts.summaryBadges.map((b) => '<span class="pill ' + esc(b.cls || "pill-muted") + ' mono">' + esc(b.text) + "</span>").join("") + "</div>"
      : "";

    const auditPayload = {
      mode: opts.mode || "deterministic_preset",
      clip_id: opts.clipId || null,
      compact_snapshot_bytes: opts.compactSnapshotBytes !== undefined ? opts.compactSnapshotBytes : undefined,
      planned_tools: opts.plannedTools || undefined,
      tool_trace: opts.toolTrace || [],
      quality: opts.quality || undefined
    };
    const traceCount = Array.isArray(opts.toolTrace) ? opts.toolTrace.length :
                       Array.isArray(opts.plannedTools) ? opts.plannedTools.length : 0;
    const snapText = typeof opts.compactSnapshotBytes === "number"
      ? (" · Snapshot " + opts.compactSnapshotBytes + " B")
      : "";

    article.innerHTML =
      '<div class="entry-header">' +
        '<div class="entry-meta">' + modeBadge + titlePill + clipPill + "</div>" +
        '<span class="entry-time mono">' + esc(nowClock()) + "</span>" +
      "</div>" +
      qualityHtml +
      summaryBadgesHtml +
      mdHtml +
      chartsHtml +
      tablesHtml +
      recPresetsHtml +
      exportsHtml +
      citationsHtml +
      '<div class="clips-wrap" style="' + (clipsHtml ? "" : "display:none;") + '">' +
        '<div class="section-label">回合视频切片 · Possession MP4 Clips</div>' +
        '<div class="clips-gallery">' + clipsHtml + "</div>" +
      "</div>" +
      '<div class="cards-wrap" style="' + (cardsHtml ? "" : "display:none;") + '">' +
        '<div class="section-label">1600×900 战术证据图 · Evidence Cards</div>' +
        '<div class="cards-gallery">' + cardsHtml + "</div>" +
      "</div>" +
      '<details class="audit-drawer">' +
        '<summary>🔍 Tool Calls &amp; Grounded JSON (Audit · ' + esc(traceCount) + ' calls' + esc(snapText) + ')</summary>' +
        '<pre class="json-pre">' + esc(JSON.stringify(auditPayload, null, 2)) + "</pre>" +
      "</details>";

    feed.appendChild(article);
    feed.scrollTop = feed.scrollHeight;
    return article;
  }

  function updateHeaderFromMatch(matchObj) {
    const titleEl = document.getElementById("headerMatchTitle");
    const subEl = document.getElementById("headerMatchSub");
    const bTrusted = document.getElementById("badgeTrusted");
    const bBall = document.getElementById("badgeBallCov");
    const bFrames = document.getElementById("badgeFrames");
    const chatClip = document.getElementById("chatClipHint");

    if (!matchObj) {
      titleEl.textContent = "BasketVision Companion Stats";
      subEl.textContent = "未选择比赛";
      bTrusted.className = "pill pill-muted mono";
      bTrusted.textContent = "Trusted: —";
      bBall.className = "pill pill-muted mono";
      bBall.textContent = "Ball Cov: —";
      bFrames.textContent = "Frames: —";
      chatClip.textContent = "Clip: —";
      return;
    }

    const teamA = matchObj.teamA || "A";
    const teamB = matchObj.teamB || "B";
    const clipIdStr = String(matchObj.clipId || "");
    let titleLabel = String(matchObj.title || "").trim();
    const dupPrefixRe = new RegExp("^" + teamA.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\s+vs\\.?\\s+" + teamB.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\s*[:·\\-–—]?\\s*", "i");
    titleLabel = titleLabel.replace(dupPrefixRe, "").trim();
    const parenMatch = titleLabel.match(/^\(([^)]+)\)$/);
    if (parenMatch && clipIdStr && clipIdStr.toLowerCase().startsWith(parenMatch[1].toLowerCase())) {
      titleLabel = clipIdStr;
    } else if (!titleLabel) {
      titleLabel = clipIdStr;
    }
    titleEl.innerHTML =
      '<span class="pill pill-team-a mono">' + esc(teamA) + "</span>" +
      '<span style="color:var(--muted);font-weight:600;font-size:12px;">vs</span>' +
      '<span class="pill pill-team-b mono">' + esc(teamB) + "</span>" +
      (titleLabel ? '<span class="mono" style="margin-left:4px;font-size:13.5px;color:var(--text);">' + esc(titleLabel) + "</span>" : "");
    subEl.textContent =
      (matchObj.clipId || "") +
      (matchObj.gameDate ? " · " + matchObj.gameDate : "") +
      (matchObj.durationSec ? " · " + fmtNum(matchObj.durationSec, 1) + "s" : "") +
      (matchObj.fps ? " @ " + fmtNum(matchObj.fps, 2) + " fps" : "");
    chatClip.textContent = "Clip: " + (matchObj.clipId || "—");

    const trusted = matchObj.trustedPct;
    const ballCov = matchObj.resolvedBallCovPct;
    const frames = matchObj.totalFrames;

    if (typeof trusted === "number" && Number.isFinite(trusted)) {
      bTrusted.className = "pill mono " + (trusted >= 85 ? "pill-good" : trusted >= 65 ? "pill-warn" : "pill-danger");
      bTrusted.textContent = "Trusted: " + fmtPct(trusted);
    } else {
      bTrusted.className = "pill pill-muted mono";
      bTrusted.textContent = "Trusted: —";
    }
    if (typeof ballCov === "number" && Number.isFinite(ballCov)) {
      bBall.className = "pill mono " + (ballCov >= 80 ? "pill-good" : ballCov >= 55 ? "pill-warn" : "pill-danger");
      bBall.textContent = "Ball Cov: " + fmtPct(ballCov);
    } else {
      bBall.className = "pill pill-muted mono";
      bBall.textContent = "Ball Cov: —";
    }
    bFrames.textContent = "Frames: " + (typeof frames === "number" ? frames.toLocaleString() : "—");
  }

  function updateFreshnessBar(matchObj) {
    const bar = document.getElementById("matchFreshnessBar");
    if (!matchObj) {
      bar.innerHTML = '<span class="pill pill-muted">No cached matches</span>';
      return;
    }
    let badge = '<span class="pill pill-muted">未导出 · Not Exported</span>';
    if (matchObj.hasStatsIndex || matchObj.ingestedInDb) {
      badge = matchObj.statsStale
        ? '<span class="pill pill-warn">需刷新 · Stale Index</span>'
        : '<span class="pill pill-good">已索引 · Fresh Index</span>';
    }
    const extra = [];
    if (matchObj.teamA && matchObj.teamB) {
      extra.push('<span class="pill pill-team-a mono">' + esc(matchObj.teamA) + "</span>");
      extra.push('<span class="pill pill-team-b mono">' + esc(matchObj.teamB) + "</span>");
    }
    if (matchObj.exportedAtUtc) {
      extra.push('<span class="pill pill-muted mono" title="' + esc(matchObj.exportedAtUtc) + '">' +
        esc(String(matchObj.exportedAtUtc).slice(0, 19).replace("T", " ")) + "Z</span>");
    }
    bar.innerHTML = badge + extra.join("");
  }

  async function loadPlayersForActiveMatch() {
    const sel = document.getElementById("onOffPlayerSelect");
    const countEl = document.getElementById("playerCountHint");
    state.activePlayers = [];
    if (!state.activeClipId || !state.activeMatch || !(state.activeMatch.hasStatsIndex || state.activeMatch.ingestedInDb)) {
      sel.innerHTML = '<option value="">请先导出统计索引 · Export stats first</option>';
      countEl.textContent = "0 players";
      return;
    }
    const targetClip = state.activeClipId;
    try {
      const resp = await apiJson("/api/tool", {
        method: "POST",
        body: {
          name: "query_player_stats",
          arguments: { clip_id: targetClip, sort_by: "distanceM", limit: 40 }
        }
      });
      if (targetClip !== state.activeClipId) return;
      const players = (resp.result && Array.isArray(resp.result.players)) ? resp.result.players : [];
      state.activePlayers = players;
      countEl.textContent = players.length + " players";
      if (players.length === 0) {
        sel.innerHTML = '<option value="">无可用球员数据</option>';
        return;
      }
      sel.innerHTML = players.map((p) => {
        const jersey = p.jersey ? "#" + p.jersey : "SID " + p.selectionId;
        const name = p.playerName || p.name || "";
        const team = p.teamCode || p.team || "";
        const val = "sid:" + String(p.selectionId);
        const label = team + " " + jersey + (name ? " · " + name : "") +
          (typeof p.activeSec === "number" ? " (" + p.activeSec.toFixed(0) + "s)" : "");
        return '<option value="' + esc(val) + '">' + esc(label) + "</option>";
      }).join("");
    } catch (_) {
      sel.innerHTML = '<option value="">未能加载球员列表</option>';
      countEl.textContent = "—";
    }
  }

  async function loadBookmarksForActiveMatch() {
    const cardEl = document.getElementById("bookmarksCard");
    const listEl = document.getElementById("bookmarksList");
    const countPill = document.getElementById("bookmarksCountPill");
    state.activeBookmarks = [];
    if (!state.activeClipId) {
      if (cardEl) cardEl.style.display = "none";
      return;
    }
    const targetClip = state.activeClipId;
    try {
      const ann = await apiJson("/api/matches/" + encodeURIComponent(targetClip) + "/annotations");
      if (targetClip !== state.activeClipId) return;
      const bms = Array.isArray(ann.bookmarks) ? ann.bookmarks : [];
      const strokeCnt = typeof ann.strokeCount === "number" ? ann.strokeCount : 0;
      state.activeBookmarks = bms;
      if (bms.length === 0) {
        if (cardEl) cardEl.style.display = "none";
        return;
      }
      if (cardEl) cardEl.style.display = "";
      if (countPill) {
        countPill.textContent = bms.length + (strokeCnt > 0 ? (" · " + strokeCnt + " 笔迹") : "");
      }
      if (listEl) {
        listEl.innerHTML = bms.map((b) => {
          const frame = typeof b.frameIndex === "number" ? b.frameIndex : 0;
          const lbl = b.label || ("Bookmark #" + frame);
          const tStr = b.timeStr || "";
          return (
            '<div class="bookmark-item">' +
              '<div class="bookmark-top">' +
                '<span class="bookmark-label" title="' + esc(lbl) + '">' + esc(lbl) + "</span>" +
                '<span class="bookmark-frame mono">#' + esc(frame) + (tStr ? " · " + esc(tStr) : "") + "</span>" +
              "</div>" +
              '<div class="bookmark-actions">' +
                '<button class="btn btn-sm" data-action="jump-frame" data-clip="' + esc(targetClip) +
                  '" data-frame="' + esc(frame) + '">▶ 跳转桌面帧</button>' +
                '<button class="btn btn-sm btn-primary" data-action="render-card" data-clip="' + esc(targetClip) +
                  '" data-frame="' + esc(frame) + '" data-label="' + esc(lbl) + '">🖼 生成 1600×900 证据图</button>' +
              "</div>" +
            "</div>"
          );
        }).join("");
      }
    } catch (_) {
      if (cardEl) cardEl.style.display = "none";
    }
  }

  function updateExportMissingButton() {
    const btn = document.getElementById("btnExportMissing");
    if (!btn || state.batchExporting) return;
    const missing = state.matches.filter((m) => !m.statsFresh && (m.hasTracks || m.hasStatsIndex)).length;
    btn.textContent = missing > 0 ? ("⚡ 补齐未导出索引 (" + missing + ")") : "⚡ 补齐未导出索引 (全部就绪)";
    btn.disabled = missing === 0;
  }

  function renderMatchSelectOptions(preferredClipId) {
    const sel = document.getElementById("matchSelect");
    const searchEl = document.getElementById("matchSearchInput");
    const countEl = document.getElementById("matchCountHint");
    const q = searchEl ? searchEl.value.trim().toLowerCase() : "";

    if (state.matches.length === 0) {
      sel.innerHTML = '<option value="">(无缓存比赛 · bin/data/cache 为空)</option>';
      if (countEl) countEl.textContent = "0";
      updateExportMissingButton();
      selectMatch("", true);
      return;
    }

    const filtered = q
      ? state.matches.filter((m) => {
          const hay = [m.clipId, m.title, m.teamA, m.teamB, m.gameDate, m.video].join(" ").toLowerCase();
          return hay.includes(q);
        })
      : state.matches;

    if (countEl) {
      countEl.textContent = q ? (filtered.length + " / " + state.matches.length) : String(state.matches.length);
    }
    updateExportMissingButton();

    if (filtered.length === 0) {
      sel.innerHTML = '<option value="">(无匹配比赛 · No matches)</option>';
      return;
    }

    sel.innerHTML = filtered.map((m) => {
      const ready = Boolean(m.hasStatsIndex || m.ingestedInDb);
      const tag = ready ? (m.statsStale ? "⚠ " : "● ") : "○ ";
      const teams = (m.teamA && m.teamB) ? (m.teamA + " vs " + m.teamB + " · ") : "";
      return '<option value="' + esc(m.clipId) + '">' + esc(tag + teams + m.clipId) + "</option>";
    }).join("");

    const want = preferredClipId || state.activeClipId;
    if (want && filtered.some((m) => m.clipId === want)) {
      sel.value = want;
      if (want !== state.activeClipId || !state.activeMatch) {
        selectMatch(want, true);
      } else {
        updateFreshnessBar(state.activeMatch);
        updateHeaderFromMatch(state.activeMatch);
      }
    } else if (!q) {
      const firstReady = filtered.find((m) => m.hasStatsIndex || m.ingestedInDb) || filtered[0];
      selectMatch(firstReady.clipId, true);
    } else {
      selectMatch(filtered[0].clipId, true);
    }
  }

  function switchStudioTab(tabName) {
    const valid = ["overview", "leaderboard", "feed", "possessions"];
    const next = valid.includes(tabName) ? tabName : "overview";
    state.activeTab = next;
    Array.from(document.querySelectorAll("#studioTabGroup .tab-btn")).forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === next);
    });
    const map = {
      overview: "paneOverview",
      leaderboard: "paneLeaderboard",
      feed: "paneFeed",
      possessions: "panePossessions"
    };
    Object.keys(map).forEach((k) => {
      const pane = document.getElementById(map[k]);
      if (pane) pane.classList.toggle("active", k === next);
    });
  }

  function renderCourtSpacingSvg(tA, tB) {
    const codeA = (tA && tA.code) || (state.activeMatch && state.activeMatch.teamA) || "Team A";
    const codeB = (tB && tB.code) || (state.activeMatch && state.activeMatch.teamB) || "Team B";
    const spA = Number(tA && tA.meanSpacingM) || 0;
    const spB = Number(tB && tB.meanSpacingM) || 0;
    const wA = Number(tA && tA.meanWidthM) || 0;
    const wB = Number(tB && tB.meanWidthM) || 0;
    const pA = Number(tA && tA.meanPaintCount) || 0;
    const pB = Number(tB && tB.meanPaintCount) || 0;
    const thA = Number(tA && tA.meanThreeCount) || 0;
    const thB = Number(tB && tB.meanThreeCount) || 0;
    const olA = Number(tA && tA.openLookFramePct) || 0;
    const olB = Number(tB && tB.openLookFramePct) || 0;

    // Half-court NBA geometry scaled cleanly into 520x310 SVG
    const W = 520, H = 310;
    const rA = Math.max(22, Math.min(82, spA * 10.5));
    const rB = Math.max(22, Math.min(82, spB * 10.5));
    const spanA = Math.max(60, Math.min(430, (wA / 15.24) * 430));
    const spanB = Math.max(60, Math.min(430, (wB / 15.24) * 430));
    const cx = 260, rimY = 58;
    const xA1 = cx - spanA / 2, xA2 = cx + spanA / 2;
    const xB1 = cx - spanB / 2, xB2 = cx + spanB / 2;

    const svg =
      '<svg class="court-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="NBA Half-Court Tactical Spacing Telemetry">' +
        '<defs>' +
          '<radialGradient id="gA" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#4F8BFF" stop-opacity="0.28"/><stop offset="100%" stop-color="#4F8BFF" stop-opacity="0.02"/></radialGradient>' +
          '<radialGradient id="gB" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#FF7847" stop-opacity="0.24"/><stop offset="100%" stop-color="#FF7847" stop-opacity="0.02"/></radialGradient>' +
        '</defs>' +
        '<rect x="14" y="14" width="492" height="282" rx="8" fill="#0B0F17" stroke="rgba(255,255,255,0.12)" stroke-width="1.2"/>' +
        '<rect x="184" y="14" width="152" height="148" fill="rgba(79,139,255,0.04)" stroke="rgba(255,255,255,0.14)" stroke-width="1.1"/>' +
        '<circle cx="260" cy="162" r="46" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="1.1"/>' +
        '<path d="M 48 14 L 48 96 A 212 206 0 0 0 472 96 L 472 14" fill="none" stroke="rgba(255,255,255,0.16)" stroke-width="1.3"/>' +
        '<line x1="234" y1="42" x2="286" y2="42" stroke="rgba(255,255,255,0.35)" stroke-width="2"/>' +
        '<circle cx="' + cx + '" cy="' + rimY + '" r="8" fill="none" stroke="#FF7847" stroke-width="2"/>' +
        '<circle cx="195" cy="166" r="' + safeCoord(rA) + '" fill="url(#gA)" stroke="#4F8BFF" stroke-width="1.4" stroke-dasharray="4 3"/>' +
        '<circle cx="325" cy="176" r="' + safeCoord(rB) + '" fill="url(#gB)" stroke="#FF7847" stroke-width="1.4" stroke-dasharray="4 3"/>' +
        '<line x1="' + safeCoord(xA1) + '" y1="242" x2="' + safeCoord(xA2) + '" y2="242" stroke="#4F8BFF" stroke-width="2.5" stroke-linecap="round"/>' +
        '<circle cx="' + safeCoord(xA1) + '" cy="242" r="3.5" fill="#4F8BFF"/><circle cx="' + safeCoord(xA2) + '" cy="242" r="3.5" fill="#4F8BFF"/>' +
        '<line x1="' + safeCoord(xB1) + '" y1="262" x2="' + safeCoord(xB2) + '" y2="262" stroke="#FF7847" stroke-width="2.5" stroke-linecap="round"/>' +
        '<circle cx="' + safeCoord(xB1) + '" cy="262" r="3.5" fill="#FF7847"/><circle cx="' + safeCoord(xB2) + '" cy="262" r="3.5" fill="#FF7847"/>' +
        '<rect x="135" y="146" width="120" height="38" rx="6" fill="rgba(11,14,20,0.82)" stroke="rgba(79,139,255,0.45)" stroke-width="1"/>' +
        '<text x="195" y="162" text-anchor="middle" fill="#93C5FD" font-size="11" font-weight="700" class="mono">' + esc(codeA) + ' ' + esc(fmtNum(spA, 2)) + 'm</text>' +
        '<text x="195" y="177" text-anchor="middle" fill="#A8B3C5" font-size="9.5" class="mono">3PT ' + esc(fmtNum(thA, 1)) + ' · Paint ' + esc(fmtNum(pA, 1)) + '</text>' +
        '<rect x="265" y="156" width="120" height="38" rx="6" fill="rgba(11,14,20,0.82)" stroke="rgba(255,120,71,0.45)" stroke-width="1"/>' +
        '<text x="325" y="172" text-anchor="middle" fill="#FDBA74" font-size="11" font-weight="700" class="mono">' + esc(codeB) + ' ' + esc(fmtNum(spB, 2)) + 'm</text>' +
        '<text x="325" y="187" text-anchor="middle" fill="#A8B3C5" font-size="9.5" class="mono">3PT ' + esc(fmtNum(thB, 1)) + ' · Paint ' + esc(fmtNum(pB, 1)) + '</text>' +
        '<text x="24" y="286" fill="#6C778B" font-size="9.5" class="mono">WIDTH SPAN: ' + esc(codeA) + ' ' + esc(fmtNum(wA, 1)) + 'm vs ' + esc(codeB) + ' ' + esc(fmtNum(wB, 1)) + 'm</text>' +
        '<text x="496" y="286" text-anchor="end" fill="#6EE7B7" font-size="9.5" class="mono">OPEN LOOK: ' + esc(fmtPct(olA)) + ' / ' + esc(fmtPct(olB)) + '</text>' +
      '</svg>';
    return svg;
  }

  function renderStudioSkeleton() {
    return (
      '<div class="kpi-strip">' +
        '<div class="kpi-card"><div class="skeleton" style="height:12px;width:55%;"></div><div class="skeleton" style="height:26px;width:72%;"></div><div class="skeleton" style="height:6px;width:100%;"></div></div>'.repeat(4) +
      '</div>' +
      '<div class="studio-grid">' +
        '<div class="studio-panel"><div class="skeleton" style="height:14px;width:45%;"></div><div class="skeleton" style="height:240px;width:100%;"></div></div>' +
        '<div class="studio-panel"><div class="skeleton" style="height:14px;width:45%;"></div><div class="skeleton" style="height:240px;width:100%;"></div></div>' +
      '</div>'
    );
  }

  function renderStudioEmpty(title, subtitle, showExportBtn) {
    const cta = showExportBtn
      ? '<button class="btn btn-primary btn-sm" data-action="trigger-export-active">⚡ 立即导出统计索引 · Export Stats</button>'
      : "";
    return (
      '<div class="empty-state">' +
        '<h3>' + esc(title) + '</h3>' +
        '<p>' + esc(subtitle) + '</p>' +
        cta +
      '</div>'
    );
  }

  function buildPossRowHtml(p, clipId) {
    const label = p.label || ("P" + (p.segId || ""));
    const team = p.offenseTeam === "B" ? "B" : "A";
    const code = p.offenseCode || (team === "A" ? (state.activeMatch && state.activeMatch.teamA) : (state.activeMatch && state.activeMatch.teamB)) || team;
    const pillCls = team === "A" ? "pill-team-a" : "pill-team-b";
    const peak = typeof p.peakFrame === "number" ? p.peakFrame : (typeof p.startFrame === "number" ? p.startFrame : 0);
    const sf = typeof p.startFrame === "number" ? p.startFrame : null;
    const ef = typeof p.endFrame === "number" ? p.endFrame : null;
    const carrier = p.primaryCarrierName || (p.primaryCarrierJersey ? ("#" + p.primaryCarrierJersey) : "");
    const sidAttr = typeof p.primaryCarrierSid === "number" && p.primaryCarrierSid >= 0 ? String(p.primaryCarrierSid) : "";
    const clipBtn = (sf !== null && ef !== null && Number.isFinite(sf) && Number.isFinite(ef) && sf >= 0 && ef >= sf)
      ? '<button class="btn btn-xs btn-orange" data-action="export-clip" data-clip="' + esc(clipId) + '" data-start-frame="' + esc(sf) + '" data-end-frame="' + esc(ef) + '" data-label="' + esc(label) + '">🎬 MP4</button>'
      : "";
    return (
      '<div class="poss-row">' +
        '<div class="poss-meta">' +
          '<div class="poss-title-line">' +
            '<span class="pill ' + pillCls + ' mono">' + esc(code) + '</span>' +
            '<strong class="mono">' + esc(label) + '</strong>' +
            (p.quarter ? '<span class="pill pill-muted mono">' + esc(p.quarter) + '</span>' : '') +
            (carrier ? '<span style="font-size:11.5px;color:var(--text-sec);">' + esc(carrier) + '</span>' : '') +
            '<span class="mono" style="font-size:10.5px;color:var(--accent);">#' + esc(peak) + (p.timeStr ? ' · ' + esc(p.timeStr) : '') + '</span>' +
          '</div>' +
          '<div class="poss-stats-line mono">' +
            '<span>Dur ' + esc(fmtNum(p.durationSec, 1)) + 's</span>' +
            '<span>Spacing ' + esc(fmtNum(p.spacingM, 2)) + 'm</span>' +
            '<span>Width ' + esc(fmtNum(p.widthM, 1)) + 'm</span>' +
            '<span>Open ' + esc(fmtPct(p.openLookPct)) + '</span>' +
          '</div>' +
        '</div>' +
        '<div class="poss-actions">' +
          '<button class="btn btn-xs" data-action="jump-frame" data-clip="' + esc(clipId) + '" data-frame="' + esc(peak) + '" data-sid="' + esc(sidAttr) + '">▶ 跳转</button>' +
          '<button class="btn btn-xs btn-primary" data-action="render-card" data-clip="' + esc(clipId) + '" data-frame="' + esc(peak) + '">🖼 证据图</button>' +
          clipBtn +
        '</div>' +
      '</div>'
    );
  }

  function renderStudioOverview() {
    const box = document.getElementById("studioOverviewBody");
    if (!box) return;
    if (state.studioLoading) {
      box.innerHTML = renderStudioSkeleton();
      return;
    }
    if (!state.activeMatch) {
      box.innerHTML = renderStudioEmpty("尚未选择比赛 · No Match Selected", "请从左侧 Match Library 选择一场缓存比赛以加载实时战术遥测面板。", false);
      return;
    }
    if (!(state.activeMatch.hasStatsIndex || state.activeMatch.ingestedInDb)) {
      box.innerHTML = renderStudioEmpty("该比赛尚未建立统计索引 · Stats Index Missing", "点击下方按钮为 " + state.activeClipId + " 导出 stats_index.json 后，即可解锁全部 KPI、球场空间可视化与球员榜单。", true);
      return;
    }
    if (state.studioError) {
      box.innerHTML = renderStudioEmpty("加载战术总览失败 · Telemetry Error", state.studioError, false);
      return;
    }
    const sum = state.studioSummary;
    if (!sum) {
      box.innerHTML = renderStudioSkeleton();
      return;
    }
    const teams = sum.teams || {};
    const tA = teams.A || {};
    const tB = teams.B || {};
    const cA = tA.code || state.activeMatch.teamA || "Team A";
    const cB = tB.code || state.activeMatch.teamB || "Team B";

    const kpiCard = (label, unit, valA, valB, digits, footLeft, footRight) => {
      const a = Number(valA) || 0, b = Number(valB) || 0;
      const tot = Math.max(0.001, Math.abs(a) + Math.abs(b));
      const pA = Math.max(12, Math.min(88, (Math.abs(a) / tot) * 100));
      const pB = 100 - pA;
      return (
        '<div class="kpi-card">' +
          '<div class="kpi-head"><span class="kpi-label">' + esc(label) + '</span><span class="pill pill-muted mono">' + esc(cA + " vs " + cB) + '</span></div>' +
          '<div class="kpi-values">' +
            '<span class="kpi-main" style="color:var(--team-a);">' + esc(fmtNum(a, digits)) + '<span style="font-size:12px;color:var(--muted);margin-left:2px;">' + esc(unit) + '</span></span>' +
            '<span class="kpi-vs">' + esc(fmtNum(b, digits)) + esc(unit) + '</span>' +
          '</div>' +
          '<div class="kpi-bar-track"><div class="kpi-bar-a" style="width:' + pA.toFixed(1) + '%;"></div><div class="kpi-bar-b" style="width:' + pB.toFixed(1) + '%;"></div></div>' +
          '<div class="kpi-foot mono"><span>' + esc(footLeft) + '</span><span>' + esc(footRight) + '</span></div>' +
        '</div>'
      );
    };

    const kpis =
      '<div class="kpi-strip">' +
        kpiCard("Mean Spacing · 场均间距", "m", tA.meanSpacingM, tB.meanSpacingM, 2, cA + " " + (tA.offenseSegments || 0) + " segs", cB + " " + (tB.offenseSegments || 0) + " segs") +
        kpiCard("Open-Look Rate · 空位率", "%", tA.openLookFramePct, tB.openLookFramePct, 1, "Nearest Def " + fmtNum(tA.meanNearestDefM, 2) + "m", fmtNum(tB.meanNearestDefM, 2) + "m") +
        kpiCard("Floor Area · 进攻面积", "m²", tA.meanAreaM2, tB.meanAreaM2, 1, "Width " + fmtNum(tA.meanWidthM, 1) + "m", "Width " + fmtNum(tB.meanWidthM, 1) + "m") +
        kpiCard("Perimeter 3PT · 外线人数", "", tA.meanThreeCount, tB.meanThreeCount, 2, "Paint " + fmtNum(tA.meanPaintCount, 2), "Paint " + fmtNum(tB.meanPaintCount, 2)) +
      '</div>';

    const topPoss = Array.isArray(sum.topPossessions) ? sum.topPossessions.slice(0, 5) : [];
    const possHtml = topPoss.length
      ? '<div class="poss-list">' + topPoss.map((p) => buildPossRowHtml(p, state.activeClipId)).join("") + '</div>'
      : '<div class="brand-sub">暂无可用回合数据</div>';

    const topPlayers = (Array.isArray(state.activePlayers) && state.activePlayers.length ? state.activePlayers : (sum.topPlayers || [])).slice(0, 6);
    const maxDist = Math.max(10, ...topPlayers.map((p) => Number(p.distanceM) || 0));
    const miniLbRows = topPlayers.map((p) => {
      const col = p.team === "B" ? "var(--team-b)" : "var(--team-a)";
      const dw = Math.max(4, Math.min(100, ((Number(p.distanceM) || 0) / maxDist) * 100));
      const nm = p.playerName || p.displayName || ("SID " + p.selectionId);
      const j = p.jersey ? ("#" + p.jersey) : "";
      return (
        '<tr>' +
          '<td><button class="btn btn-xs" data-action="select-player" data-sid="' + esc(p.selectionId) + '" data-clip="' + esc(state.activeClipId) + '">⌖ ' + esc(p.teamCode || p.team || "") + ' ' + esc(j) + ' ' + esc(nm) + '</button></td>' +
          '<td class="num-cell">' + esc(fmtNum(p.activeSec, 1)) + 's</td>' +
          '<td><div class="micro-bar-wrap"><div class="micro-bar-track"><div style="width:' + dw.toFixed(1) + '%;background:' + col + ';"></div></div><span class="mono">' + esc(fmtNum(p.distanceM, 0)) + 'm</span></div></td>' +
          '<td class="num-cell">' + esc(fmtNum(p.ballCarrySec, 1)) + 's</td>' +
          '<td class="num-cell">' + esc(fmtPct(p.openLookPct)) + '</td>' +
        '</tr>'
      );
    }).join("");

    box.innerHTML =
      kpis +
      '<div class="studio-grid">' +
        '<div class="studio-panel">' +
          '<div class="studio-panel-head">' +
            '<span class="studio-panel-title">Court Spacing Telemetry · 战术空间分布</span>' +
            '<div class="row"><span class="pill pill-team-a mono">' + esc(cA) + '</span><span class="pill pill-team-b mono">' + esc(cB) + '</span></div>' +
          '</div>' +
          '<div class="court-viz-box">' + renderCourtSpacingSvg(tA, tB) + '</div>' +
          '<div class="row-between">' +
            '<span class="brand-sub mono">Live Segs: ' + esc((sum.counts && sum.counts.liveSegments) || 0) + ' · Players: ' + esc((sum.counts && sum.counts.players) || 0) + ' · Matchups: ' + esc((sum.counts && sum.counts.matchups) || 0) + '</span>' +
            '<button class="btn btn-xs btn-primary" data-preset="match_summary">生成完整总览 →</button>' +
          '</div>' +
        '</div>' +
        '<div class="studio-panel">' +
          '<div class="studio-panel-head">' +
            '<span class="studio-panel-title">Top Possessions · 关键回合直达</span>' +
            '<button class="btn btn-xs" data-tab-jump="possessions">全部回合 (' + esc(state.studioPossessions.length || topPoss.length) + ') →</button>' +
          '</div>' +
          possHtml +
        '</div>' +
      '</div>' +
      '<div class="studio-panel">' +
        '<div class="studio-panel-head">' +
          '<span class="studio-panel-title">Player Workload Leaders · 球员核心榜单</span>' +
          '<div class="row">' +
            '<button class="btn btn-xs" data-tab-jump="leaderboard">打开完整可排序榜单 →</button>' +
            '<button class="btn btn-xs btn-primary" data-preset="player_leaderboard">导出榜单图表</button>' +
          '</div>' +
        '</div>' +
        '<div class="table-wrap"><table class="data-table"><thead><tr>' +
          '<th class="sortable-th" data-col-idx="0">Player (Click to Sync Desktop)<span class="sort-ind"></span></th>' +
          '<th class="sortable-th num-col" data-col-idx="1">Active<span class="sort-ind"></span></th>' +
          '<th class="sortable-th" data-col-idx="2">Distance<span class="sort-ind"></span></th>' +
          '<th class="sortable-th num-col" data-col-idx="3">Carry<span class="sort-ind"></span></th>' +
          '<th class="sortable-th num-col" data-col-idx="4">Open Look<span class="sort-ind"></span></th>' +
        '</tr></thead><tbody>' + miniLbRows + '</tbody></table></div>' +
      '</div>';
  }

  function renderStudioLeaderboard() {
    const box = document.getElementById("studioLeaderboardBody");
    if (!box) return;
    if (state.studioLoading) { box.innerHTML = renderStudioSkeleton(); return; }
    if (!state.activeMatch || !(state.activeMatch.hasStatsIndex || state.activeMatch.ingestedInDb)) {
      box.innerHTML = renderStudioEmpty("暂无球员统计榜单 · No Leaderboard Data", "选择并导出比赛统计索引后即可交互式排序、筛选球员数据。", Boolean(state.activeMatch));
      return;
    }
    const all = Array.isArray(state.activePlayers) ? state.activePlayers : [];
    const cA = (state.activeMatch && state.activeMatch.teamA) || "Team A";
    const cB = (state.activeMatch && state.activeMatch.teamB) || "Team B";
    const filt = state.lbTeamFilter;
    const rows = filt === "A" ? all.filter((p) => p.team === "A") : filt === "B" ? all.filter((p) => p.team === "B") : all;
    const maxDist = Math.max(10, ...all.map((p) => Number(p.distanceM) || 0));

    const trs = rows.map((p) => {
      const col = p.team === "B" ? "var(--team-b)" : "var(--team-a)";
      const dw = Math.max(4, Math.min(100, ((Number(p.distanceM) || 0) / maxDist) * 100));
      const paint = Math.max(0, Number(p.paintPct) || 0);
      const three = Math.max(0, Number(p.threePct) || 0);
      const mid = Math.max(0, 100 - paint - three);
      const nm = p.playerName || p.name || ("SID " + p.selectionId);
      const j = p.jersey ? ("#" + p.jersey) : "";
      const pill = p.team === "B" ? "pill-team-b" : "pill-team-a";
      return (
        '<tr>' +
          '<td><span class="pill ' + pill + ' mono">' + esc(p.teamCode || p.team || "") + '</span></td>' +
          '<td><button class="btn btn-xs" data-action="select-player" data-sid="' + esc(p.selectionId) + '" data-clip="' + esc(state.activeClipId) + '">⌖ ' + esc(j ? (j + " · " + nm) : nm) + '</button></td>' +
          '<td class="num-cell">' + esc(fmtNum(p.activeSec, 1)) + 's</td>' +
          '<td><div class="micro-bar-wrap"><div class="micro-bar-track"><div style="width:' + dw.toFixed(1) + '%;background:' + col + ';"></div></div><span class="mono">' + esc(fmtNum(p.distanceM, 1)) + 'm</span></div></td>' +
          '<td class="num-cell">' + esc(fmtNum(p.speedMps, 2)) + ' m/s</td>' +
          '<td class="num-cell">' + esc(p.sprintCount !== undefined ? p.sprintCount : "—") + '</td>' +
          '<td class="num-cell">' + esc(fmtNum(p.ballCarrySec, 1)) + 's</td>' +
          '<td class="num-cell">' + esc(fmtPct(p.openLookPct)) + '</td>' +
          '<td><div class="micro-bar-wrap"><div class="micro-bar-track"><div style="width:' + paint.toFixed(1) + '%;background:var(--team-b);"></div><div style="width:' + three.toFixed(1) + '%;background:var(--team-a);"></div><div style="width:' + mid.toFixed(1) + '%;background:#2E384B;"></div></div><span class="mono" style="font-size:10px;color:var(--text-sec);">' + esc(paint.toFixed(0) + "/" + three.toFixed(0) + "%") + '</span></div></td>' +
        '</tr>'
      );
    }).join("");

    box.innerHTML =
      '<div class="studio-panel">' +
        '<div class="studio-panel-head">' +
          '<span class="studio-panel-title">Interactive Player Leaderboard · 全场球员交互榜单</span>' +
          '<div class="row">' +
            '<div class="seg-filter">' +
              '<button class="seg-btn' + (filt === "ALL" ? " active" : "") + '" data-lb-team="ALL">ALL (' + esc(all.length) + ')</button>' +
              '<button class="seg-btn' + (filt === "A" ? " active" : "") + '" data-lb-team="A">' + esc(cA) + '</button>' +
              '<button class="seg-btn' + (filt === "B" ? " active" : "") + '" data-lb-team="B">' + esc(cB) + '</button>' +
            '</div>' +
            '<button class="btn btn-xs btn-primary" data-preset="player_leaderboard">在报告流展开图表</button>' +
          '</div>' +
        '</div>' +
        '<div class="table-wrap">' +
          '<div class="table-toolbar">' +
            '<div class="table-caption">点击表头排序 · 点击球员同步高亮 MiniProject.exe</div>' +
            '<div class="table-filter-wrap"><input type="search" class="table-filter-input" placeholder="筛选球员 / 球衣号..." aria-label="Filter players"><span class="table-row-count mono">' + esc(rows.length) + ' / ' + esc(rows.length) + '</span></div>' +
          '</div>' +
          '<table class="data-table"><thead><tr>' +
            '<th class="sortable-th" data-col-idx="0">Team<span class="sort-ind"></span></th>' +
            '<th class="sortable-th" data-col-idx="1">Player<span class="sort-ind"></span></th>' +
            '<th class="sortable-th num-col" data-col-idx="2">Active<span class="sort-ind"></span></th>' +
            '<th class="sortable-th" data-col-idx="3">Distance<span class="sort-ind"></span></th>' +
            '<th class="sortable-th num-col" data-col-idx="4">Avg Speed<span class="sort-ind"></span></th>' +
            '<th class="sortable-th num-col" data-col-idx="5">Sprints<span class="sort-ind"></span></th>' +
            '<th class="sortable-th num-col" data-col-idx="6">Carry<span class="sort-ind"></span></th>' +
            '<th class="sortable-th num-col" data-col-idx="7">Open Look<span class="sort-ind"></span></th>' +
            '<th class="sortable-th" data-col-idx="8">Paint / 3PT<span class="sort-ind"></span></th>' +
          '</tr></thead><tbody>' + trs + '</tbody></table>' +
        '</div>' +
      '</div>';
  }

  function renderStudioPossessions() {
    const box = document.getElementById("studioPossessionsBody");
    if (!box) return;
    if (state.studioLoading) { box.innerHTML = renderStudioSkeleton(); return; }
    if (!state.activeMatch || !(state.activeMatch.hasStatsIndex || state.activeMatch.ingestedInDb)) {
      box.innerHTML = renderStudioEmpty("暂无回合证据列表 · No Possessions", "请先导出统计索引以查看可跳转回合与 MP4 切片触发器。", Boolean(state.activeMatch));
      return;
    }
    const poss = state.studioPossessions.length ? state.studioPossessions : ((state.studioSummary && state.studioSummary.topPossessions) || []);
    const listHtml = poss.length
      ? '<div class="poss-list">' + poss.map((p) => buildPossRowHtml(p, state.activeClipId)).join("") + '</div>'
      : renderStudioEmpty("无有效进攻回合", "本场未检测到有效进攻回合段落。", false);
    box.innerHTML =
      '<div class="studio-panel">' +
        '<div class="studio-panel-head">' +
          '<span class="studio-panel-title">Possessions &amp; Frame Jump Deck · 关键回合与证据直达 (' + esc(poss.length) + ')</span>' +
          '<button class="btn btn-xs btn-primary" data-preset="top_possessions">生成完整回合分析报告</button>' +
        '</div>' +
        listHtml +
      '</div>';
  }

  async function loadStudioDashboard(targetClip) {
    state.studioSummary = null;
    state.studioPossessions = [];
    state.studioError = "";
    if (!targetClip || !state.activeMatch || !(state.activeMatch.hasStatsIndex || state.activeMatch.ingestedInDb)) {
      state.studioLoading = false;
      renderStudioOverview();
      renderStudioLeaderboard();
      renderStudioPossessions();
      return;
    }
    state.studioLoading = true;
    renderStudioOverview();
    try {
      const [sumResp, possResp] = await Promise.all([
        apiJson("/api/tool", { method: "POST", body: { name: "get_match_summary", arguments: { clip_id: targetClip } } }),
        apiJson("/api/tool", { method: "POST", body: { name: "query_possessions", arguments: { clip_id: targetClip, sort_by: "durationSec", limit: 20 } } })
      ]);
      if (targetClip !== state.activeClipId) return;
      state.studioSummary = (sumResp && sumResp.result) ? sumResp.result : null;
      state.studioPossessions = (possResp && possResp.result && Array.isArray(possResp.result.possessions)) ? possResp.result.possessions : [];
      state.studioLoading = false;
      renderStudioOverview();
      renderStudioLeaderboard();
      renderStudioPossessions();
    } catch (err) {
      if (targetClip !== state.activeClipId) return;
      state.studioLoading = false;
      state.studioError = err.message || "Failed to load match telemetry";
      renderStudioOverview();
      renderStudioLeaderboard();
      renderStudioPossessions();
    }
  }

  function selectMatch(clipId, silent) {
    const found = state.matches.find((m) => m.clipId === clipId) || state.matches[0] || null;
    state.activeMatch = found;
    state.activeClipId = found ? found.clipId : "";
    state.lbTeamFilter = "ALL";
    const sel = document.getElementById("matchSelect");
    if (sel && state.activeClipId) sel.value = state.activeClipId;
    updateFreshnessBar(found);
    updateHeaderFromMatch(found);
    loadPlayersForActiveMatch().then(() => {
      renderStudioOverview();
      renderStudioLeaderboard();
    });
    loadStudioDashboard(state.activeClipId);
    loadBookmarksForActiveMatch();
    if (!silent && found) {
      toast("已切换比赛：" + found.clipId, "good");
    }
  }

  async function loadMatches(preferredClipId) {
    try {
      const data = await apiJson("/api/matches");
      state.matches = Array.isArray(data.matches) ? data.matches : [];
      renderMatchSelectOptions(preferredClipId);
    } catch (err) {
      toast("加载比赛列表失败: " + err.message, "danger");
    }
  }

  async function exportMissingMatches() {
    if (state.batchExporting) return;
    const btn = document.getElementById("btnExportMissing");
    state.batchExporting = true;
    btn.disabled = true;
    const started = Date.now();
    const timer = setInterval(() => {
      const sec = ((Date.now() - started) / 1000).toFixed(1);
      btn.textContent = "⏳ 正在批量补齐索引 (" + sec + "s)...";
    }, 250);
    try {
      const res = await apiJson("/api/matches/export-missing", {
        method: "POST",
        body: { includeStale: true }
      });
      const expCnt = Array.isArray(res.exported) ? res.exported.length : 0;
      const skipCnt = Array.isArray(res.skipped) ? res.skipped.length : 0;
      const failCnt = Array.isArray(res.failed) ? res.failed.length : 0;
      const lvl = failCnt > 0 ? "warn" : "good";
      toast("批量索引完成：导出 " + expCnt + " · 跳过 " + skipCnt + " · 失败 " + failCnt, lvl);
      if (Array.isArray(res.matches)) {
        state.matches = res.matches;
        renderMatchSelectOptions(state.activeClipId);
      } else {
        await loadMatches(state.activeClipId);
      }
    } catch (err) {
      toast("批量补齐索引失败：" + err.message, "danger");
    } finally {
      clearInterval(timer);
      state.batchExporting = false;
      updateExportMissingButton();
    }
  }

  async function exportActiveMatch() {
    if (!state.activeClipId || state.exportingClip) return;
    const btn = document.getElementById("btnExportStats");
    state.exportingClip = true;
    btn.disabled = true;
    const started = Date.now();
    const timer = setInterval(() => {
      const sec = ((Date.now() - started) / 1000).toFixed(1);
      btn.textContent = "⏳ 正在导出 stats_index.json (" + sec + "s)...";
    }, 200);
    try {
      const clipId = state.activeClipId;
      const res = await apiJson("/api/matches/" + encodeURIComponent(clipId) + "/export", {
        method: "POST",
        body: { force: true }
      });
      toast("导出完成：" + clipId + " (" + ((res.elapsedMs || 0) / 1000).toFixed(2) + "s)", "good");
      await loadMatches(clipId);
    } catch (err) {
      toast("导出失败：" + err.message, "danger");
    } finally {
      clearInterval(timer);
      state.exportingClip = false;
      btn.disabled = false;
      btn.textContent = "⚡ 导出 / 刷新统计索引 · Export / Refresh Stats";
    }
  }

  async function runPreset(presetId, extraParams) {
    if (presetId !== "cross_match" && !state.activeClipId) {
      toast("请先在左侧选择一场比赛", "warn");
      return;
    }
    try {
      const payload = {
        clip_id: state.activeClipId || null,
        preset_id: presetId,
        params: extraParams || {}
      };
      const res = await apiJson("/api/preset", { method: "POST", body: payload });
      if (res.quality && state.activeMatch && (!res.clip_id || res.clip_id === state.activeClipId)) {
        state.activeMatch.trustedPct = res.quality.trustedPct;
        state.activeMatch.resolvedBallCovPct = res.quality.resolvedBallCovPct;
        updateHeaderFromMatch(state.activeMatch);
      }
      appendFeedEntry({
        kind: "assistant",
        mode: res.mode || "deterministic_preset",
        title: res.title || presetId,
        clipId: res.clip_id || state.activeClipId,
        markdown: res.assistant_markdown || "",
        charts: res.charts || [],
        tables: res.tables || [],
        citations: res.citations || [],
        cards: res.cards || [],
        exports: res.exports || [],
        toolTrace: res.tool_trace || [],
        quality: res.quality || null
      });
    } catch (err) {
      if (err.status === 404) {
        toast("该比赛尚未导出 stats_index.json，请先点击“导出 / 刷新统计索引”", "warn");
      } else {
        toast("执行预设报告失败：" + err.message, "danger");
      }
    }
  }

  async function sendDesktopCommand(cmdBody, successMsg) {
    try {
      const res = await apiJson("/api/desktop/command", { method: "POST", body: cmdBody });
      const statusNote = res.desktopOnline ? "已发送至 MiniProject.exe" : "已写入指令队列（桌面端当前离线）";
      toast((successMsg || cmdBody.action) + " · " + statusNote, res.desktopOnline ? "good" : "warn");
      document.getElementById("dtAckLine").textContent = "Sent: " + res.commandId;
    } catch (err) {
      toast("桌面联动指令失败：" + err.message, "danger");
    }
  }

  async function renderEvidenceCardForChip(btn) {
    const clipId = btn.getAttribute("data-clip") || state.activeClipId;
    const frame = parseInt(btn.getAttribute("data-frame") || "0", 10);
    const jerseysRaw = btn.getAttribute("data-jerseys") || "";
    const jerseys = jerseysRaw ? jerseysRaw.split(",").map((s) => s.trim()).filter(Boolean) : null;
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "⏳ 渲染中...";
    try {
      const args = { clip_id: clipId, frame_index: frame, guard: true };
      if (jerseys && jerseys.length === 2) args.matchup_jerseys = jerseys;
      const resp = await apiJson("/api/tool", {
        method: "POST",
        body: { name: "render_evidence_card", arguments: args }
      });
      const card = resp.result;
      if (!card || card.ok === false) {
        toast("渲染证据图失败：" + ((card && card.error) || "Card rendering failed"), "danger");
        return;
      }
      const entry = btn.closest(".entry");
      if (entry) {
        const wrap = entry.querySelector(".cards-wrap");
        const gallery = entry.querySelector(".cards-gallery");
        if (wrap && gallery) {
          wrap.style.display = "";
          const tmp = document.createElement("div");
          tmp.innerHTML = renderCardTileHtml(card);
          if (tmp.firstElementChild) gallery.appendChild(tmp.firstElementChild);
        }
      } else {
        const bmLabel = btn.getAttribute("data-label") || ("Frame #" + frame);
        appendFeedEntry({
          kind: "assistant",
          mode: "deterministic_preset",
          title: "Bookmark Evidence Card — " + bmLabel,
          clipId: clipId,
          markdown: "### 桌面书签证据图 · " + bmLabel + "\n- **Clip**: `" + clipId + "` | **Frame**: `#" + frame + "` (`" + (card.timeStr || "") + "`)",
          cards: [card],
          citations: [{ clipId: clipId, frameIndex: frame, timeStr: card.timeStr || "", label: bmLabel }],
          toolTrace: [{ tool: "render_evidence_card", arguments: args, ok: true, result: card }]
        });
      }
      toast("1600×900 证据图已就绪 (Frame #" + frame + ")", "good");
    } catch (err) {
      toast("渲染证据图失败：" + err.message, "danger");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  async function exportHtmlReportForActiveMatch(btn) {
    if (!state.activeClipId) {
      toast("请先在左侧选择一场比赛", "warn");
      return;
    }
    const targetBtn = btn || document.getElementById("btnExportHtmlReport");
    const origHtml = targetBtn ? targetBtn.innerHTML : "";
    if (targetBtn) {
      targetBtn.disabled = true;
      targetBtn.textContent = "⏳ 正在生成离线 HTML 报告...";
    }
    try {
      const clipId = state.activeClipId;
      const res = await apiJson("/api/matches/" + encodeURIComponent(clipId) + "/export-html", {
        method: "POST",
        body: { includeCards: true, maxCards: 4 }
      });
      const sizeTxt = typeof res.bytes === "number"
        ? (res.bytes >= 1048576 ? (res.bytes / 1048576).toFixed(2) + " MB" : (res.bytes / 1024).toFixed(1) + " KB")
        : "—";
      const badges = [
        { text: "Size: " + sizeTxt, cls: "pill-accent" },
        { text: "Cards: " + (res.cardCount || 0), cls: (res.cardCount > 0 ? "pill-good" : "pill-muted") },
        { text: "Bookmarks: " + (res.bookmarkCount || 0), cls: "pill-accent" },
        { text: "UTC: " + (res.generatedAtUtc || "—"), cls: "pill-muted" }
      ];
      if (Array.isArray(res.cardWarnings) && res.cardWarnings.length > 0) {
        badges.push({ text: "Card Warnings: " + res.cardWarnings.length, cls: "pill-warn" });
      }
      const warnLines = (Array.isArray(res.cardWarnings) && res.cardWarnings.length > 0)
        ? ("\n> 证据图提示：" + res.cardWarnings.join(" | "))
        : "";
      appendFeedEntry({
        kind: "assistant",
        mode: "deterministic_preset",
        title: "Offline HTML Report — " + res.filename,
        clipId: clipId,
        summaryBadges: badges,
        markdown:
          "## 单页离线 HTML 战术报告已生成\n\n" +
          "- **File**: `" + res.filename + "` (" + sizeTxt + " · 100% 自包含离线暗色主题 · 零外部依赖)\n" +
          "- **Embedded Cards**: `" + (res.cardCount || 0) + "` 张 1600×900 证据图 · **Desktop Bookmarks**: `" + (res.bookmarkCount || 0) + "` 个" +
          warnLines,
        exports: [Object.assign({ isHtmlReport: true }, res)],
        toolTrace: [{ tool: "export_html_report", arguments: { clip_id: clipId, includeCards: true, maxCards: 4 }, ok: true, result: res }]
      });
      toast("离线单页 HTML 报告已生成：" + res.filename, "good");
    } catch (err) {
      if (err.status === 404) {
        toast("该比赛尚未导出 stats_index.json，请先点击“导出 / 刷新统计索引”", "warn");
      } else {
        toast("生成 HTML 报告失败：" + err.message, "danger");
      }
    } finally {
      if (targetBtn) {
        targetBtn.disabled = false;
        targetBtn.innerHTML = origHtml;
      }
    }
  }

  async function exportClipForChip(btn) {
    const clipId = btn.getAttribute("data-clip") || state.activeClipId;
    const sf = parseInt(btn.getAttribute("data-start-frame") || "-1", 10);
    const ef = parseInt(btn.getAttribute("data-end-frame") || "-1", 10);
    const label = btn.getAttribute("data-label") || "seg";
    if (!clipId || Number.isNaN(sf) || Number.isNaN(ef) || sf < 0 || ef < sf) {
      toast("无效的回合帧范围，无法导出 MP4", "warn");
      return;
    }
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "⏳ 剪辑 MP4...";
    try {
      const clip = await apiJson("/api/matches/" + encodeURIComponent(clipId) + "/export-clip", {
        method: "POST",
        body: { startFrame: sf, endFrame: ef, label: label }
      });
      const entry = btn.closest(".entry");
      if (entry) {
        const wrap = entry.querySelector(".clips-wrap");
        const gallery = entry.querySelector(".clips-gallery");
        if (wrap && gallery) {
          wrap.style.display = "";
          const clipUrl = safeLocalUrl(clip.url || ("/api/clip/" + encodeURIComponent(clip.filename || "")), "/api/clip/");
          const existing = clipUrl
            ? Array.from(gallery.querySelectorAll(".clip-card")).find((el) => el.getAttribute("data-clip-url") === clipUrl)
            : null;
          if (existing) {
            existing.scrollIntoView({ behavior: "smooth", block: "nearest" });
          } else {
            const tmp = document.createElement("div");
            tmp.innerHTML = renderClipTileHtml(clip);
            if (tmp.firstElementChild) gallery.appendChild(tmp.firstElementChild);
          }
        }
      } else {
        appendFeedEntry({
          kind: "assistant",
          mode: "deterministic_preset",
          title: "Possession MP4 — " + (clip.label || label),
          clipId: clipId,
          markdown: "### 回合 MP4 切片已就绪 · `" + clip.filename + "`\n- Range: `f=" + sf + ".." + ef + "` (`" + clip.durationSec + "s`)",
          clips: [clip],
          toolTrace: [{ tool: "export_possession_clip", arguments: { clip_id: clipId, startFrame: sf, endFrame: ef, label: label }, ok: true, result: clip }]
        });
      }
      toast("回合 MP4 已就绪：" + clip.filename + (clip.cached ? " (缓存命中)" : ""), "good");
    } catch (err) {
      toast("导出回合 MP4 失败：" + err.message, "danger");
    } finally {
      btn.disabled = false;
      btn.textContent = origText;
    }
  }

  // Desktop Bridge Polling (Phase 2)
  function renderDesktopState(data) {
    state.desktop = data;
    const pill = document.getElementById("desktopStatusPill");
    const dot = document.getElementById("desktopStatusDot");
    const txt = document.getElementById("desktopStatusText");
    const st = data && data.state ? data.state : null;

    if (data && data.online) {
      pill.className = "pill pill-good";
      dot.className = "dot dot-online";
      txt.textContent = "Online";
    } else if (data && data.status === "standby") {
      pill.className = "pill pill-warn";
      dot.className = "dot dot-standby";
      txt.textContent = "Standby";
    } else {
      pill.className = "pill pill-muted";
      dot.className = "dot dot-offline";
      txt.textContent = "Offline";
    }

    if (st) {
      const clipLabel = (st.clipId || "—") + (st.teamA && st.teamB ? " (" + st.teamA + "/" + st.teamB + ")" : "");
      document.getElementById("dtClip").textContent = clipLabel;
      const tStr = st.timeStr || fmtTime(st.frameIndex, st.fps);
      document.getElementById("dtFrame").textContent =
        "#" + (st.frameIndex ?? 0) + " / " + (st.totalFrames ?? 0) + " · " + tStr;
      document.getElementById("dtPlayer").textContent =
        (typeof st.selectedSid === "number" && st.selectedSid >= 0)
          ? ((st.selectedJersey ? "#" + st.selectedJersey + " · " : "") + "SID " + st.selectedSid)
          : "None";
      document.getElementById("dtSeg").textContent =
        (st.activeSegLabel || "—") + " · " + (st.playing ? "Playing" : "Paused");

      // Auto-follow Desktop Clip if enabled (only latch once clip exists in match library)
      const follow = document.getElementById("followDesktopToggle").checked;
      if (data.online && follow && st.clipId && st.clipId !== state.lastDesktopClip) {
        if (state.matches.some((m) => m.clipId === st.clipId)) {
          state.lastDesktopClip = st.clipId;
          if (st.clipId !== state.activeClipId) {
            selectMatch(st.clipId, true);
            toast("已跟随桌面端切换到比赛：" + st.clipId, "good");
          }
        }
      }
    } else {
      document.getElementById("dtClip").textContent = "—";
      document.getElementById("dtFrame").textContent = "—";
      document.getElementById("dtPlayer").textContent = "None";
      document.getElementById("dtSeg").textContent = "—";
    }

    const ack = data && data.ack ? data.ack : null;
    if (ack && ack.commandId) {
      const ackText = "ACK " + (ack.ok ? "✓" : "✗") + " " + ack.commandId + (ack.message ? " · " + ack.message : "");
      document.getElementById("dtAckLine").textContent = ackText;
      if (ack.commandId !== state.lastAckId) {
        state.lastAckId = ack.commandId;
      }
    }
    updateDesktopContextButtons(st, Boolean(data && (data.online || data.status === "standby")));
  }

  function updateDesktopContextButtons(st, isDesktopActive) {
    const segBtn = document.getElementById("btnAnalyzeContextSegment");
    const plBtn = document.getElementById("btnAnalyzeContextPlayer");
    if (!segBtn || !plBtn || state.analyzingContext) return;
    const bridgeLive = Boolean(isDesktopActive);
    const hasClip = bridgeLive && Boolean(st && typeof st.clipId === "string" && st.clipId.trim() !== "");
    const hasPlayer = hasClip && (
      (typeof st.selectedSid === "number" && st.selectedSid >= 0) ||
      (st.selectedJersey !== undefined && st.selectedJersey !== null && String(st.selectedJersey).trim() !== "")
    );
    segBtn.disabled = !hasClip;
    segBtn.title = hasClip
      ? ("分析桌面当前帧所在回合与 1600×900 证据图 (" + st.clipId + " #" + (st.frameIndex ?? 0) + ")")
      : "桌面端未连接或已离线 · MiniProject.exe offline or no active clip";
    plBtn.disabled = !hasPlayer;
    plBtn.title = hasPlayer
      ? ("生成当前桌面选中球员的完整球探与 On/Off 报告 (" + (st.selectedJersey ? "#" + st.selectedJersey + " " : "") + "SID " + st.selectedSid + ")")
      : (hasClip
          ? "请先在桌面端点击选中一名球员 · Select a player in MiniProject.exe first"
          : "桌面端未连接或已离线 · MiniProject.exe offline");
  }

  async function runDesktopContextAnalysis(mode) {
    if (state.analyzingContext) return;
    const segBtn = document.getElementById("btnAnalyzeContextSegment");
    const plBtn = document.getElementById("btnAnalyzeContextPlayer");
    const btn = mode === "player" ? plBtn : segBtn;
    const origText = btn ? btn.textContent : "";
    state.analyzingContext = true;
    if (segBtn) segBtn.disabled = true;
    if (plBtn) plBtn.disabled = true;
    if (btn) {
      btn.textContent = mode === "player" ? "⏳ 分析球员中..." : "⏳ 分析回合中...";
    }
    try {
      const res = await apiJson("/api/desktop/analyze-context", {
        method: "POST",
        body: { mode: mode, render_card: true }
      });
      if (res.quality && state.activeMatch && (!res.clip_id || res.clip_id === state.activeClipId)) {
        state.activeMatch.trustedPct = res.quality.trustedPct;
        state.activeMatch.resolvedBallCovPct = res.quality.resolvedBallCovPct;
        updateHeaderFromMatch(state.activeMatch);
      }
      appendFeedEntry({
        kind: "assistant",
        mode: res.mode || ("desktop_context_" + mode),
        title: res.title || (mode === "player" ? "Desktop Player Context" : "Desktop Segment Context"),
        clipId: res.clip_id || state.activeClipId,
        markdown: res.assistant_markdown || "",
        charts: res.charts || [],
        tables: res.tables || [],
        citations: res.citations || [],
        cards: res.cards || [],
        exports: res.exports || [],
        toolTrace: res.tool_trace || [],
        quality: res.quality || null
      });
      if (res.card_warning) {
        toast("回合数据已生成，但 1600×900 证据图跳过：" + res.card_warning, "warn");
      }
    } catch (err) {
      toast("桌面上下文分析失败：" + err.message, "danger");
    } finally {
      state.analyzingContext = false;
      if (btn) btn.textContent = origText;
      const dt = state.desktop;
      updateDesktopContextButtons(
        dt && dt.state ? dt.state : null,
        Boolean(dt && (dt.online || dt.status === "standby"))
      );
    }
  }

  async function pollDesktopLoop() {
    try {
      const data = await apiJson("/api/desktop/state");
      renderDesktopState(data);
    } catch (_) {
      renderDesktopState({ online: false, status: "offline", state: null, ack: null });
    } finally {
      const delay = document.hidden ? 2500 : 1000;
      state.pollTimer = setTimeout(pollDesktopLoop, delay);
    }
  }

  // Local Model Panel (UI Shell Ready · Backend Deferred)
  function getEffectiveModelId() {
    const sel = document.getElementById("modelSelect").value;
    if (sel === "__custom__") {
      return document.getElementById("customModelInput").value.trim() || "custom-model";
    }
    return sel;
  }

  function updateModelHintAndChip() {
    const rt = document.getElementById("modelRuntime").value;
    const modelId = getEffectiveModelId();
    const rtPreset = state.runtimePresets[rt] || {};
    const rtLabel = rtPreset.label || rt;
    document.getElementById("activeModelChip").textContent =
      rtLabel + " · " + modelId + " [UI Preview]";

    const rec = state.recommendedModels.find((m) => m.id === modelId);
    const pros = (rec && rec.pros) ? rec.pros : (rtPreset.pros || []);
    const cons = (rec && rec.cons) ? rec.cons : (rtPreset.cons || []);
    const vramLine = rec ? ("显存参考: " + esc(rec.vram_label || (rec.vram_gb + " GB VRAM"))) : "自定义模型 (请确认本地显存余量)";
    const desc = rtPreset.description_zh || rtPreset.description || "";
    const prosHtml = Array.isArray(pros) && pros.length
      ? '<div class="hint-pro">+ ' + esc(pros.join("；")) + "</div>"
      : (typeof pros === "string" && pros ? '<div class="hint-pro">+ ' + esc(pros) + "</div>" : "");
    const consHtml = Array.isArray(cons) && cons.length
      ? '<div class="hint-con">- ' + esc(cons.join("；")) + "</div>"
      : (typeof cons === "string" && cons ? '<div class="hint-con">- ' + esc(cons) + "</div>" : "");

    document.getElementById("modelHintBox").innerHTML =
      "<div><strong>" + esc(rtLabel) + "</strong> · " + vramLine + "</div>" +
      (desc ? '<div style="color:var(--muted);margin:2px 0;">' + esc(desc) + "</div>" : "") +
      prosHtml + consHtml;
  }

  function applyModelConfigToUi(cfg) {
    if (!cfg) return;
    state.modelConfig = Object.assign({}, state.modelConfig, cfg);
    const rtSel = document.getElementById("modelRuntime");
    if (cfg.runtime && state.runtimePresets[cfg.runtime]) {
      rtSel.value = cfg.runtime;
    }
    const modelSel = document.getElementById("modelSelect");
    const known = Array.from(modelSel.options).map((o) => o.value);
    if (cfg.model && known.includes(cfg.model)) {
      modelSel.value = cfg.model;
      document.getElementById("customModelWrap").style.display = "none";
    } else if (cfg.model) {
      modelSel.value = "__custom__";
      document.getElementById("customModelWrap").style.display = "";
      document.getElementById("customModelInput").value = cfg.model;
    }
    if (cfg.base_url) document.getElementById("modelBaseUrl").value = cfg.base_url;
    const temp = typeof cfg.temperature === "number" ? cfg.temperature : 0.2;
    document.getElementById("modelTemp").value = String(temp);
    document.getElementById("modelTempVal").textContent = temp.toFixed(2);
    const steps = typeof cfg.max_tool_steps === "number" ? cfg.max_tool_steps : 5;
    document.getElementById("modelMaxSteps").value = String(steps);
    document.getElementById("modelMaxStepsVal").textContent = String(steps);
    updateModelHintAndChip();
  }

  async function loadModelConfig() {
    try {
      const data = await apiJson("/api/model/config");
      state.runtimePresets = data.runtimePresets || {};
      state.recommendedModels = Array.isArray(data.recommendedModels) ? data.recommendedModels : [];
      state.presetCatalog = Array.isArray(data.presets) ? data.presets : [];

      const rtSel = document.getElementById("modelRuntime");
      const rtKeys = Object.keys(state.runtimePresets);
      if (rtKeys.length > 0) {
        rtSel.innerHTML = rtKeys.map((k) => {
          const p = state.runtimePresets[k];
          return '<option value="' + esc(k) + '">' + esc(p.label || k) + "</option>";
        }).join("");
      }
      const mSel = document.getElementById("modelSelect");
      if (state.recommendedModels.length > 0) {
        mSel.innerHTML = state.recommendedModels.map((m) => {
          const lbl = m.label || (m.id + (m.vram_label ? " (" + m.vram_label + ")" : ""));
          return '<option value="' + esc(m.id) + '">' + esc(lbl) + "</option>";
        }).join("") + '<option value="__custom__">Custom (自定义模型)</option>';
      }
      applyModelConfigToUi(data.config);
    } catch (err) {
      toast("加载模型配置失败：" + err.message, "danger");
    }
  }

  function collectModelConfigFromUi() {
    return {
      runtime: document.getElementById("modelRuntime").value,
      model: getEffectiveModelId(),
      base_url: document.getElementById("modelBaseUrl").value.trim(),
      temperature: parseFloat(document.getElementById("modelTemp").value),
      max_tool_steps: parseInt(document.getElementById("modelMaxSteps").value, 10)
    };
  }

  async function saveModelConfig() {
    try {
      const cfg = collectModelConfigFromUi();
      const res = await apiJson("/api/model/config", { method: "POST", body: cfg });
      applyModelConfigToUi(res.config);
      toast("本地模型 UI 配置已保存（推理后端暂未接入）", "good");
    } catch (err) {
      toast("保存模型配置失败：" + err.message, "danger");
    }
  }

  async function sendChat() {
    const input = document.getElementById("chatInput");
    const msg = input.value.trim();
    if (!msg) return;
    input.value = "";
    appendFeedEntry({ kind: "user", text: msg, clipId: state.activeClipId });
    try {
      const res = await apiJson("/api/chat", {
        method: "POST",
        body: {
          clip_id: state.activeClipId || null,
          message: msg,
          model_config: collectModelConfigFromUi()
        }
      });
      appendFeedEntry({
        kind: "assistant",
        mode: res.mode || "ui_preview_deferred",
        title: "Local Model Preview",
        clipId: res.clip_id || state.activeClipId,
        markdown: res.assistant_markdown || "",
        charts: res.charts || [],
        tables: res.tables || [],
        citations: res.citations || [],
        cards: res.cards || [],
        toolTrace: res.tool_trace || [],
        plannedTools: res.planned_tools || [],
        recommendedPresets: res.recommended_presets || [],
        compactSnapshotBytes: res.compact_snapshot_bytes,
        quality: res.quality || null
      });
    } catch (err) {
      toast("对话预览请求失败：" + err.message, "danger");
    }
  }

  // Lightbox
  function openLightbox(src, caption, clipId, frame) {
    const lb = document.getElementById("lightbox");
    document.getElementById("lightboxImg").src = src;
    document.getElementById("lightboxCaption").textContent = caption;
    state.lightboxMeta = { clipId, frame: parseInt(frame, 10) };
    lb.classList.add("open");
  }
  function closeLightbox() {
    document.getElementById("lightbox").classList.remove("open");
    document.getElementById("lightboxImg").src = "";
    state.lightboxMeta = null;
  }

  // Wire Event Listeners (zero inline onclick handlers)
  function bindEvents() {
    document.getElementById("matchSelect").addEventListener("change", (e) => {
      selectMatch(e.target.value, false);
    });
    document.getElementById("matchSearchInput").addEventListener("input", () => {
      renderMatchSelectOptions(state.activeClipId);
    });
    document.getElementById("btnReloadMatches").addEventListener("click", () => {
      loadMatches(state.activeClipId);
    });
    document.getElementById("btnExportStats").addEventListener("click", exportActiveMatch);
    document.getElementById("btnExportMissing").addEventListener("click", exportMissingMatches);
    document.getElementById("btnReloadBookmarks").addEventListener("click", loadBookmarksForActiveMatch);

    document.getElementById("btnPlayPause").addEventListener("click", () => {
      sendDesktopCommand({ action: "play_pause" }, "切换播放/暂停");
    });
    document.getElementById("btnSyncClip").addEventListener("click", () => {
      if (!state.activeClipId) { toast("请先选择一场比赛", "warn"); return; }
      sendDesktopCommand({ action: "switch_clip", clipId: state.activeClipId }, "桌面切换比赛 " + state.activeClipId);
    });
    document.getElementById("btnAnalyzeContextSegment").addEventListener("click", () => {
      runDesktopContextAnalysis("segment");
    });
    document.getElementById("btnAnalyzeContextPlayer").addEventListener("click", () => {
      runDesktopContextAnalysis("player");
    });

    document.getElementById("followDesktopToggle").addEventListener("change", (e) => {
      if (e.target.checked) {
        state.lastDesktopClip = "";
        if (state.desktop) renderDesktopState(state.desktop);
      }
    });
    document.getElementById("btnRunOnOff").addEventListener("click", () => {
      const manual = document.getElementById("onOffJerseyInput").value.trim();
      const picked = document.getElementById("onOffPlayerSelect").value.trim();
      const target = manual || picked;
      if (!target) {
        toast("请选择球员或输入球衣号", "warn");
        return;
      }
      runPreset("player_on_off", { player: target });
    });

    document.getElementById("modelRuntime").addEventListener("change", (e) => {
      const preset = state.runtimePresets[e.target.value];
      if (preset && preset.default_base_url) {
        document.getElementById("modelBaseUrl").value = preset.default_base_url;
      }
      updateModelHintAndChip();
    });
    document.getElementById("modelSelect").addEventListener("change", (e) => {
      document.getElementById("customModelWrap").style.display = e.target.value === "__custom__" ? "" : "none";
      updateModelHintAndChip();
    });
    document.getElementById("customModelInput").addEventListener("input", updateModelHintAndChip);
    document.getElementById("modelTemp").addEventListener("input", (e) => {
      document.getElementById("modelTempVal").textContent = parseFloat(e.target.value).toFixed(2);
    });
    document.getElementById("modelMaxSteps").addEventListener("input", (e) => {
      document.getElementById("modelMaxStepsVal").textContent = e.target.value;
    });
    document.getElementById("btnSaveModelCfg").addEventListener("click", saveModelConfig);

    document.getElementById("btnSendChat").addEventListener("click", sendChat);
    document.getElementById("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChat();
      }
    });

    document.getElementById("btnClearFeed").addEventListener("click", () => {
      const feed = document.getElementById("feed");
      const welcome = document.getElementById("welcomeCard");
      Array.from(feed.querySelectorAll(".entry")).forEach((el) => el.remove());
      if (welcome) welcome.style.display = "";
      state.feedCount = 0;
      const fcEl = document.getElementById("feedCountBadge");
      if (fcEl) fcEl.textContent = "0";
    });

    // Delegated clicks for tabs, team filters, sortable headers, presets, citations, cards, select-player, lightbox
    document.body.addEventListener("click", (e) => {
      const tabBtn = e.target.closest("[data-tab]");
      if (tabBtn) {
        switchStudioTab(tabBtn.getAttribute("data-tab"));
        return;
      }
      const tabJump = e.target.closest("[data-tab-jump]");
      if (tabJump) {
        switchStudioTab(tabJump.getAttribute("data-tab-jump"));
        return;
      }
      const lbBtn = e.target.closest("[data-lb-team]");
      if (lbBtn) {
        state.lbTeamFilter = lbBtn.getAttribute("data-lb-team") || "ALL";
        renderStudioLeaderboard();
        return;
      }
      const sortTh = e.target.closest("th.sortable-th");
      if (sortTh) {
        sortDataTable(sortTh);
        return;
      }
      const presetBtn = e.target.closest("[data-preset]");
      if (presetBtn) {
        runPreset(presetBtn.getAttribute("data-preset"), {});
        return;
      }
      const actionEl = e.target.closest("[data-action]");
      if (!actionEl) return;
      const act = actionEl.getAttribute("data-action");
      if (act === "jump-frame") {
        const clipId = actionEl.getAttribute("data-clip") || state.activeClipId;
        const frame = parseInt(actionEl.getAttribute("data-frame") || "0", 10);
        const sidRaw = actionEl.getAttribute("data-sid");
        const cmd = { action: "seek", clipId: clipId, frameIndex: frame, pause: true };
        if (sidRaw !== null && sidRaw !== "" && !Number.isNaN(parseInt(sidRaw, 10))) {
          cmd.selectSid = parseInt(sidRaw, 10);
        }
        sendDesktopCommand(cmd, "跳转至帧 #" + frame);
      } else if (act === "select-player") {
        const sid = parseInt(actionEl.getAttribute("data-sid") || "-1", 10);
        const clipId = actionEl.getAttribute("data-clip") || state.activeClipId;
        const cmd = { action: "select_player", selectSid: sid };
        if (clipId) cmd.clipId = clipId;
        sendDesktopCommand(cmd, "桌面选中球员 SID " + sid);
      } else if (act === "render-card") {
        renderEvidenceCardForChip(actionEl);
      } else if (act === "export-html") {
        exportHtmlReportForActiveMatch(actionEl);
      } else if (act === "export-clip") {
        exportClipForChip(actionEl);
      } else if (act === "trigger-export-active") {
        exportActiveMatch();
      } else if (act === "open-lightbox") {
        const src = safeLocalUrl(actionEl.getAttribute("data-src") || "", "/api/card/");
        if (src) {
          openLightbox(
            src,
            actionEl.getAttribute("data-caption") || "",
            actionEl.getAttribute("data-clip") || "",
            actionEl.getAttribute("data-frame") || "0"
          );
        }
      }
    });

    document.body.addEventListener("input", (e) => {
      const filterInp = e.target.closest("input.table-filter-input");
      if (filterInp) {
        filterDataTable(filterInp);
      }
    });

    document.getElementById("lightboxCloseBtn").addEventListener("click", closeLightbox);
    document.getElementById("lightbox").addEventListener("click", (e) => {
      if (e.target.id === "lightbox") closeLightbox();
    });
    document.getElementById("lightboxJumpBtn").addEventListener("click", () => {
      if (state.lightboxMeta && state.lightboxMeta.clipId) {
        sendDesktopCommand(
          { action: "seek", clipId: state.lightboxMeta.clipId, frameIndex: state.lightboxMeta.frame, pause: true },
          "跳转至帧 #" + state.lightboxMeta.frame
        );
      }
    });
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
      const isTyping = tag === "input" || tag === "textarea" || tag === "select";
      if (e.key === "Escape") {
        closeLightbox();
        if (isTyping && e.target && typeof e.target.blur === "function") e.target.blur();
        return;
      }
      if (isTyping || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "/") {
        e.preventDefault();
        const searchEl = document.getElementById("matchSearchInput");
        if (searchEl) { searchEl.focus(); searchEl.select(); }
      } else if (e.key === "1") {
        switchStudioTab("overview");
      } else if (e.key === "2") {
        switchStudioTab("leaderboard");
      } else if (e.key === "3") {
        switchStudioTab("feed");
      } else if (e.key === "4") {
        switchStudioTab("possessions");
      }
    });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && state.pollTimer) {
        clearTimeout(state.pollTimer);
        pollDesktopLoop();
      }
    });
  }

  async function init() {
    bindEvents();
    const qTab = new URLSearchParams(window.location.search).get("tab");
    if (qTab) switchStudioTab(qTab);
    await Promise.all([loadModelConfig(), loadMatches("")]);
    pollDesktopLoop();
  }

  init();
})();
