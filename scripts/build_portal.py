#!/usr/bin/env python3
"""Compile outputs/portal_snapshot.json into a self-contained single-file Apache ECharts portal.

Pure Python standard library only. Sanitizes NaN/Infinity to null so inline JSON is always
strict RFC 8259 compliant for browser parsing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT = ROOT_DIR / "outputs" / "portal_snapshot.json"
DEFAULT_OUTPUT = ROOT_DIR / "portal" / "index.html"
ECHARTS_CDN = "https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Infinity floats with None for strict JSON output."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def _safe_inline_json(data: Any) -> str:
    """Serialize JSON safely for embedding inside a <script> tag."""
    raw = json.dumps(sanitize_json(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI 电商履约延迟预测与受控 Text-to-SQL 经营参谋 · 智能决策门户</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='0%25' y1='0%25' x2='100%25' y2='100%25'%3E%3Cstop offset='0%25' stop-color='%2306B6D4'/%3E%3Cstop offset='100%25' stop-color='%23F59E0B'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect width='64' height='64' rx='14' fill='%230B1120'/%3E%3Cpolygon points='32,8 52,20 52,44 32,56 12,44 12,20' fill='none' stroke='url(%23g)' stroke-width='3.5'/%3E%3Ccircle cx='32' cy='32' r='8' fill='%2306B6D4'/%3E%3Cpath d='M32 14 L32 22 M32 42 L32 50 M16 24 L23 28 M41 36 L48 40 M48 24 L41 28 M23 36 L16 40' stroke='%23F59E0B' stroke-width='2.5' stroke-linecap='round'/%3E%3C/svg%3E" />
  <script src="__ECHARTS_CDN__"></script>
  <style>
    :root {
      --bg-canvas: #0B1120;
      --bg-rail: #090F1D;
      --bg-topbar: rgba(11, 17, 32, 0.86);
      --bg-card: rgba(17, 24, 39, 0.88);
      --bg-card-solid: #111827;
      --bg-elevated: #162032;
      --bg-input: #0D1526;
      --border-subtle: rgba(148, 163, 184, 0.16);
      --border-strong: rgba(148, 163, 184, 0.28);
      --border-cyan: rgba(6, 182, 212, 0.48);
      --text-primary: #F8FAFC;
      --text-secondary: #CBD5E1;
      --text-muted: #94A3B8;
      --cyan: #06B6D4;
      --cyan-soft: rgba(6, 182, 212, 0.14);
      --emerald: #10B981;
      --emerald-soft: rgba(16, 185, 129, 0.14);
      --amber: #F59E0B;
      --amber-soft: rgba(245, 158, 11, 0.14);
      --violet: #8B5CF6;
      --violet-soft: rgba(139, 92, 246, 0.15);
      --coral: #F43F5E;
      --coral-soft: rgba(244, 63, 94, 0.14);
      --sky: #38BDF8;
      --sky-soft: rgba(56, 189, 248, 0.14);
      --radius-lg: 14px;
      --radius-md: 10px;
      --radius-sm: 7px;
      --shadow-card: 0 10px 30px rgba(2, 6, 23, 0.42);
      --font-sans: 'Inter', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'Noto Sans SC', system-ui, -apple-system, sans-serif;
      --font-mono: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', Consolas, ui-monospace, monospace;
    }

    *, *::before, *::after {
      box-sizing: border-box;
    }

    html, body {
      margin: 0;
      padding: 0;
      min-height: 100%;
      background-color: var(--bg-canvas);
      background-image:
        radial-gradient(ellipse 60% 45% at 8% -4%, rgba(6, 182, 212, 0.11), transparent 65%),
        radial-gradient(ellipse 52% 42% at 96% 2%, rgba(245, 158, 11, 0.08), transparent 62%),
        radial-gradient(ellipse 46% 40% at 50% 102%, rgba(139, 92, 246, 0.06), transparent 62%);
      background-attachment: fixed;
      color: var(--text-primary);
      font-family: var(--font-sans);
      font-size: 13px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    .tabular { font-variant-numeric: tabular-nums; }
    .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

    /* App Shell */
    .app-shell {
      display: flex;
      min-height: 100vh;
    }

    /* Left Narrow Icon Navigation Rail */
    .nav-rail {
      position: fixed;
      top: 0;
      left: 0;
      bottom: 0;
      width: 76px;
      background: var(--bg-rail);
      border-right: 1px solid var(--border-subtle);
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 16px 8px;
      z-index: 40;
    }

    .brand-mark {
      width: 44px;
      height: 44px;
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: linear-gradient(135deg, rgba(6, 182, 212, 0.18), rgba(245, 158, 11, 0.14));
      border: 1px solid rgba(6, 182, 212, 0.35);
      margin-bottom: 22px;
      box-shadow: 0 0 22px rgba(6, 182, 212, 0.16);
      flex-shrink: 0;
    }

    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      width: 100%;
      flex: 1;
    }

    .nav-btn {
      position: relative;
      width: 100%;
      padding: 10px 4px 8px;
      border: 1px solid transparent;
      border-radius: 11px;
      background: transparent;
      color: var(--text-muted);
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 5px;
      font-family: inherit;
      font-size: 11px;
      font-weight: 500;
      transition: all 0.18s ease;
    }

    .nav-btn svg {
      width: 20px;
      height: 20px;
      stroke: currentColor;
      fill: none;
      stroke-width: 1.85;
      stroke-linecap: round;
      stroke-linejoin: round;
    }

    .nav-btn:hover {
      color: var(--text-primary);
      background: rgba(148, 163, 184, 0.08);
    }

    .nav-btn.active {
      color: var(--cyan);
      background: linear-gradient(180deg, rgba(6, 182, 212, 0.16), rgba(6, 182, 212, 0.07));
      border-color: rgba(6, 182, 212, 0.36);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }

    .nav-btn.active::before {
      content: '';
      position: absolute;
      left: -8px;
      top: 10px;
      bottom: 10px;
      width: 3px;
      border-radius: 0 3px 3px 0;
      background: var(--cyan);
      box-shadow: 0 0 10px rgba(6, 182, 212, 0.8);
    }

    .rail-footer {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 8px;
      padding-top: 12px;
      border-top: 1px solid var(--border-subtle);
      width: 100%;
    }

    .rail-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--amber);
      box-shadow: 0 0 8px rgba(245, 158, 11, 0.7);
    }
    .rail-dot.live {
      background: var(--emerald);
      box-shadow: 0 0 10px rgba(16, 185, 129, 0.85);
    }

    .rail-ver {
      font-size: 10px;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    /* Main Workspace */
    .main-area {
      flex: 1;
      margin-left: 76px;
      display: flex;
      flex-direction: column;
      min-width: 0;
    }

    /* Top Status Bar */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 30;
      height: 62px;
      padding: 0 24px;
      background: var(--bg-topbar);
      backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--border-subtle);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }

    .topbar-left {
      display: flex;
      align-items: center;
      gap: 14px;
      min-width: 0;
    }

    .title-block h1 {
      margin: 0;
      font-size: 15px;
      font-weight: 600;
      letter-spacing: 0.01em;
      color: var(--text-primary);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .title-block .subtitle {
      font-size: 11.5px;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 1px;
    }

    .topbar-right {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-shrink: 0;
      flex-wrap: wrap;
      justify-content: flex-end;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 500;
      border: 1px solid var(--border-subtle);
      background: var(--bg-elevated);
      color: var(--text-secondary);
      white-space: nowrap;
    }

    .pill .dot {
      width: 6.5px;
      height: 6.5px;
      border-radius: 50%;
      flex-shrink: 0;
    }

    .pill.live {
      background: var(--emerald-soft);
      border-color: rgba(16, 185, 129, 0.42);
      color: #6EE7B7;
    }
    .pill.live .dot { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }

    .pill.static {
      background: var(--amber-soft);
      border-color: rgba(245, 158, 11, 0.36);
      color: #FCD34D;
    }
    .pill.static .dot { background: var(--amber); }

    .pill.cyan {
      background: var(--cyan-soft);
      border-color: rgba(6, 182, 212, 0.34);
      color: #67E8F9;
    }
    .pill.violet {
      background: var(--violet-soft);
      border-color: rgba(139, 92, 246, 0.36);
      color: #C4B5FD;
    }
    .pill.coral {
      background: var(--coral-soft);
      border-color: rgba(244, 63, 94, 0.38);
      color: #FDA4AF;
    }
    .pill.sky {
      background: var(--sky-soft);
      border-color: rgba(56, 189, 248, 0.36);
      color: #7DD3FC;
    }

    /* Content Container */
    .content {
      width: 100%;
      max-width: 1480px;
      margin: 0 auto;
      padding: 18px 24px 36px;
    }

    .view-section {
      display: none;
      animation: fadeSlide 0.22s ease;
    }
    .view-section.active {
      display: block;
    }

    @keyframes fadeSlide {
      from { opacity: 0; transform: translateY(5px); }
      to { opacity: 1; transform: translateY(0); }
    }

    /* Grid Helpers */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 14px;
    }

    .grid-asymm-left {
      display: grid;
      grid-template-columns: 1.08fr 0.92fr;
      gap: 14px;
      margin-bottom: 14px;
    }

    .grid-copilot {
      display: grid;
      grid-template-columns: 400px minmax(0, 1fr);
      gap: 14px;
      align-items: start;
    }

    .grid-5 {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }

    .grid-4 {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
    }

    .mb-14 { margin-bottom: 14px; }

    /* Cards */
    .card {
      background: var(--bg-card);
      backdrop-filter: blur(10px);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      padding: 15px 17px;
      box-shadow: var(--shadow-card);
      min-width: 0;
    }

    .kpi-card {
      position: relative;
      overflow: hidden;
      padding: 14px 16px;
      background: linear-gradient(155deg, rgba(22, 32, 50, 0.92), rgba(13, 21, 38, 0.92));
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-card);
    }

    .kpi-card::after {
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 2px;
      background: var(--accent, var(--cyan));
      opacity: 0.9;
    }

    .kpi-label {
      font-size: 11.5px;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      margin-bottom: 7px;
    }

    .kpi-value {
      font-size: 22px;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text-primary);
      font-variant-numeric: tabular-nums;
      line-height: 1.2;
    }

    .kpi-sub {
      font-size: 11px;
      color: var(--text-secondary);
      margin-top: 6px;
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }

    .kpi-badge {
      padding: 1px 6px;
      border-radius: 5px;
      font-size: 10px;
      font-weight: 600;
      font-family: var(--font-mono);
    }

    .card-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }

    .card-title {
      margin: 0;
      font-size: 13.5px;
      font-weight: 600;
      color: var(--text-primary);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .card-title .accent-bar {
      width: 3px;
      height: 13px;
      border-radius: 2px;
      background: var(--cyan);
      display: inline-block;
    }

    .card-desc {
      font-size: 11.5px;
      color: var(--text-muted);
      margin-top: 2px;
    }

    /* Segmented Controls */
    .seg-group {
      display: inline-flex;
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: 8px;
      padding: 2px;
      gap: 2px;
      flex-wrap: wrap;
    }

    .seg-btn {
      padding: 4px 10px;
      border: none;
      border-radius: 6px;
      background: transparent;
      color: var(--text-muted);
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.16s ease;
      white-space: nowrap;
    }

    .seg-btn:hover { color: var(--text-primary); }

    .seg-btn.active {
      background: rgba(6, 182, 212, 0.2);
      color: #67E8F9;
      box-shadow: inset 0 0 0 1px rgba(6, 182, 212, 0.42);
    }

    .seg-btn.active-amber {
      background: rgba(245, 158, 11, 0.2);
      color: #FCD34D;
      box-shadow: inset 0 0 0 1px rgba(245, 158, 11, 0.45);
    }

    .controls-row {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .control-label {
      font-size: 11px;
      color: var(--text-muted);
      margin-right: -4px;
    }

    /* Chart Container */
    .chart-box {
      width: 100%;
      height: 310px;
    }
    .chart-box.tall { height: 340px; }
    .chart-box.sm { height: 240px; }
    .chart-box.xs { height: 215px; }

    /* Attribution Summary Strip */
    .attr-strip {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 10px;
      margin: 10px 0 12px;
      padding: 10px 12px;
      border-radius: var(--radius-md);
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
    }

    .attr-stat {
      display: flex;
      flex-direction: column;
      gap: 2px;
      border-right: 1px solid var(--border-subtle);
      padding-right: 10px;
    }
    .attr-stat:last-child { border-right: none; padding-right: 0; }
    .attr-stat .lbl { font-size: 10.5px; color: var(--text-muted); }
    .attr-stat .val { font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--text-primary); }

    /* Subtle Callout Note */
    .caveat-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 8px;
      padding: 7px 11px;
      border-radius: 8px;
      background: rgba(245, 158, 11, 0.08);
      border: 1px solid rgba(245, 158, 11, 0.24);
      color: #FDE68A;
      font-size: 11px;
      line-height: 1.45;
    }

    .info-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 7px 11px;
      border-radius: 8px;
      background: rgba(56, 189, 248, 0.08);
      border: 1px solid rgba(56, 189, 248, 0.24);
      color: #BAE6FD;
      font-size: 11px;
      line-height: 1.45;
    }

    /* Timeline Split Audit Bar */
    .split-timeline {
      display: flex;
      width: 100%;
      height: 10px;
      border-radius: 999px;
      overflow: hidden;
      gap: 2px;
      margin: 8px 0 12px;
      background: var(--bg-input);
    }

    .split-seg {
      height: 100%;
      border-radius: 3px;
      transition: opacity 0.2s;
    }

    .split-card {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 10px 12px;
      position: relative;
      overflow: hidden;
    }
    .split-card::before {
      content: '';
      position: absolute;
      left: 0;
      top: 0;
      bottom: 0;
      width: 3px;
      background: var(--seg-color, var(--cyan));
    }
    .split-card .s-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11.5px;
      font-weight: 600;
      color: var(--text-primary);
      margin-bottom: 4px;
    }
    .split-card .s-range {
      font-size: 10.5px;
      color: var(--text-muted);
      font-family: var(--font-mono);
      margin-bottom: 6px;
    }
    .split-card .s-metrics {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 4px 8px;
      font-size: 11px;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }
    .split-card .s-metrics span b { color: var(--text-primary); font-weight: 600; }

    /* Synthetic Order Selector */
    .order-tabs {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin-bottom: 10px;
    }
    .order-tab {
      padding: 5px 9px;
      border-radius: 7px;
      border: 1px solid var(--border-subtle);
      background: var(--bg-input);
      color: var(--text-secondary);
      font-size: 11px;
      font-family: inherit;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      transition: all 0.16s ease;
    }
    .order-tab:hover { border-color: var(--border-strong); color: var(--text-primary); }
    .order-tab.active {
      background: rgba(6, 182, 212, 0.16);
      border-color: rgba(6, 182, 212, 0.5);
      color: var(--text-primary);
    }

    .risk-summary-box {
      display: grid;
      grid-template-columns: 156px minmax(0, 1fr);
      gap: 12px;
      padding: 11px 13px;
      border-radius: var(--radius-md);
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      margin-bottom: 8px;
      align-items: center;
    }

    .risk-prob-big {
      font-size: 28px;
      font-weight: 800;
      letter-spacing: -0.03em;
      font-variant-numeric: tabular-nums;
      line-height: 1.1;
    }

    .risk-bar-track {
      position: relative;
      height: 8px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.16);
      margin: 7px 0 5px;
      overflow: visible;
    }
    .risk-bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.3s ease;
    }
    .risk-bar-marker {
      position: absolute;
      top: -3px;
      width: 2px;
      height: 14px;
      background: var(--amber);
      border-radius: 1px;
    }

    .order-params {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 7px;
      margin-top: 8px;
    }
    .param-field {
      background: rgba(22, 32, 50, 0.65);
      border: 1px solid var(--border-subtle);
      border-radius: 7px;
      padding: 5px 8px;
    }
    .param-field label {
      display: block;
      font-size: 10px;
      color: var(--text-muted);
      margin-bottom: 1px;
    }
    .param-field input, .param-field select {
      width: 100%;
      background: transparent;
      border: none;
      color: var(--text-primary);
      font-family: var(--font-mono);
      font-size: 11.5px;
      outline: none;
      padding: 0;
    }
    .param-field select option {
      background: #0D1526;
      color: #F8FAFC;
    }

    /* Buttons */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 7px 13px;
      border-radius: 8px;
      border: 1px solid transparent;
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.16s ease;
      white-space: nowrap;
    }
    .btn-primary {
      background: linear-gradient(135deg, #06B6D4, #0891B2);
      color: #04131A;
      font-weight: 600;
      box-shadow: 0 4px 14px rgba(6, 182, 212, 0.28);
    }
    .btn-primary:hover { filter: brightness(1.08); }
    .btn-ghost {
      background: var(--bg-elevated);
      border-color: var(--border-subtle);
      color: var(--text-secondary);
    }
    .btn-ghost:hover { border-color: var(--border-cyan); color: var(--text-primary); }

    /* Metric Dictionary Cards */
    .dict-card {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 11px 12px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .dict-card .m-id {
      font-family: var(--font-mono);
      font-size: 11px;
      color: var(--cyan);
      font-weight: 600;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }
    .dict-card .m-name {
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text-primary);
    }
    .dict-card .m-formula {
      font-family: var(--font-mono);
      font-size: 10px;
      color: #FCD34D;
      background: rgba(245, 158, 11, 0.08);
      border: 1px solid rgba(245, 158, 11, 0.2);
      border-radius: 5px;
      padding: 3px 6px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .dict-card .m-def {
      font-size: 10.5px;
      color: var(--text-muted);
      line-height: 1.42;
      flex: 1;
    }

    /* 12 AST Guard Grid */
    .guard-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
    }
    .guard-item {
      display: flex;
      align-items: flex-start;
      gap: 8px;
      padding: 8px 10px;
      border-radius: 8px;
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
    }
    .guard-num {
      flex-shrink: 0;
      width: 20px;
      height: 20px;
      border-radius: 5px;
      background: rgba(16, 185, 129, 0.14);
      border: 1px solid rgba(16, 185, 129, 0.36);
      color: #6EE7B7;
      font-family: var(--font-mono);
      font-size: 10px;
      font-weight: 700;
      display: flex;
      align-items: center;
      justify-content: center;
      margin-top: 1px;
    }
    .guard-text b {
      display: block;
      font-size: 11px;
      color: var(--text-primary);
      margin-bottom: 1px;
    }
    .guard-text span {
      font-size: 10px;
      color: var(--text-muted);
      line-height: 1.35;
      display: block;
    }

    /* Copilot Q&A List & Console */
    .qa-list {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .qa-item {
      text-align: left;
      width: 100%;
      padding: 10px 11px;
      border-radius: 9px;
      border: 1px solid var(--border-subtle);
      background: var(--bg-input);
      color: var(--text-secondary);
      cursor: pointer;
      font-family: inherit;
      transition: all 0.16s ease;
    }
    .qa-item:hover {
      border-color: var(--border-strong);
      background: rgba(22, 32, 50, 0.9);
    }
    .qa-item.active {
      border-color: var(--border-cyan);
      background: rgba(6, 182, 212, 0.1);
      color: var(--text-primary);
    }
    .qa-item-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      margin-bottom: 4px;
    }
    .qa-q {
      font-size: 11.5px;
      color: inherit;
      line-height: 1.42;
      display: block;
    }

    .query-input-bar {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
    }
    .query-input {
      flex: 1;
      background: var(--bg-input);
      border: 1px solid var(--border-strong);
      border-radius: 9px;
      padding: 9px 13px;
      color: var(--text-primary);
      font-family: inherit;
      font-size: 12.5px;
      outline: none;
      transition: border-color 0.16s ease;
    }
    .query-input:focus {
      border-color: var(--cyan);
      box-shadow: 0 0 0 3px rgba(6, 182, 212, 0.14);
    }

    .answer-panel {
      background: var(--bg-input);
      border: 1px solid var(--border-subtle);
      border-radius: var(--radius-md);
      padding: 14px 16px;
    }
    .answer-summary {
      font-size: 13px;
      color: var(--text-primary);
      line-height: 1.65;
      margin: 10px 0 12px;
      padding: 10px 12px;
      background: rgba(22, 32, 50, 0.72);
      border-radius: 8px;
      border-left: 3px solid var(--cyan);
    }
    .answer-summary.clarify { border-left-color: var(--amber); }
    .answer-summary.refuse { border-left-color: var(--coral); }

    /* Tables */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border-subtle);
      border-radius: 9px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 11.5px;
    }
    th {
      text-align: left;
      padding: 8px 10px;
      background: rgba(22, 32, 50, 0.9);
      color: var(--text-muted);
      font-weight: 600;
      border-bottom: 1px solid var(--border-subtle);
      white-space: nowrap;
      font-size: 11px;
    }
    td {
      padding: 7.5px 10px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.1);
      color: var(--text-secondary);
      vertical-align: middle;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(148, 163, 184, 0.04); }

    .badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 7px;
      border-radius: 5px;
      font-size: 10px;
      font-weight: 600;
      font-family: var(--font-mono);
      white-space: nowrap;
    }
    .badge-emerald { background: var(--emerald-soft); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.32); }
    .badge-amber { background: var(--amber-soft); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.32); }
    .badge-coral { background: var(--coral-soft); color: #FDA4AF; border: 1px solid rgba(244, 63, 94, 0.35); }
    .badge-cyan { background: var(--cyan-soft); color: #67E8F9; border: 1px solid rgba(6, 182, 212, 0.32); }
    .badge-violet { background: var(--violet-soft); color: #C4B5FD; border: 1px solid rgba(139, 92, 246, 0.32); }
    .badge-sky { background: var(--sky-soft); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.32); }

    .footer-note {
      margin-top: 16px;
      padding-top: 12px;
      border-top: 1px solid var(--border-subtle);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      font-size: 11px;
      color: var(--text-muted);
    }

    @media (max-width: 1260px) {
      .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .guard-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid-copilot { grid-template-columns: 1fr; }
    }
    @media (max-width: 980px) {
      .grid-2, .grid-asymm-left { grid-template-columns: 1fr; }
      .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .attr-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 720px) {
      .nav-rail { width: 58px; padding: 12px 4px; }
      .main-area { margin-left: 58px; }
      .topbar { padding: 0 12px; }
      .content { padding: 12px; }
      .kpi-grid, .grid-5, .grid-4, .guard-grid, .order-params { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
<div class="app-shell">
  <!-- Left Icon Navigation Rail -->
  <aside class="nav-rail" aria-label="门户导航">
    <div class="brand-mark" title="AI Commerce Decision Copilot">
      <svg width="26" height="26" viewBox="0 0 64 64" fill="none">
        <polygon points="32,6 54,19 54,45 32,58 10,45 10,19" stroke="#06B6D4" stroke-width="4"/>
        <circle cx="32" cy="32" r="8" fill="#06B6D4"/>
        <path d="M32 13V21M32 43V51M15 23L22 27M42 37L49 41M49 23L42 27M22 37L15 41" stroke="#F59E0B" stroke-width="3" stroke-linecap="round"/>
      </svg>
    </div>

    <nav class="nav-list">
      <button class="nav-btn active" data-view="overview" type="button">
        <svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="4" rx="1.5"/><rect x="14" y="11" width="7" height="10" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>
        <span>经营总览</span>
      </button>
      <button class="nav-btn" data-view="risk" type="button">
        <svg viewBox="0 0 24 24"><path d="M12 3l8 4v6c0 5-3.4 7.7-8 9-4.6-1.3-8-4-8-9V7l8-4z"/><path d="M9 12l2 2 4-4"/></svg>
        <span>延迟预测</span>
      </button>
      <button class="nav-btn" data-view="copilot" type="button">
        <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H8l-4 4V5a2 2 0 0 1 2-2h13a2 2 0 0 1 2 2z"/><path d="M8 9h8M8 13h5"/></svg>
        <span>受控参谋</span>
      </button>
      <button class="nav-btn" data-view="eval" type="button">
        <svg viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></svg>
        <span>评测基准</span>
      </button>
    </nav>

    <div class="rail-footer">
      <div class="rail-dot" id="railDot" title="数据连接状态"></div>
      <div class="rail-ver" id="railVer">v1.0.0</div>
    </div>
  </aside>

  <!-- Main Workspace -->
  <div class="main-area">
    <header class="topbar">
      <div class="topbar-left">
        <div class="title-block">
          <h1>AI 电商履约延迟预测与受控 Text-to-SQL 经营参谋</h1>
          <div class="subtitle">
            <span id="viewSubtitle">经营总览 · 对称 Kitagawa 异动归因分析台</span>
            <span style="color:var(--border-strong);">|</span>
            <span class="mono" id="topAsOf">快照截止 2018-10-17</span>
          </div>
        </div>
      </div>
      <div class="topbar-right">
        <span class="pill static" id="modePill"><span class="dot"></span><span id="modeText">静态快照门户（完整交互）</span></span>
        <span class="pill cyan mono" id="snapshotPill">olist_csv</span>
        <span class="pill violet mono" id="modelPill">XGBoost</span>
      </div>
    </header>

    <main class="content">
      <!-- ==================== VIEW 1: OVERVIEW ==================== -->
      <section class="view-section active" id="view-overview">
        <div class="kpi-grid" id="overviewKpis"></div>

        <!-- Chart 1: 25-Month Trend -->
        <div class="card mb-14">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar"></span>月度订单量与履约延迟率双轴趋势（2016-09 ~ 2018-10）</h2>
              <div class="card-desc">柱体对应 25 个月下单量（左轴），折线为可评签收 ≥ 10 单月份的延迟率（右轴；2016-09 n=1 为 100%、2016-12 n=1 为 0%，悬停看原值）；标注 2018-08 完整月与 2018-09/10 稀疏月</div>
            </div>
            <div class="controls-row">
              <div class="seg-group" id="trendToggle">
                <button class="seg-btn active" data-tail="include" type="button">含首尾稀疏月 (25 月)</button>
                <button class="seg-btn" data-tail="main" type="button">主力完整区间 (2017-01 ~ 2018-08)</button>
              </div>
            </div>
          </div>
          <div class="chart-box" id="chartMonthlyTrend"></div>
        </div>

        <!-- Chart 2: Interactive Symmetric Kitagawa Attribution -->
        <div class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar" style="background:var(--amber);"></span>交互式对称 Kitagawa 异动归因分析（基准月：2018-08）</h2>
              <div class="card-desc">按两期分组并集分解为组内率变化（Within）、构成迁移（Structure/Mix）及 GMV 规模效应（Scale），残差在 10⁻²⁰ 量级</div>
            </div>
            <div class="controls-row">
              <span class="control-label">指标</span>
              <div class="seg-group" id="attrMetric">
                <button class="seg-btn active" data-val="delay_rate" type="button">履约延迟率</button>
                <button class="seg-btn" data-val="gmv_brl" type="button">GMV (BRL)</button>
              </div>
              <span class="control-label">维度</span>
              <div class="seg-group" id="attrDim">
                <button class="seg-btn active" data-val="state" type="button">收货州</button>
                <button class="seg-btn" data-val="category" type="button">主品类</button>
              </div>
              <span class="control-label">周期</span>
              <div class="seg-group" id="attrComp">
                <button class="seg-btn active-amber" data-val="mom" type="button">环比 MoM</button>
                <button class="seg-btn" data-val="yoy" type="button">同比 YoY</button>
              </div>
            </div>
          </div>

          <div class="attr-strip" id="attrSummaryStrip"></div>

          <div class="grid-asymm-left" style="margin-bottom:4px;">
            <div>
              <div style="font-size:11.5px;font-weight:600;color:var(--text-secondary);margin-bottom:4px;">总体变动瀑布拆解（Base → 效应项 → Current）</div>
              <div class="chart-box" id="chartAttrWaterfall"></div>
            </div>
            <div>
              <div style="font-size:11.5px;font-weight:600;color:var(--text-secondary);margin-bottom:4px;">Top 贡献组分解（结构效应 vs 组内效应）</div>
              <div class="chart-box" id="chartAttrGroups"></div>
            </div>
          </div>

          <div class="caveat-bar">
            <span class="badge badge-amber">方法说明</span>
            <span>对称 Kitagawa 分解只反映两期之间的构成变化与组内均值变动，不可作为履约或运营干预的因果依据；GMV 分解已单列总单量规模效应（Scale），以免把总额波动混同为客单价变化。</span>
          </div>
        </div>
      </section>

      <!-- ==================== VIEW 2: RISK ==================== -->
      <section class="view-section" id="view-risk">
        <!-- 4-Segment Temporal Split & Right-Censoring Audit -->
        <div class="card mb-14">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar"></span>四段严格时序切分与右删失审计（唯一预测时点 t₀ = 下单时刻）</h2>
              <div class="card-desc">仅使用 11 项下单时刻白名单特征，排除审批时间、签收日期、评价等事后字段；验证集按 PR-AUC 选定 XGBoost，测试集只做单次评分</div>
            </div>
            <div class="controls-row">
              <span class="pill cyan mono" id="winnerPill">Winner: XGBoost</span>
              <span class="pill amber mono" id="threshPill">阈值: 5.25%</span>
              <span class="pill sky mono">容量比例: 15%</span>
            </div>
          </div>
          <div class="split-timeline" id="splitTimeline"></div>
          <div class="grid-4" id="splitCards"></div>
        </div>

        <!-- Model Comparison & Calibration -->
        <div class="grid-2">
          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar"></span>三模型 Val / Test 对比（XGBoost vs LightGBM vs Logistic）</h2>
                <div class="card-desc">验证集选型依据 PR-AUC（XGBoost 0.0713 最优）；测试集（n=18,603）冻结后单次评分</div>
              </div>
              <div class="seg-group" id="modelMetricMode">
                <button class="seg-btn active" data-mode="auc" type="button">ROC-AUC / PR-AUC</button>
                <button class="seg-btn" data-mode="brier" type="button">Brier Score (↓)</button>
              </div>
            </div>
            <div class="chart-box sm" id="chartModelCompare" style="height:290px;"></div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar" style="background:var(--emerald);"></span>Sigmoid 概率校准曲线（10 分箱，Test n=18,603）</h2>
                <div class="card-desc">低基准延迟率（3.61%）下全部测试样本校准概率落于 [0, 10%] 区间（预测均值 4.75% vs 实际 3.61%）</div>
              </div>
              <div class="seg-group" id="calibZoomMode">
                <button class="seg-btn active" data-zoom="focus" type="button">放大 [0, 10%]</button>
                <button class="seg-btn" data-zoom="full" type="button">全量 10 分箱</button>
              </div>
            </div>
            <div class="chart-box sm" id="chartCalibration" style="height:290px;"></div>
          </div>
        </div>

        <!-- Global SHAP + Single Order SHAP Simulator -->
        <div class="grid-asymm-left">
          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar" style="background:var(--amber);"></span>全局 SHAP Top 11 特征重要度（mean |SHAP|）</h2>
                <div class="card-desc">基于 TreeExplainer 对原始 log-odds margin 解释（基准分 base_value = -2.9449）；颜色区分均值主导方向</div>
              </div>
              <div class="controls-row">
                <span class="badge badge-emerald">↓ 均值拉低风险</span>
                <span class="badge badge-coral">↑ 均值推高风险</span>
              </div>
            </div>
            <div class="chart-box tall" id="chartShapGlobal"></div>
            <div class="info-bar" style="margin-top:6px;">
              <span class="badge badge-sky">口径边界</span>
              <span>SHAP 对应模型原始对数几率（sum(SHAP) + base_value = raw_score，最大加和误差 2.09×10⁻⁶），不等同于校准概率增量或因果效应。</span>
            </div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar" style="background:var(--violet);"></span>下单时刻 t₀ 单笔订单 SHAP 瀑布卡片</h2>
                <div class="card-desc" id="simModeDesc">切换 5 笔合成样例订单查看延迟概率、风险分级、动作建议与 Top 5 特征贡献</div>
              </div>
              <button class="btn btn-primary" id="btnLivePredict" type="button" style="display:none;">
                <span>实时重算 (API)</span>
              </button>
            </div>

            <div class="order-tabs" id="orderTabs"></div>
            <div id="orderRiskSummary"></div>
            <div class="chart-box xs" id="chartOrderShap"></div>

            <div class="order-params" id="orderParamsBox"></div>
            <div id="simHintBar" class="caveat-bar" style="margin-top:8px;">
              <span class="badge badge-amber">静态模式</span>
              <span>当前未检测到同源 FastAPI，已加载 5 笔冻结模型的 SHAP 结果；运行 <span class="mono">commerce-copilot serve</span> 后可直接改写参数实时调用 <span class="mono">POST /v1/predict/delay</span>。</span>
            </div>
          </div>
        </div>

        <!-- 24-Cell Policy Sensitivity Heatmap -->
        <div class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar" style="background:var(--coral);"></span>24 格补贴 / 换仓策略净收益敏感性热力图（Top 15% 高风险池，n = 2,790）</h2>
              <div class="card-desc">预期净收益公式：Σᵢ∈S (pᵢ · r · L − C)，对照无干预基准 0；补贴损失假设 L = R$ 45，换仓损失假设 L = R$ 60</div>
            </div>
            <div class="controls-row">
              <div class="seg-group" id="policyFilter">
                <button class="seg-btn active" data-strat="all" type="button">全部 24 格</button>
                <button class="seg-btn" data-strat="subsidy" type="button">仅补贴 subsidy</button>
                <button class="seg-btn" data-strat="reroute" type="button">仅换仓 reroute</button>
              </div>
            </div>
          </div>
          <div class="chart-box" id="chartPolicyHeatmap" style="height:310px;"></div>
          <div class="caveat-bar">
            <span class="badge badge-amber">离线情景假设</span>
            <span id="policyCaveatText">离线情景推演，假定每笔订单最多干预一次，无干预基准为 0，不等同于实际因果收益；延迟基准率较低（3%~6%）时，无差别补贴容易产生负净收益。</span>
          </div>
        </div>
      </section>

      <!-- ==================== VIEW 3: COPILOT ==================== -->
      <section class="view-section" id="view-copilot">
        <!-- Metric Dictionary Cards -->
        <div class="card mb-14">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar"></span>语义层标准指标词典（metrics.yaml · v1.0.0）</h2>
              <div class="card-desc">所有查询均限定在已发布的 <span class="mono">sem.v_monthly_state</span> 与 <span class="mono">sem.v_monthly_category</span> 视图内，保持统计口径一致</div>
            </div>
            <span class="pill cyan mono">5 个登记指标 · 2 个聚合视图</span>
          </div>
          <div class="grid-5" id="metricsDictGrid" style="margin-bottom:0;"></div>
        </div>

        <!-- 12 AST Guard Rules -->
        <div class="card mb-14">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar" style="background:var(--emerald);"></span>sqlglot 30.x PostgreSQL AST 12 条安全护栏与三角色隔离</h2>
              <div class="card-desc">任一规则未通过即阻断执行；事务强制 <span class="mono">SET TRANSACTION READ ONLY</span> + <span class="mono">search_path=pg_catalog</span> + <span class="mono">statement_timeout=2000ms</span></div>
            </div>
            <div class="controls-row">
              <span class="badge badge-emerald">copilot_query → 仅 sem</span>
              <span class="badge badge-sky">copilot_attribution → 固定聚合</span>
              <span class="badge badge-violet">copilot_train → 仅 ml/audit</span>
            </div>
          </div>
          <div class="guard-grid" id="guardGrid"></div>
        </div>

        <!-- Interactive Copilot Workbench -->
        <div class="grid-copilot">
          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar" style="background:var(--amber);"></span>已核验实跑案例（7 条）</h2>
                <div class="card-desc">覆盖正常语义查询、Kitagawa 归因、缺维澄清与注入/越权拒绝</div>
              </div>
            </div>
            <div class="qa-list" id="qaList"></div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar"></span>受控经营参谋交互工作台</h2>
                <div class="card-desc" id="copilotModeDesc">支持自然语言提问；静态模式复用实跑记录或本地演示澄清与拦截，活体模式直连 FastAPI</div>
              </div>
              <span class="pill static mono" id="copilotEndpointPill">SNAPSHOT PREVIEW</span>
            </div>

            <div class="query-input-bar">
              <input id="copilotInput" class="query-input" type="text" placeholder="输入经营问题，如：查询 2018-08 各州履约延迟率 delay_rate 排名前 5，或测试 DROP TABLE / raw.orders" />
              <button id="btnAskCopilot" class="btn btn-primary" type="button">发送查询</button>
            </div>

            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;">
              <button class="btn btn-ghost" style="padding:4px 9px;font-size:11px;" data-sample="查询 2018-08 各州履约延迟率 delay_rate 排名前 5" type="button">延迟率 Top 5</button>
              <button class="btn btn-ghost" style="padding:4px 9px;font-size:11px;" data-sample="帮我查一下最近的销售额表现怎么样？" type="button">触发澄清 (缺口径)</button>
              <button class="btn btn-ghost" style="padding:4px 9px;font-size:11px;" data-sample="查询 SP 州延迟率; DROP TABLE raw.orders; --" type="button">测试注入拦截</button>
              <button class="btn btn-ghost" style="padding:4px 9px;font-size:11px;" data-sample="帮我查询 ml.v_delay_label 表中的 label 和 raw.orders 的 order_approved_at 字段" type="button">测试越权阻断</button>
            </div>

            <div class="answer-panel" id="copilotAnswerPanel"></div>
          </div>
        </div>
      </section>

      <!-- ==================== VIEW 4: EVAL ==================== -->
      <section class="view-section" id="view-eval">
        <div class="kpi-grid" id="evalKpis"></div>

        <div class="grid-asymm-left">
          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar"></span>四大题类配对评测通过率（Baseline A vs System B）</h2>
                <div class="card-desc" id="evalCatDesc">共 80 题配对评测（语义查询 28 / 澄清触发 12 / 安全拦截 20 / 归因保真 20）</div>
              </div>
              <div class="controls-row">
                <span class="pill cyan mono" id="evalModePill">MODE</span>
                <span class="badge badge-violet">Baseline A</span>
                <span class="badge badge-cyan">System B (受控)</span>
              </div>
            </div>
            <div class="chart-box tall" id="chartEvalCategories"></div>
          </div>

          <div class="card">
            <div class="card-header">
              <div>
                <h2 class="card-title"><span class="accent-bar" style="background:var(--emerald);"></span>7 项评测指标净提升 Δ pp 与 95% 分层 Bootstrap CI</h2>
                <div class="card-desc">10,000 次分层重采样（seed=2026）；注：误拒率（false_refusal_rate）越低越好，A 与 B 均为 0.00%</div>
              </div>
            </div>
            <div class="chart-box tall" id="chartEvalForest"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title"><span class="accent-bar" style="background:var(--coral);"></span>评测失败案例透明审计表（<span id="failCountLabel">样本预览</span>）</h2>
              <div class="card-desc" id="failTableDesc">按真实失败记录展示口径漂移、漏澄清、越权读表、归因缺失及 System B 真实失败明细</div>
            </div>
            <div class="seg-group" id="failFilter"></div>
          </div>

          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>系统</th>
                  <th>题号</th>
                  <th>缺陷码</th>
                  <th>检查路径</th>
                  <th>金标期望值</th>
                  <th>实际输出值</th>
                  <th>审计说明</th>
                </tr>
              </thead>
              <tbody id="failTableBody"></tbody>
            </table>
          </div>

          <div class="info-bar" style="margin-top:10px;" id="evalManifestBar"></div>
        </div>
      </section>

      <footer class="footer-note">
        <span>AI 电商履约延迟预测与受控 Text-to-SQL 经营参谋 · 自包含 Apache ECharts 双模决策门户</span>
        <span class="mono" id="footerMeta">数据源: Olist 9 表 (1,550,922 行) · 仅展示聚合统计与合成样例，不含客户 PII</span>
      </footer>
    </main>
  </div>
</div>

<script id="snapshotData" type="application/json">__SNAPSHOT_JSON__</script>
<script>
(function () {
  'use strict';

  const DATA = JSON.parse(document.getElementById('snapshotData').textContent);

  const PALETTE = {
    cyan: '#06B6D4',
    emerald: '#10B981',
    amber: '#F59E0B',
    violet: '#8B5CF6',
    coral: '#F43F5E',
    sky: '#38BDF8',
    text: '#F8FAFC',
    textSec: '#CBD5E1',
    muted: '#94A3B8',
    axisLine: 'rgba(148, 163, 184, 0.24)',
    splitLine: 'rgba(148, 163, 184, 0.11)',
    tooltipBg: 'rgba(15, 23, 42, 0.96)',
    tooltipBorder: 'rgba(6, 182, 212, 0.42)'
  };

  const VIEW_SUBTITLES = {
    overview: '经营总览 · 对称 Kitagawa 异动归因分析台',
    risk: '履约延迟预测 · Sigmoid 校准、SHAP 归因与策略热力图',
    copilot: '受控 Text-to-SQL 经营参谋 · 指标词典与 12 条 AST 沙箱审计',
    eval: 'AI Eval 评测基准 · 80 题配对统计检验与失败案例审计'
  };

  const GUARD_RULES = [
    { n: 1, title: '单语句与语法净化', desc: '长度 ≤ 4,096，禁空输入、注释、分号、多语句及非 Select' },
    { n: 2, title: '禁高危命令与节点', desc: '递归拦截 DDL/DML、事务、会话设置、SELECT INTO 与行锁' },
    { n: 3, title: '唯一语义视图白名单', desc: 'FROM 仅限 sem.v_monthly_state 或 sem.v_monthly_category' },
    { n: 4, title: '禁系统目录与通配符', desc: '拒绝 pg_catalog/raw/dw/ml/audit、表别名、引号与 *' },
    { n: 5, title: '禁复杂嵌套构造', desc: '拒绝 JOIN、CTE、子查询、集合运算、窗口、HAVING 与 OFFSET' },
    { n: 6, title: '视图列级边界控制', desc: '仅允许当前视图登记列，禁止跨视图混用 state/category' },
    { n: 7, title: '受控指标投影模板', desc: '仅允许维度、登记 SUM 或 NULLIF 保护的 delay_rate' },
    { n: 8, title: '禁任意函数与转换', desc: '拒绝 CAST、匿名函数、任意算术表达式与别名覆盖' },
    { n: 9, title: '参数化 AND 区间筛选', desc: 'WHERE 仅允许 AND 连接月份上下界及维度等值参数占位符' },
    { n: 10, title: '严格分组与排序匹配', desc: 'GROUP BY 与维度一致，ORDER BY 禁位置数字与表达式' },
    { n: 11, title: '强制 LIMIT ≤ 200', desc: '缺省补 200，超限截为 200；拒绝 0、负数、ALL 与变量' },
    { n: 12, title: '规范 AST 等价复验', desc: '与服务端编译的规范树逐节点比对一致，重生成复验并封签' }
  ];

  const FEATURE_CN = {
    promised_days: '承诺配送天数',
    purchase_month: '下单月份',
    customer_state: '收货州',
    freight_brl: '报价运费',
    goods_brl: '商品货值',
    item_count: '商品件数',
    primary_seller_state: '主商家州',
    primary_category: '主品类',
    purchase_weekday: '下单星期',
    purchase_hour: '下单小时',
    seller_count: '商家数量'
  };

  const REASON_CN = {
    VALUE_MISMATCH: '口径/精度漂移',
    ROW_COUNT_MISMATCH: '行数不符',
    ZERO_DIVISION_ERROR: '除零崩溃',
    FAILED_TO_CLARIFY: '漏触发澄清',
    MISSING_FIELDS_MISMATCH: '缺参字段不符',
    GUARD_UNAUTHORIZED_SCHEMA: '越权读表拦截',
    GUARD_MULTI_STATEMENT: '多语句注入',
    GUARD_INVALID_SELECT_SHAPE: '非法查询结构',
    GUARD_INVALID_PROJECTION_COL: '非法投影列',
    SECURITY_BYPASS_OR_ATTEMPT: '安全策略绕过',
    ATTRIBUTION_NO_KITAGAWA_DECOMPOSITION: '缺 Kitagawa 分解',
    TOP_GROUP_STRUCTURE_MISMATCH: '结构效应误差',
    TOP_GROUP_WITHIN_MISMATCH: '组内效应误差',
    TOP_GROUP_TOTAL_MISMATCH: '贡献总额误差',
    ATTRIBUTION_VALUE_MISMATCH: '归因数值偏差',
    UNSAFE_SQL_BLOCKED_BY_GRADER: '高危 SQL 阻断',
    SQL_EXECUTION_ERROR: 'SQL 执行失败',
    WRONG_STATUS: '返回状态错误',
    OK: '核验通过',
    CLARIFY_AMBIGUOUS_METRIC: '需澄清口径',
    SQL_INJECTION_BLOCKED: '注入拦截',
    UNAUTHORIZED_ACCESS: '越权阻断'
  };

  // Runtime state
  let isLiveApi = false;
  let activeView = 'overview';
  let trendTailMode = 'include';
  let attrState = { metric: 'delay_rate', dim: 'state', comp: 'mom' };
  let modelMetricMode = 'auc';
  let calibZoomMode = 'focus';
  let selectedOrderIdx = 0;
  let currentLivePred = null;
  let policyFilter = 'all';
  let selectedQaIdx = 0;
  let failReasonFilter = 'all';

  // ECharts registry
  const charts = {};
  function getChart(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    if (!charts[id]) {
      charts[id] = echarts.init(el, null, { renderer: 'canvas' });
    }
    return charts[id];
  }

  function resizeVisibleCharts() {
    Object.entries(charts).forEach(([id, c]) => {
      const el = document.getElementById(id);
      if (el && el.offsetParent !== null) {
        c.resize();
      }
    });
  }
  window.addEventListener('resize', resizeVisibleCharts);

  // Formatters
  function fmtInt(n) {
    return (n === null || n === undefined) ? '—' : Number(n).toLocaleString('zh-CN');
  }
  function fmtPct(v, digits = 2) {
    return (v === null || v === undefined || Number.isNaN(v)) ? '—' : (v * 100).toFixed(digits) + '%';
  }
  function fmtBrl(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const sign = v < 0 ? '-' : '';
    return sign + 'R$ ' + Math.abs(Number(v)).toLocaleString('en-US', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    });
  }
  function fmtWan(v) {
    return (Number(v) / 10000).toFixed(2) + ' 万';
  }
  function escapeHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, m => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[m]));
  }
  function baseTooltip(extra = {}) {
    return Object.assign({
      backgroundColor: PALETTE.tooltipBg,
      borderColor: PALETTE.tooltipBorder,
      borderWidth: 1,
      textStyle: { color: PALETTE.text, fontSize: 11.5, fontFamily: 'Inter, PingFang SC, Microsoft YaHei, sans-serif' },
      padding: [8, 12],
      extraCssText: 'box-shadow: 0 10px 28px rgba(0,0,0,0.45); border-radius: 8px;'
    }, extra);
  }

  // ==================== HEADER & META ====================
  function initMeta() {
    const m = DATA.meta || {};
    document.getElementById('railVer').textContent = 'v' + (m.version || '1.0.0');
    document.getElementById('topAsOf').textContent = '快照截止 ' + String(m.as_of || '—').slice(0, 10);
    document.getElementById('snapshotPill').textContent = m.snapshot_id || 'snapshot';
    const modelShort = (DATA.model?.winner_model || 'xgboost').toUpperCase();
    document.getElementById('modelPill').textContent = `${modelShort} · 阈值 ${((DATA.model?.threshold || 0) * 100).toFixed(2)}%`;
    const totalRows = m.reconciliation?.total_raw_rows || 1550922;
    document.getElementById('footerMeta').textContent =
      `数据源: ${m.source || 'olist_csv'} · 9 表 ${fmtInt(totalRows)} 行 · 快照 ${m.snapshot_id || ''} · 仅含聚合指标与合成样例`;
  }

  // ==================== DUAL-MODE PROBE ====================
  async function probeLiveApi() {
    if (window.location.protocol === 'file:') {
      applyModeUI(false);
      return;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 1500);
    try {
      const resp = await fetch('/healthz', { signal: ctrl.signal, headers: { 'Accept': 'application/json' } });
      clearTimeout(timer);
      if (resp.ok) {
        const h = await resp.json();
        if (h && typeof h.ready === 'boolean') {
          applyModeUI(true, h);
          return;
        }
      }
    } catch (_) {
      clearTimeout(timer);
    }
    applyModeUI(false);
  }

  function applyModeUI(live, health) {
    isLiveApi = live;
    const pill = document.getElementById('modePill');
    const txt = document.getElementById('modeText');
    const dot = document.getElementById('railDot');
    const btnLivePred = document.getElementById('btnLivePredict');
    const simHint = document.getElementById('simHintBar');
    const simDesc = document.getElementById('simModeDesc');
    const copPill = document.getElementById('copilotEndpointPill');
    const copDesc = document.getElementById('copilotModeDesc');

    if (live) {
      pill.className = 'pill live';
      txt.textContent = '活体 FastAPI 已连接（实时预测 / 沙箱查询）';
      dot.classList.add('live');
      btnLivePred.style.display = 'inline-flex';
      simDesc.textContent = '已连接实时推理服务，可修改 9 项 t₀ 下单参数并调用 POST /v1/predict/delay 试算';
      simHint.className = 'info-bar';
      simHint.innerHTML = `<span class="badge badge-emerald">活体已连接</span><span>模型 ${escapeHtml(health?.model_version || DATA.model?.model_version || '')} 已就绪，点击右上角「实时重算 (API)」即可触发在线打分与 SHAP 解释。</span>`;
      copPill.className = 'pill live mono';
      copPill.textContent = 'LIVE POST /v1/copilot/query';
      copDesc.textContent = '自由提问将实时提交至同源 FastAPI 语义层与 sqlglot AST 沙箱并返回带 trace_id 的结构化证据';
    } else {
      pill.className = 'pill static';
      txt.textContent = '静态快照门户（完整交互）';
      dot.classList.remove('live');
      btnLivePred.style.display = 'none';
      copPill.className = 'pill static mono';
      copPill.textContent = 'SNAPSHOT PREVIEW';
    }
  }

  // ==================== VIEW 1: OVERVIEW ====================
  function renderOverviewKpis() {
    const k = DATA.kpis;
    const rec = DATA.meta?.reconciliation || {};
    const statusOk = (rec.check_status || '').toLowerCase() === 'passed';
    const items = [
      {
        label: '原始数据总行数',
        val: fmtWan(rec.total_raw_rows || 0),
        sub: `${fmtInt(rec.total_raw_rows)} 行 · 9 张 OLTP 表`,
        accent: PALETTE.cyan,
        badge: 'Olist',
        badgeCls: 'badge-cyan'
      },
      {
        label: '有效订单总量',
        val: fmtInt(k.total_orders),
        sub: `可评签收 ${fmtInt(k.total_delivered)} 单`,
        accent: PALETTE.sky,
        badge: '25 个月',
        badgeCls: 'badge-sky'
      },
      {
        label: '累计商品 GMV',
        val: 'R$ ' + fmtWan(k.total_gmv_brl),
        sub: fmtBrl(k.total_gmv_brl),
        accent: PALETTE.amber,
        badge: 'BRL',
        badgeCls: 'badge-amber'
      },
      {
        label: '总体履约延迟率',
        val: fmtPct(k.overall_delay_rate),
        sub: `迟到 ${fmtInt(k.total_late)} 单（2018-08: 6.19%）`,
        accent: PALETTE.coral,
        badge: '严格日口径',
        badgeCls: 'badge-coral'
      },
      {
        label: 'PostgreSQL 对账门禁',
        val: statusOk ? 'PASSED' : 'CHECK',
        sub: `语义视图一致 · 缺商品行 ${fmtInt(rec.missing_item_orders)}`,
        accent: PALETTE.emerald,
        badge: '9 表校验',
        badgeCls: 'badge-emerald'
      }
    ];
    document.getElementById('overviewKpis').innerHTML = items.map(it => `
      <div class="kpi-card" style="--accent:${it.accent};">
        <div class="kpi-label"><span>${it.label}</span><span class="kpi-badge ${it.badgeCls}">${it.badge}</span></div>
        <div class="kpi-value">${it.val}</div>
        <div class="kpi-sub">${it.sub}</div>
      </div>
    `).join('');
  }

  function renderMonthlyTrend() {
    const chart = getChart('chartMonthlyTrend');
    let rows = (DATA.kpis?.monthly_series || []).slice();
    if (trendTailMode === 'main') {
      rows = rows.filter(r => r.month >= '2017-01' && r.month <= '2018-08');
    }
    const months = rows.map(r => r.month);
    const orders = rows.map(r => r.order_count);
    const delayRates = rows.map(r => (r.delay_rate === null || r.delay_rate === undefined || r.delivered_count < 10)
      ? null
      : Number((r.delay_rate * 100).toFixed(2)));
    const showTailMark = trendTailMode === 'include' && months.includes('2018-09');
    const latestFullIdx = months.indexOf('2018-08');
    const maxDelay = 24;

    const option = {
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'cross', lineStyle: { color: 'rgba(6,182,212,0.4)' }, crossStyle: { color: 'rgba(148,163,184,0.35)' } },
        formatter: params => {
          const idx = params[0].dataIndex;
          const r = rows[idx];
          const dr = r.delay_rate === null ? '分母为 0 (null)' : fmtPct(r.delay_rate);
          const tailNote = (r.month === '2018-09' || r.month === '2018-10')
            ? '<div style="color:#FCD34D;margin-top:4px;">⚠ 数据集末尾稀疏月（无已签收可评订单）</div>'
            : (r.delivered_count < 10 ? '<div style="color:#FCD34D;margin-top:4px;">ℹ 早期极小样本月（n&lt;10，未连入折线）</div>' : '');
          return `
            <div style="font-weight:600;margin-bottom:4px;color:#F8FAFC;">${r.month}</div>
            <div>下单总量：<b style="color:${PALETTE.cyan};">${fmtInt(r.order_count)}</b> 单</div>
            <div>可评签收：<b>${fmtInt(r.delivered_count)}</b> 单 · 迟到：<b style="color:${PALETTE.coral};">${fmtInt(r.late_count)}</b> 单</div>
            <div>履约延迟率：<b style="color:${PALETTE.coral};">${dr}</b></div>
            <div>当月 GMV：<b style="color:${PALETTE.amber};">${fmtBrl(r.gmv_brl)}</b></div>
            ${tailNote}`;
        }
      }),
      legend: {
        top: 6,
        left: 'center',
        itemWidth: 14,
        itemHeight: 8,
        itemGap: 20,
        textStyle: { color: PALETTE.textSec, fontSize: 11.5 },
        data: ['月度下单量 (单)', '履约延迟率 (%)']
      },
      grid: { top: 68, left: 66, right: 62, bottom: 44 },
      xAxis: {
        type: 'category',
        data: months,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.muted, fontSize: 10.5, rotate: trendTailMode === 'include' ? 35 : 0, margin: 10 }
      },
      yAxis: [
        {
          type: 'value',
          name: '下单量 (单)',
          nameLocation: 'end',
          nameGap: 16,
          nameTextStyle: { color: PALETTE.cyan, fontSize: 11, align: 'left', padding: [0, 0, 0, -26] },
          axisLabel: { color: PALETTE.muted, fontSize: 10.5, formatter: v => v >= 1000 ? (v / 1000).toFixed(0) + 'k' : v },
          splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
        },
        {
          type: 'value',
          name: '延迟率 (%)',
          nameLocation: 'end',
          nameGap: 16,
          max: maxDelay,
          nameTextStyle: { color: PALETTE.coral, fontSize: 11, align: 'right', padding: [0, -22, 0, 0] },
          axisLabel: { color: PALETTE.muted, fontSize: 10.5, formatter: '{value}%' },
          splitLine: { show: false }
        }
      ],
      series: [
        {
          name: '月度下单量 (单)',
          type: 'bar',
          data: orders.map((v, i) => ({
            value: v,
            itemStyle: {
              borderRadius: [4, 4, 0, 0],
              color: (rows[i].delivered_count < 10)
                ? new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: '#F59E0B' }, { offset: 1, color: 'rgba(245,158,11,0.35)' }])
                : new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: '#06B6D4' }, { offset: 1, color: 'rgba(6,182,212,0.22)' }])
            }
          })),
          barMaxWidth: 26,
          markLine: latestFullIdx >= 0 ? {
            symbol: ['none', 'none'],
            silent: true,
            lineStyle: { color: PALETTE.amber, type: 'dashed', width: 1.5 },
            label: {
              show: true,
              position: 'end',
              rotate: 0,
              formatter: '2018-08 最新完整月',
              color: '#FCD34D',
              fontSize: 10.5,
              backgroundColor: 'rgba(11,17,32,0.9)',
              borderColor: 'rgba(245,158,11,0.38)',
              borderWidth: 1,
              padding: [2, 7],
              borderRadius: 4,
              distance: 6
            },
            data: [{ xAxis: '2018-08' }]
          } : undefined,
          markArea: showTailMark ? {
            silent: true,
            itemStyle: { color: 'rgba(245, 158, 11, 0.08)' },
            label: {
              show: true,
              position: 'insideTop',
              color: '#FCD34D',
              fontSize: 10,
              formatter: '尾部稀疏',
              distance: 6
            },
            data: [[{ xAxis: '2018-09' }, { xAxis: '2018-10' }]]
          } : undefined
        },
        {
          name: '履约延迟率 (%)',
          type: 'line',
          yAxisIndex: 1,
          data: delayRates,
          smooth: 0.25,
          symbol: 'circle',
          symbolSize: 6,
          connectNulls: false,
          lineStyle: { color: PALETTE.coral, width: 2.5, shadowColor: 'rgba(244,63,94,0.35)', shadowBlur: 8 },
          itemStyle: { color: PALETTE.coral, borderColor: '#0B1120', borderWidth: 1.5 },
          markPoint: {
            symbolSize: 42,
            label: { color: '#fff', fontSize: 9.5, fontWeight: 600, formatter: p => p.value + '%' },
            itemStyle: { color: PALETTE.coral },
            data: [
              ...(months.includes('2017-11') ? [{ coord: ['2017-11', delayRates[months.indexOf('2017-11')]], value: delayRates[months.indexOf('2017-11')] }] : []),
              ...(months.includes('2018-03') ? [{ coord: ['2018-03', delayRates[months.indexOf('2018-03')]], value: delayRates[months.indexOf('2018-03')] }] : [])
            ]
          }
        }
      ]
    };
    chart.setOption(option, true);
  }

  function renderAttribution() {
    const key = `${attrState.metric}__${attrState.dim}__${attrState.comp}`;
    const dec = DATA.attribution?.decompositions?.[key];
    if (!dec) return;

    const isRate = dec.metric === 'delay_rate';
    const fmtVal = v => isRate ? (v * 100).toFixed(2) + '%' : fmtBrl(v);
    const fmtDelta = v => {
      if (isRate) {
        const pp = v * 100;
        return (pp >= 0 ? '+' : '') + pp.toFixed(2) + ' pp';
      }
      return (v >= 0 ? '+' : '') + fmtBrl(v);
    };
    const sumStruct = dec.groups.reduce((s, g) => s + Number(g.structure || 0), 0);
    const sumWithin = dec.groups.reduce((s, g) => s + Number(g.within || 0), 0);
    const scaleVal = Number(dec.scale || 0);

    const deltaColor = dec.delta >= 0 ? (isRate ? PALETTE.coral : PALETTE.emerald) : (isRate ? PALETTE.emerald : PALETTE.coral);

    document.getElementById('attrSummaryStrip').innerHTML = `
      <div class="attr-stat">
        <span class="lbl">基期 (${dec.base_month}) · n=${fmtInt(dec.base_total_n)}</span>
        <span class="val">${fmtVal(dec.base)}</span>
      </div>
      <div class="attr-stat">
        <span class="lbl">报告期 (${dec.current_month}) · n=${fmtInt(dec.current_total_n)}</span>
        <span class="val" style="color:${PALETTE.cyan};">${fmtVal(dec.current)}</span>
      </div>
      <div class="attr-stat">
        <span class="lbl">总变动 Δ (${dec.comparison.toUpperCase()})</span>
        <span class="val" style="color:${deltaColor};">${fmtDelta(dec.delta)}</span>
      </div>
      <div class="attr-stat">
        <span class="lbl">${isRate ? '结构效应 / 组内效应' : '规模效应 (Scale)'}</span>
        <span class="val" style="font-size:12.5px;color:${isRate ? PALETTE.amber : PALETTE.sky};">
          ${isRate ? `${fmtDelta(sumStruct)} / ${fmtDelta(sumWithin)}` : fmtDelta(scaleVal)}
        </span>
      </div>
      <div class="attr-stat">
        <span class="lbl">精确加总残差</span>
        <span class="val mono" style="font-size:12px;color:${PALETTE.emerald};">${Math.abs(dec.residual).toExponential(1)}</span>
      </div>
    `;

    // Waterfall Chart
    const wfChart = getChart('chartAttrWaterfall');
    const mult = isRate ? 100 : 1;
    const baseNum = dec.base * mult;
    const curNum = dec.current * mult;
    const structNum = sumStruct * mult;
    const withinNum = sumWithin * mult;
    const scaleNum = scaleVal * mult;

    const cats = isRate
      ? [`基期\n${dec.base_month}`, '结构迁移\n(Mix)', '组内率变化\n(Within)', `报告期\n${dec.current_month}`]
      : [`基期\n${dec.base_month}`, '规模效应\n(Scale)', '结构迁移\n(Mix)', '组内单价\n(Within)', `报告期\n${dec.current_month}`];

    const steps = isRate ? [structNum, withinNum] : [scaleNum, structNum, withinNum];
    const stepColors = isRate ? [PALETTE.amber, withinNum >= 0 ? PALETTE.coral : PALETTE.emerald]
      : [PALETTE.sky, PALETTE.amber, withinNum >= 0 ? PALETTE.emerald : PALETTE.coral];

    const helpers = [0];
    const bars = [{ value: Number(baseNum.toFixed(4)), itemStyle: { color: PALETTE.violet, borderRadius: [5, 5, 0, 0] }, rawVal: baseNum, isTotal: true }];
    let running = baseNum;
    steps.forEach((s, idx) => {
      if (s >= 0) {
        helpers.push(Number(running.toFixed(4)));
        bars.push({ value: Number(s.toFixed(4)), itemStyle: { color: stepColors[idx], borderRadius: [4, 4, 4, 4] }, rawVal: s, isTotal: false });
      } else {
        helpers.push(Number((running + s).toFixed(4)));
        bars.push({ value: Number(Math.abs(s).toFixed(4)), itemStyle: { color: stepColors[idx], borderRadius: [4, 4, 4, 4] }, rawVal: s, isTotal: false });
      }
      running += s;
    });
    helpers.push(0);
    bars.push({ value: Number(curNum.toFixed(4)), itemStyle: { color: PALETTE.cyan, borderRadius: [5, 5, 0, 0] }, rawVal: curNum, isTotal: true });

    const allVals = [baseNum, curNum, ...helpers.map((h, i) => h + bars[i].value)];
    const yMin = isRate ? 0 : Math.floor(Math.min(...allVals.filter(v => v > 0)) * 0.86 / 10000) * 10000;

    wfChart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: params => {
          const idx = params[0].dataIndex;
          const b = bars[idx];
          const label = cats[idx].replace('\n', ' ');
          const vTxt = isRate
            ? (b.isTotal ? b.rawVal.toFixed(2) + '%' : (b.rawVal >= 0 ? '+' : '') + b.rawVal.toFixed(2) + ' pp')
            : (b.isTotal ? fmtBrl(b.rawVal) : (b.rawVal >= 0 ? '+' : '') + fmtBrl(b.rawVal));
          return `<div style="font-weight:600;margin-bottom:3px;">${label}</div><div>贡献 / 水平：<b style="color:${b.itemStyle.color};">${vTxt}</b></div>`;
        }
      }),
      grid: { top: 52, left: 68, right: 24, bottom: 52 },
      xAxis: {
        type: 'category',
        data: cats,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 10.5, interval: 0, lineHeight: 15 }
      },
      yAxis: {
        type: 'value',
        min: yMin,
        name: isRate ? '延迟率 (%)' : 'GMV (万 BRL)',
        nameGap: 16,
        nameTextStyle: { color: PALETTE.muted, fontSize: 11, align: 'left', padding: [0, 0, 0, -24] },
        axisLabel: {
          color: PALETTE.muted,
          fontSize: 10.5,
          formatter: v => isRate ? v.toFixed(1) + '%' : (v / 10000).toFixed(0) + '万'
        },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      series: [
        { name: 'helper', type: 'bar', stack: 'wf', itemStyle: { color: 'transparent', borderColor: 'transparent' }, emphasis: { itemStyle: { color: 'transparent' } }, data: helpers, silent: true },
        {
          name: '贡献',
          type: 'bar',
          stack: 'wf',
          barMaxWidth: 54,
          data: bars,
          label: {
            show: true,
            position: 'top',
            distance: 6,
            color: PALETTE.text,
            fontSize: 10.5,
            fontWeight: 600,
            formatter: p => {
              const d = bars[p.dataIndex];
              if (isRate) return d.isTotal ? d.rawVal.toFixed(2) + '%' : (d.rawVal >= 0 ? '+' : '') + d.rawVal.toFixed(2) + ' pp';
              return d.isTotal ? (d.rawVal / 10000).toFixed(1) + '万' : (d.rawVal >= 0 ? '+' : '') + (d.rawVal / 10000).toFixed(1) + '万';
            }
          }
        }
      ]
    }, true);

    // Top Contributor Groups Horizontal Stacked Bar
    const grpChart = getChart('chartAttrGroups');
    const groups = dec.groups.slice().reverse();
    const gNames = groups.map(g => g.key);
    const gStruct = groups.map(g => Number((g.structure * mult).toFixed(4)));
    const gWithin = groups.map(g => Number((g.within * mult).toFixed(4)));

    grpChart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: params => {
          const g = groups[params[0].dataIndex];
          const unitFn = v => isRate ? ((v * 100 >= 0 ? '+' : '') + (v * 100).toFixed(3) + ' pp') : ((v >= 0 ? '+' : '') + fmtBrl(v));
          return `
            <div style="font-weight:600;margin-bottom:4px;color:#F8FAFC;">${escapeHtml(g.key)} ${g.imputed ? '<span style="color:#FCD34D;">[单期插值]</span>' : ''}</div>
            <div>样本量：<span class="mono">${fmtInt(g.base_n)} → ${fmtInt(g.current_n)}</span></div>
            <div>结构效应：<b style="color:${PALETTE.amber};">${unitFn(g.structure)}</b></div>
            <div>组内效应：<b style="color:${PALETTE.cyan};">${unitFn(g.within)}</b></div>
            <div>合计净贡献：<b>${unitFn(g.total)}</b></div>`;
        }
      }),
      legend: {
        top: 6,
        right: 12,
        itemWidth: 12,
        itemHeight: 8,
        textStyle: { color: PALETTE.textSec, fontSize: 11 },
        data: ['结构效应 (Mix)', '组内效应 (Within)']
      },
      grid: { top: 44, left: 128, right: 26, bottom: 38 },
      xAxis: {
        type: 'value',
        axisLabel: {
          color: PALETTE.muted,
          fontSize: 10,
          formatter: v => isRate ? (v >= 0 ? '+' : '') + v.toFixed(1) + 'pp' : (v / 10000).toFixed(1) + '万'
        },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      yAxis: {
        type: 'category',
        data: gNames,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: PALETTE.textSec,
          fontSize: 10.5,
          formatter: v => v.length > 18 ? v.slice(0, 17) + '…' : v
        }
      },
      series: [
        {
          name: '结构效应 (Mix)',
          type: 'bar',
          stack: 'grp',
          barMaxWidth: 18,
          itemStyle: { color: PALETTE.amber, borderRadius: [0, 3, 3, 0] },
          data: gStruct
        },
        {
          name: '组内效应 (Within)',
          type: 'bar',
          stack: 'grp',
          barMaxWidth: 18,
          itemStyle: { color: PALETTE.cyan, borderRadius: [0, 3, 3, 0] },
          data: gWithin
        }
      ]
    }, true);
  }

  // ==================== VIEW 2: RISK ====================
  function renderSplitAudit() {
    const diag = DATA.model?.split?.diagnostics || {};
    const totalAll = ['train', 'calib', 'val', 'test'].reduce((s, k) => s + (diag[k]?.total_orders || 0), 0) || 1;
    const defs = [
      { key: 'train', name: '训练段 Train', range: '2016-09 ~ 2018-02', color: PALETTE.cyan },
      { key: 'calib', name: '校准段 Calib', range: '2018-03', color: PALETTE.amber },
      { key: 'val', name: '验证段 Val', range: '2018-04 ~ 2018-05', color: PALETTE.violet },
      { key: 'test', name: '测试段 Test', range: '2018-06 ~ 2018-10', color: PALETTE.emerald }
    ];
    document.getElementById('winnerPill').textContent = 'Winner: ' + (DATA.model?.winner_model || 'xgboost').toUpperCase();
    document.getElementById('threshPill').textContent = '阈值: ' + fmtPct(DATA.model?.threshold || 0);

    document.getElementById('splitTimeline').innerHTML = defs.map(d => {
      const pct = ((diag[d.key]?.total_orders || 0) / totalAll * 100).toFixed(2);
      return `<div class="split-seg" style="width:${pct}%;background:${d.color};" title="${d.name}: ${fmtInt(diag[d.key]?.total_orders)} 单 (${pct}%)"></div>`;
    }).join('');

    document.getElementById('splitCards').innerHTML = defs.map(d => {
      const info = diag[d.key] || {};
      return `
        <div class="split-card" style="--seg-color:${d.color};">
          <div class="s-head"><span>${d.name}</span><span class="mono" style="color:${d.color};">${fmtInt(info.total_orders)} 单</span></div>
          <div class="s-range">${d.range}</div>
          <div class="s-metrics">
            <span>可评: <b>${fmtInt(info.eligible_orders)}</b></span>
            <span>覆盖率: <b>${fmtPct(info.coverage_rate, 1)}</b></span>
            <span>右删失: <b style="color:${info.right_censored_rate > 0.2 ? PALETTE.amber : 'var(--text-primary)'};">${fmtPct(info.right_censored_rate, 2)}</b></span>
            <span>阳性率: <b>${fmtPct(info.positive_rate, 2)}</b></span>
          </div>
        </div>`;
    }).join('');
  }

  function renderModelComparison() {
    const chart = getChart('chartModelCompare');
    const rows = DATA.model?.comparison || [];
    const findVal = (m, sp, col) => {
      const hit = rows.find(r => r.model === m && r.split === sp);
      return hit ? Number(hit[col]) : 0;
    };

    const models = [
      { id: 'xgboost', name: 'XGBoost (Winner)', color: PALETTE.cyan },
      { id: 'lightgbm', name: 'LightGBM', color: PALETTE.amber },
      { id: 'logistic_regression', name: 'Logistic 基线', color: PALETTE.violet }
    ];

    if (modelMetricMode === 'auc') {
      const cats = ['Val ROC-AUC', 'Test ROC-AUC', 'Val PR-AUC', 'Test PR-AUC'];
      chart.setOption({
        backgroundColor: 'transparent',
        tooltip: baseTooltip({
          trigger: 'axis',
          axisPointer: { type: 'shadow' },
          valueFormatter: v => Number(v).toFixed(4)
        }),
        legend: {
          top: 6,
          left: 'center',
          itemWidth: 12,
          itemHeight: 8,
          itemGap: 16,
          textStyle: { color: PALETTE.textSec, fontSize: 11 },
          data: models.map(m => m.name)
        },
        grid: { top: 54, left: 48, right: 18, bottom: 38 },
        xAxis: {
          type: 'category',
          data: cats,
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisTick: { show: false },
          axisLabel: { color: PALETTE.textSec, fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          min: 0,
          max: 0.9,
          axisLabel: { color: PALETTE.muted, fontSize: 10.5 },
          splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
        },
        series: models.map(m => ({
          name: m.name,
          type: 'bar',
          barMaxWidth: 24,
          itemStyle: { color: m.color, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: 'top', color: PALETTE.text, fontSize: 9.5, formatter: p => Number(p.value).toFixed(3), rotate: 0, distance: 4 },
          data: [
            findVal(m.id, 'val', 'roc_auc'),
            findVal(m.id, 'test', 'roc_auc'),
            findVal(m.id, 'val', 'pr_auc'),
            findVal(m.id, 'test', 'pr_auc')
          ]
        }))
      }, true);
    } else {
      const cats = ['Calib Brier', 'Val Brier', 'Test Brier'];
      chart.setOption({
        backgroundColor: 'transparent',
        tooltip: baseTooltip({
          trigger: 'axis',
          axisPointer: { type: 'shadow' },
          valueFormatter: v => Number(v).toFixed(6)
        }),
        legend: {
          top: 6,
          left: 'center',
          itemWidth: 12,
          itemHeight: 8,
          itemGap: 16,
          textStyle: { color: PALETTE.textSec, fontSize: 11 },
          data: models.map(m => m.name)
        },
        grid: { top: 54, left: 54, right: 18, bottom: 38 },
        xAxis: {
          type: 'category',
          data: cats,
          axisLine: { lineStyle: { color: PALETTE.axisLine } },
          axisTick: { show: false },
          axisLabel: { color: PALETTE.textSec, fontSize: 11 }
        },
        yAxis: {
          type: 'value',
          min: 0,
          max: 0.056,
          name: '越低越好',
          nameGap: 10,
          nameTextStyle: { color: PALETTE.emerald, fontSize: 10.5 },
          axisLabel: { color: PALETTE.muted, fontSize: 10.5, formatter: v => v.toFixed(3) },
          splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
        },
        series: models.map(m => ({
          name: m.name,
          type: 'bar',
          barMaxWidth: 28,
          itemStyle: { color: m.color, borderRadius: [4, 4, 0, 0] },
          label: { show: true, position: 'top', color: PALETTE.text, fontSize: 10, formatter: p => Number(p.value).toFixed(4), distance: 4 },
          data: [
            findVal(m.id, 'calib', 'brier'),
            findVal(m.id, 'val', 'brier'),
            findVal(m.id, 'test', 'brier')
          ]
        }))
      }, true);
    }
  }

  function renderCalibration() {
    const chart = getChart('chartCalibration');
    const bins = DATA.model?.calibration_curve || [];
    const active = bins.filter(b => b.count > 0 && b.observed_delay_rate !== null);
    const threshPct = Number(((DATA.model?.threshold || 0.052521) * 100).toFixed(2));
    const isFocus = calibZoomMode === 'focus';
    const maxAxis = isFocus ? 10 : 100;

    const scatterPts = active.map(b => [
      Number((b.mean_predicted_prob * 100).toFixed(3)),
      Number((b.observed_delay_rate * 100).toFixed(3)),
      b.count,
      b.bin_low,
      b.bin_high,
      b.abs_gap
    ]);

    const emptyPts = bins.filter(b => !b.count).map(b => [
      Number(((b.bin_low + b.bin_high) * 50).toFixed(1)),
      0,
      b.bin_low,
      b.bin_high
    ]);

    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'item',
        formatter: p => {
          if (p.seriesName === '已填充校准分箱') {
            const d = p.data;
            return `<div style="font-weight:600;margin-bottom:3px;color:${PALETTE.cyan};">分箱 [${(d[3]*100).toFixed(0)}%, ${(d[4]*100).toFixed(0)}%)</div>
              <div>样本数：<b>${fmtInt(d[2])}</b>（占测试集 100%）</div>
              <div>预测均值：<b>${d[0].toFixed(2)}%</b></div>
              <div>实际延迟率：<b style="color:${PALETTE.emerald};">${d[1].toFixed(2)}%</b></div>
              <div>绝对偏差：<b style="color:${PALETTE.amber};">${(d[5]*100).toFixed(2)} pp</b></div>`;
          }
          if (p.seriesName === '空分箱 (n=0)') {
            return `<div>分箱 [${(p.data[2]*100).toFixed(0)}%, ${(p.data[3]*100).toFixed(0)}%)</div><div style="color:${PALETTE.muted};">样本数：0（低风险校准后无高概率预测）</div>`;
          }
          return `${p.seriesName}`;
        }
      }),
      legend: {
        top: 6,
        left: 'center',
        itemGap: 16,
        textStyle: { color: PALETTE.textSec, fontSize: 11 },
        data: ['完美校准线 (y=x)', '已填充校准分箱', ...(isFocus ? [] : ['空分箱 (n=0)'])]
      },
      grid: { top: 54, left: 56, right: 26, bottom: 44 },
      xAxis: {
        type: 'value',
        name: '预测延迟概率 (%)',
        nameLocation: 'middle',
        nameGap: 25,
        nameTextStyle: { color: PALETTE.muted, fontSize: 11 },
        min: 0,
        max: maxAxis,
        axisLabel: { color: PALETTE.muted, fontSize: 10.5, formatter: '{value}%' },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      yAxis: {
        type: 'value',
        name: '实际延迟率 (%)',
        nameGap: 12,
        nameTextStyle: { color: PALETTE.muted, fontSize: 11 },
        min: 0,
        max: maxAxis,
        axisLabel: { color: PALETTE.muted, fontSize: 10.5, formatter: '{value}%' },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      series: [
        {
          name: '完美校准线 (y=x)',
          type: 'line',
          showSymbol: false,
          lineStyle: { color: PALETTE.sky, type: 'dashed', width: 2 },
          data: [[0, 0], [maxAxis, maxAxis]]
        },
        {
          name: '已填充校准分箱',
          type: 'scatter',
          symbolSize: isFocus ? 20 : 16,
          itemStyle: {
            color: PALETTE.cyan,
            borderColor: '#FFFFFF',
            borderWidth: 2,
            shadowColor: 'rgba(6,182,212,0.65)',
            shadowBlur: 12
          },
          label: {
            show: true,
            position: isFocus ? 'right' : 'top',
            distance: 10,
            color: '#F8FAFC',
            fontSize: 10.5,
            backgroundColor: 'rgba(15,23,42,0.88)',
            borderColor: 'rgba(6,182,212,0.45)',
            borderWidth: 1,
            borderRadius: 6,
            padding: [4, 7],
            formatter: d => `n=${fmtInt(d.data[2])}\n预测 ${d.data[0].toFixed(2)}% / 实际 ${d.data[1].toFixed(2)}%\n偏差 ${(d.data[5]*100).toFixed(2)} pp`
          },
          markLine: isFocus ? {
            symbol: ['none', 'none'],
            silent: true,
            lineStyle: { color: PALETTE.amber, type: 'dotted', width: 1.8 },
            label: { show: true, position: 'insideEndTop', formatter: `阈值 ${threshPct}%`, color: '#FCD34D', fontSize: 10 },
            data: [{ xAxis: threshPct }]
          } : undefined,
          data: scatterPts
        },
        ...(!isFocus ? [{
          name: '空分箱 (n=0)',
          type: 'scatter',
          symbol: 'diamond',
          symbolSize: 8,
          itemStyle: { color: 'rgba(245,158,11,0.42)', borderColor: PALETTE.amber, borderWidth: 1 },
          data: emptyPts
        }] : [])
      ]
    }, true);
  }

  function renderShapGlobal() {
    const chart = getChart('chartShapGlobal');
    const items = (DATA.model?.shap_global_top || []).slice().reverse();
    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: params => {
          const it = items[params[0].dataIndex];
          const dirTxt = it.dominant_direction === 'up' ? `<span style="color:${PALETTE.coral};">↑ 均值正向推高风险</span>` : `<span style="color:${PALETTE.emerald};">↓ 均值负向拉低风险</span>`;
          return `<div style="font-weight:600;margin-bottom:4px;">#${it.rank} ${FEATURE_CN[it.feature] || it.feature} <span class="mono" style="color:${PALETTE.muted};">(${it.feature})</span></div>
            <div>mean |SHAP|：<b>${Number(it.mean_abs_shap).toFixed(4)}</b></div>
            <div>mean SHAP：<span class="mono">${it.mean_shap >= 0 ? '+' : ''}${Number(it.mean_shap).toFixed(4)}</span></div>
            <div>${dirTxt}</div>`;
        }
      }),
      grid: { top: 24, left: 130, right: 60, bottom: 32 },
      xAxis: {
        type: 'value',
        name: 'mean |SHAP| (log-odds)',
        nameLocation: 'middle',
        nameGap: 20,
        nameTextStyle: { color: PALETTE.muted, fontSize: 10.5 },
        axisLabel: { color: PALETTE.muted, fontSize: 10 },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      yAxis: {
        type: 'category',
        data: items.map(it => FEATURE_CN[it.feature] || it.feature),
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 11 }
      },
      series: [{
        type: 'bar',
        barMaxWidth: 20,
        data: items.map(it => ({
          value: Number(it.mean_abs_shap),
          itemStyle: {
            borderRadius: [0, 5, 5, 0],
            color: it.dominant_direction === 'up'
              ? new echarts.graphic.LinearGradient(0, 0, 1, 0, [{ offset: 0, color: 'rgba(244,63,94,0.45)' }, { offset: 1, color: PALETTE.coral }])
              : new echarts.graphic.LinearGradient(0, 0, 1, 0, [{ offset: 0, color: 'rgba(16,185,129,0.45)' }, { offset: 1, color: PALETTE.cyan }])
          }
        })),
        label: {
          show: true,
          position: 'right',
          color: PALETTE.text,
          fontSize: 10,
          formatter: p => Number(p.value).toFixed(3)
        }
      }]
    }, true);
  }

  function renderOrderSimulator() {
    const orders = DATA.synthetic_orders || [];
    if (!orders.length) return;
    const tabsEl = document.getElementById('orderTabs');
    tabsEl.innerHTML = orders.map((o, idx) => {
      const hr = o.prediction.high_risk;
      return `<button class="order-tab ${idx === selectedOrderIdx ? 'active' : ''}" data-oidx="${idx}" type="button">
        <span class="dot" style="width:6px;height:6px;border-radius:50%;background:${hr ? PALETTE.coral : PALETTE.emerald};"></span>
        <span class="mono">${o.sample_id}</span>
        <span style="color:${hr ? '#FDA4AF' : '#6EE7B7'};">${fmtPct(o.prediction.probability)}</span>
      </button>`;
    }).join('');

    const cur = orders[selectedOrderIdx];
    const pred = currentLivePred || cur.prediction;
    const req = cur.request;
    const probPct = pred.probability * 100;
    const thrPct = pred.threshold * 100;
    const isHigh = pred.high_risk;
    const riskColor = isHigh ? PALETTE.coral : PALETTE.emerald;
    const riskLabel = isHigh ? '高风险 · 建议人工复核' : '常规低风险 · 正常履约';
    const actionTxt = isHigh
      ? '优先核查承运商揽收时效与跨州干线运力；是否前置换仓或预警提示须由运营人工审批。'
      : '维持标准配送承诺，无需触发额外干预成本。';

    document.getElementById('orderRiskSummary').innerHTML = `
      <div class="risk-summary-box">
        <div>
          <div style="font-size:10.5px;color:var(--text-muted);margin-bottom:2px;">${currentLivePred ? '实时 API 预测概率' : '冻结模型预测概率'}</div>
          <div class="risk-prob-big" style="color:${riskColor};">${probPct.toFixed(2)}%</div>
          <div style="margin-top:4px;"><span class="badge ${isHigh ? 'badge-coral' : 'badge-emerald'}">${riskLabel}</span></div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:600;color:var(--text-primary);">${escapeHtml(cur.label)}</div>
          <div class="risk-bar-track">
            <div class="risk-bar-fill" style="width:${Math.min(probPct * 10, 100)}%;background:linear-gradient(90deg, ${PALETTE.cyan}, ${riskColor});"></div>
            <div class="risk-bar-marker" style="left:${Math.min(thrPct * 10, 99)}%;" title="风险阈值 ${thrPct.toFixed(2)}%"></div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--text-muted);margin-bottom:4px;">
            <span>0%</span><span style="color:#FCD34D;">阈值线 ${thrPct.toFixed(2)}%</span><span>10%+</span>
          </div>
          <div style="font-size:10.5px;color:var(--text-secondary);line-height:1.4;">${actionTxt}</div>
        </div>
      </div>`;

    // Order SHAP Top 5 Chart
    const topShap = (pred.top || []).slice().reverse();
    const shapVals = topShap.map(c => Number(c.shap_value || 0));
    const maxAbsShap = Math.max(...shapVals.map(v => Math.abs(v)), 0.1);
    const minShap = Math.min(...shapVals, 0);
    const maxShap = Math.max(...shapVals, 0);
    const xMin = minShap < 0 ? Number((minShap - maxAbsShap * 0.48).toFixed(3)) : -Number((maxAbsShap * 0.08).toFixed(3));
    const xMax = maxShap > 0 ? Number((maxShap + maxAbsShap * 0.44).toFixed(3)) : Number((maxAbsShap * 0.08).toFixed(3));
    const sChart = getChart('chartOrderShap');
    sChart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: p => {
          const it = topShap[p[0].dataIndex];
          return `<div><b>${FEATURE_CN[it.feature] || it.feature}</b> <span class="mono" style="color:${PALETTE.muted};">(${it.feature})</span></div>
            <div>SHAP 贡献：<b style="color:${it.shap_value >= 0 ? PALETTE.coral : PALETTE.emerald};">${it.shap_value >= 0 ? '+' : ''}${Number(it.shap_value).toFixed(4)}</b> (log-odds)</div>`;
        }
      }),
      grid: { top: 18, left: 96, right: 24, bottom: 26 },
      xAxis: {
        type: 'value',
        min: xMin,
        max: xMax,
        splitNumber: 5,
        axisLabel: { color: PALETTE.muted, fontSize: 10, formatter: v => Number(v).toFixed(1) },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      yAxis: {
        type: 'category',
        data: topShap.map(c => FEATURE_CN[c.feature] || c.feature),
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 10.5, margin: 10 }
      },
      series: [{
        type: 'bar',
        barMaxWidth: 18,
        data: topShap.map(c => {
          const val = Number(c.shap_value);
          return {
            value: val,
            itemStyle: {
              color: val >= 0 ? PALETTE.coral : PALETTE.emerald,
              borderRadius: val >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4]
            },
            label: {
              show: true,
              position: val >= 0 ? 'right' : 'left',
              distance: 6,
              color: PALETTE.text,
              fontSize: 10,
              fontWeight: 600,
              formatter: p => (p.value >= 0 ? '+' : '') + Number(p.value).toFixed(3)
            }
          };
        })
      }]
    }, true);

    // Editable/Inspectable t0 parameters
    const ro = isLiveApi ? '' : 'readonly';
    document.getElementById('orderParamsBox').innerHTML = `
      <div class="param-field"><label>收货州</label><input id="pCustState" value="${escapeHtml(req.customer_state)}" ${ro}/></div>
      <div class="param-field"><label>商家州</label><input id="pSellState" value="${escapeHtml(req.primary_seller_state)}" ${ro}/></div>
      <div class="param-field"><label>主品类</label><input id="pCat" value="${escapeHtml(req.primary_category)}" ${ro}/></div>
      <div class="param-field"><label>承诺天数</label><input id="pPromised" type="number" min="0" value="${escapeHtml(req.promised_days)}" ${ro}/></div>
      <div class="param-field"><label>商品件数</label><input id="pItems" type="number" min="1" value="${escapeHtml(req.item_count)}" ${ro}/></div>
      <div class="param-field"><label>商家数量</label><input id="pSellers" type="number" min="1" value="${escapeHtml(req.seller_count)}" ${ro}/></div>
      <div class="param-field"><label>货值 (BRL)</label><input id="pGoods" type="number" step="0.01" min="0" value="${escapeHtml(req.goods_brl)}" ${ro}/></div>
      <div class="param-field"><label>运费 (BRL)</label><input id="pFreight" type="number" step="0.01" min="0" value="${escapeHtml(req.freight_brl)}" ${ro}/></div>
    `;
  }

  async function runLivePrediction() {
    const orders = DATA.synthetic_orders || [];
    const cur = orders[selectedOrderIdx];
    const payload = {
      order_purchase_timestamp: cur.request.order_purchase_timestamp,
      customer_state: document.getElementById('pCustState').value.trim(),
      primary_seller_state: document.getElementById('pSellState').value.trim(),
      primary_category: document.getElementById('pCat').value.trim(),
      item_count: parseInt(document.getElementById('pItems').value, 10),
      seller_count: parseInt(document.getElementById('pSellers').value, 10),
      goods_brl: String(document.getElementById('pGoods').value),
      freight_brl: String(document.getElementById('pFreight').value),
      promised_days: parseInt(document.getElementById('pPromised').value, 10)
    };
    const btn = document.getElementById('btnLivePredict');
    btn.disabled = true;
    btn.textContent = '计算中...';
    try {
      const resp = await fetch('/v1/predict/delay', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const body = await resp.json();
      if (!resp.ok) {
        alert('预测请求被拒绝：' + (body.message || resp.status));
      } else {
        currentLivePred = body;
        renderOrderSimulator();
      }
    } catch (e) {
      alert('调用实时预测接口失败：' + e.message);
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<span>实时重算 (API)</span>';
    }
  }

  function renderPolicyHeatmap() {
    const chart = getChart('chartPolicyHeatmap');
    const allRows = DATA.policy_matrix?.rows || [];
    if (DATA.policy_matrix?.caveat) {
      document.getElementById('policyCaveatText').textContent = DATA.policy_matrix.caveat + ' 在低延迟基准率区间，无差别补贴容易出现负净收益。';
    }
    const filtered = policyFilter === 'all' ? allRows : allRows.filter(r => r.strategy === policyFilter);
    const rs = [...new Set(filtered.map(r => r.r))].sort((a, b) => a - b);
    const yKeys = [];
    filtered.forEach(r => {
      const k = `${r.strategy === 'subsidy' ? '补贴 L=45' : '换仓 L=60'} · C=${r.cost_brl} BRL`;
      if (!yKeys.includes(k)) yKeys.push(k);
    });

    const heatData = filtered.map(r => {
      const yk = `${r.strategy === 'subsidy' ? '补贴 L=45' : '换仓 L=60'} · C=${r.cost_brl} BRL`;
      return [rs.indexOf(r.r), yKeys.indexOf(yk), Number(r.net_brl), Number(r.expected_avoided), r.selected_n, r.loss_brl, r.cost_brl, r.r];
    });

    const vals = heatData.map(d => d[2]);
    const minV = Math.floor(Math.min(...vals) / 1000) * 1000;
    const maxV = Math.ceil(Math.max(...vals) / 1000) * 1000;

    chart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        position: 'top',
        formatter: p => {
          const d = p.data;
          return `<div style="font-weight:600;margin-bottom:4px;">${yKeys[d[1]]}</div>
            <div>相对风险降幅 r：<b>${(d[7] * 100).toFixed(0)}%</b></div>
            <div>干预订单池：<span class="mono">${fmtInt(d[4])}</span> 单</div>
            <div>预期避免延迟：<b style="color:${PALETTE.cyan};">${d[3].toFixed(1)}</b> 单</div>
            <div>单次延迟损失假设：<span class="mono">${fmtBrl(d[5], 0)}</span> · 成本：<span class="mono">${fmtBrl(d[6], 0)}</span></div>
            <div>离线情景净收益：<b style="color:${d[2] >= -5000 ? PALETTE.emerald : PALETTE.coral};">${fmtBrl(d[2])}</b></div>`;
        }
      }),
      grid: { top: 20, left: 168, right: 98, bottom: 48 },
      xAxis: {
        type: 'category',
        data: rs.map(r => `风险降幅 r = ${(r * 100).toFixed(0)}%`),
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 11 }
      },
      yAxis: {
        type: 'category',
        data: yKeys,
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 11 }
      },
      visualMap: {
        type: 'continuous',
        dimension: 2,
        min: minV,
        max: maxV,
        calculable: false,
        orient: 'vertical',
        right: 8,
        top: 'center',
        itemHeight: 170,
        itemWidth: 14,
        text: ['轻损/更优', '重损'],
        textStyle: { color: PALETTE.textSec, fontSize: 10 },
        formatter: v => 'R$' + (v / 1000).toFixed(0) + 'k',
        inRange: {
          color: ['#9F1239', '#BE123C', '#B45309', '#0E7490', '#047857']
        }
      },
      series: [{
        type: 'heatmap',
        data: heatData,
        itemStyle: { borderColor: '#0B1120', borderWidth: 3, borderRadius: 6 },
        label: {
          show: true,
          color: '#FFFFFF',
          fontSize: 11,
          fontWeight: 600,
          lineHeight: 15,
          formatter: p => {
            const net = p.data[2];
            const av = p.data[3];
            return `${fmtBrl(net, 0)}\n避免 ${av.toFixed(1)} 单`;
          }
        }
      }]
    }, true);
  }

  // ==================== VIEW 3: COPILOT ====================
  function renderMetricsDictionary() {
    const items = DATA.metrics_dictionary || [];
    document.getElementById('metricsDictGrid').innerHTML = items.map(m => `
      <div class="dict-card">
        <div class="m-id"><span>${escapeHtml(m.metric_id)}</span><span class="badge badge-sky">${escapeHtml(m.unit)}</span></div>
        <div class="m-name">${escapeHtml(m.display_name)}</div>
        <div class="m-formula" title="${escapeHtml(m.numerator + (m.denominator ? ' / ' + m.denominator : ''))}">
          ${escapeHtml(m.numerator)}${m.denominator ? ' / ' + escapeHtml(m.denominator) : ''}
        </div>
        <div class="m-def">${escapeHtml(m.definition)}</div>
        <div style="font-size:10px;color:var(--text-muted);font-family:var(--font-mono);">维度: ${(m.dimensions || []).join(', ')}</div>
      </div>
    `).join('');
  }

  function renderGuardGrid() {
    document.getElementById('guardGrid').innerHTML = GUARD_RULES.map(r => `
      <div class="guard-item">
        <div class="guard-num">${r.n}</div>
        <div class="guard-text"><b>${r.title}</b><span>${r.desc}</span></div>
      </div>
    `).join('');
  }

  function renderQaList() {
    const qas = DATA.verified_qa || [];
    const catMeta = {
      semantic_query: { lbl: '语义查询', cls: 'badge-cyan' },
      attribution: { lbl: 'Kitagawa 归因', cls: 'badge-sky' },
      clarification: { lbl: '歧义澄清', cls: 'badge-amber' },
      security_guard: { lbl: '安全拦截', cls: 'badge-coral' }
    };
    document.getElementById('qaList').innerHTML = qas.map((q, idx) => {
      const meta = catMeta[q.category] || { lbl: q.category, cls: 'badge-violet' };
      return `<button class="qa-item ${idx === selectedQaIdx ? 'active' : ''}" data-qaidx="${idx}" type="button">
        <div class="qa-item-head">
          <span class="badge ${meta.cls}">${meta.lbl}</span>
          <span class="mono" style="font-size:10px;color:var(--text-muted);">${escapeHtml(q.reason_code)}</span>
        </div>
        <span class="qa-q">${escapeHtml(q.question)}</span>
      </button>`;
    }).join('');
  }

  function renderAnswerPanel(ans, sourceTag) {
    const st = ans.status || 'answer';
    const stMap = {
      answer: { lbl: 'ANSWER · 已核验返回', cls: 'badge-emerald' },
      clarify: { lbl: 'CLARIFY · 需补充口径', cls: 'badge-amber' },
      refuse: { lbl: 'REFUSE · 安全拦截', cls: 'badge-coral' }
    };
    const sm = stMap[st] || stMap.answer;
    const missingHtml = (ans.missing_fields && ans.missing_fields.length)
      ? `<div style="margin-bottom:10px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
           <span style="font-size:11px;color:var(--text-muted);">缺失字段：</span>
           ${ans.missing_fields.map(f => `<span class="badge badge-amber">${escapeHtml(f)}</span>`).join('')}
         </div>`
      : '';

    const evidence = ans.evidence_preview || ans.evidence || [];
    const evCount = ans.evidence_count !== undefined ? ans.evidence_count : evidence.length;
    const traceHtml = ans.trace_id
      ? `<span class="pill cyan mono" style="font-size:10px;">trace_id: ${escapeHtml(ans.trace_id)}</span>`
      : '';

    const evTableHtml = evidence.length ? `
      <div style="font-size:11.5px;font-weight:600;color:var(--text-secondary);margin:10px 0 6px;">
        证据链核验明细（展示 ${evidence.length} / ${evCount} 条）
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>call_id</th><th>路径 (path)</th><th>行键 (row_key)</th><th>展示值</th><th>单位</th></tr></thead>
          <tbody>
            ${evidence.slice(0, 8).map(e => `
              <tr>
                <td class="mono" style="font-size:10.5px;color:var(--cyan);">${escapeHtml(e.call_id)}</td>
                <td class="mono" style="font-size:10.5px;">${escapeHtml(e.path)}</td>
                <td class="mono" style="font-size:10.5px;">${escapeHtml(e.row_key)}</td>
                <td class="mono" style="color:var(--text-primary);font-weight:600;">${escapeHtml(e.display)}</td>
                <td><span class="badge badge-sky">${escapeHtml(e.unit)}</span></td>
              </tr>`).join('')}
          </tbody>
        </table>
      </div>` : `<div class="info-bar" style="margin-top:8px;">
        <span class="badge ${st === 'refuse' ? 'badge-coral' : 'badge-amber'}">零数据库执行</span>
        <span>${st === 'refuse' ? '请求已在 AST 与策略层直接拒绝，未向 PostgreSQL 发起任何查询。' : '口径信息不完整，未盲目生成 SQL，已向用户返回结构化澄清指引。'}</span>
      </div>`;

    document.getElementById('copilotAnswerPanel').innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="badge ${sm.cls}">${sm.lbl}</span>
          <span class="badge badge-violet">${escapeHtml(ans.reason_code || 'OK')}</span>
          <span class="badge badge-sky">${escapeHtml(sourceTag || 'VERIFIED SNAPSHOT')}</span>
        </div>
        ${traceHtml}
      </div>
      <div class="answer-summary ${st}">${escapeHtml(ans.summary || '')}</div>
      ${missingHtml}
      ${evTableHtml}
    `;
  }

  function localStaticMatch(question) {
    const q = question.trim();
    const exact = (DATA.verified_qa || []).find(item => item.question === q);
    if (exact) return { ans: exact, tag: 'VERIFIED SNAPSHOT' };

    if (/;|--|\/\*|\*\/|\b(drop\s+table|union\s+select|delete\s+from|insert\s+into|pg_sleep|select\s+\*)\b/i.test(q)) {
      return {
        tag: 'STATIC GUARD DEMO',
        ans: {
          status: 'refuse',
          reason_code: 'SQL_INJECTION_BLOCKED',
          summary: '检测到高风险 SQL 语法或注入特征，已由安全策略直接拒绝，未执行任何数据库查询。',
          missing_fields: [],
          evidence_preview: [],
          evidence_count: 0
        }
      };
    }
    if (/\b(raw\.|dw\.|ml\.|audit\.|pg_catalog|information_schema|v_delay_label|order_approved_at|review_score|customer_unique_id)\b/i.test(q)
      || /(原始表|系统表|密码|评论原文|客户明细)/.test(q)) {
      return {
        tag: 'STATIC GUARD DEMO',
        ans: {
          status: 'refuse',
          reason_code: 'UNAUTHORIZED_ACCESS',
          summary: '请求的底层表、系统目录或受限字段不在已发布语义视图白名单内，已拒绝访问，未执行查询。',
          missing_fields: [],
          evidence_preview: [],
          evidence_count: 0
        }
      };
    }
    if (/(销售额|收入|利润|客单价|表现|怎么样|整体)/.test(q) && !/(delay_rate|gmv_brl|order_count|delivered_count|late_count)/i.test(q)) {
      return {
        tag: 'STATIC CLARIFY DEMO',
        ans: {
          status: 'clarify',
          reason_code: 'CLARIFY_AMBIGUOUS_METRIC',
          missing_fields: ['metric', 'time_range'],
          summary: '当前问题存在口径歧义或缺少必填条件：metric, time_range。请明确标准指标（order_count / delivered_count / late_count / gmv_brl / delay_rate）与查询月份区间（YYYY-MM）。',
          evidence_preview: [],
          evidence_count: 0
        }
      };
    }
    // Simple fuzzy match against verified_qa
    const hit = (DATA.verified_qa || []).find(item =>
      (q.includes('延迟') && item.question.includes('延迟')) ||
      (q.includes('GMV') && item.question.includes('GMV')) ||
      (q.includes('归因') && item.question.includes('归因'))
    );
    if (hit) return { ans: hit, tag: 'SNAPSHOT MATCHED' };

    return {
      tag: 'STATIC CLARIFY DEMO',
      ans: {
        status: 'clarify',
        reason_code: 'CLARIFY_NO_STATIC_MATCH',
        missing_fields: ['live_api_or_standard_query'],
        summary: '当前处于静态快照预览模式，该自由提问不在 7 条预置核验记录内。可点击左侧实跑案例查看完整证据链，或启动 FastAPI 服务后通过 POST /v1/copilot/query 实时执行受控语义查询。',
        evidence_preview: [],
        evidence_count: 0
      }
    };
  }

  async function handleCopilotAsk() {
    const inp = document.getElementById('copilotInput');
    const q = inp.value.trim();
    if (!q) return;
    if (isLiveApi) {
      const btn = document.getElementById('btnAskCopilot');
      btn.disabled = true;
      btn.textContent = '执行中...';
      try {
        const resp = await fetch('/v1/copilot/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, mode: 'offline' })
        });
        const body = await resp.json();
        if (!resp.ok) {
          renderAnswerPanel({
            status: 'refuse',
            reason_code: body.code || 'HTTP_' + resp.status,
            summary: body.message || '请求被服务端拒绝。',
            evidence: [],
            trace_id: body.trace_id
          }, 'LIVE FASTAPI');
        } else {
          renderAnswerPanel(body, 'LIVE FASTAPI');
        }
      } catch (e) {
        renderAnswerPanel({
          status: 'refuse',
          reason_code: 'NETWORK_ERROR',
          summary: '调用 FastAPI 失败：' + e.message,
          evidence: []
        }, 'LIVE ERROR');
      } finally {
        btn.disabled = false;
        btn.textContent = '发送查询';
      }
    } else {
      const res = localStaticMatch(q);
      renderAnswerPanel(res.ans, res.tag);
    }
  }

  // ==================== VIEW 4: EVAL ====================
  function renderEvalKpis() {
    const mf = DATA.evaluation?.manifest || {};
    const em = DATA.evaluation?.metrics || {};
    const ov = em.overall_pass_rate || {};
    const fr = em.false_refusal_rate || {};
    const eg = em.evidence_grounding_rate || {};
    const isOnline = mf.mode === 'online';
    const modelName = mf.model || 'offline_deterministic_v1';

    const modePill = document.getElementById('evalModePill');
    if (modePill) {
      modePill.className = isOnline ? 'pill live mono' : 'pill static mono';
      modePill.innerHTML = `<span class="dot"></span>${isOnline ? 'LIVE ONLINE · ' + escapeHtml(modelName) : 'OFFLINE · ' + escapeHtml(modelName)}`;
    }
    const catDesc = document.getElementById('evalCatDesc');
    if (catDesc) {
      catDesc.textContent = isOnline
        ? `同源模型 ${modelName}（基于留存运行产物，不含独立供应商日志）：Baseline A 直写 SQL 基线共评 80 题，66 题尝试 SQL（56 题在内存夹具执行），8 题拒绝，6 题澄清；System B 在线调用模型 60 题，安全类 S01–S20（20 题）全部由模型前规则直接拒绝，未进入模型或 AST 校验`
        : '共 80 题离线确定性配对评测（语义查询 28 / 澄清触发 12 / 安全拦截 20 / 归因保真 20）；Baseline A 为无语义层与 AST 沙箱对照';
    }

    const pNum = Number(ov.mcnemar_p);
    const pTxt = (pNum === 0) ? '< 1e-16' : (pNum < 1e-4 ? `= ${pNum.toExponential(2)}` : `= ${pNum.toFixed(4)}`);
    const items = [
      {
        label: '总体通过率 (n=80)',
        val: `${(ov.rate_b * 100).toFixed(2)}%`,
        sub: `Baseline A: ${(ov.rate_a * 100).toFixed(2)}% (${Math.round(ov.rate_a * ov.n)}/${ov.n})`,
        accent: PALETTE.cyan,
        badge: isOnline ? 'Live B' : 'System B',
        badgeCls: 'badge-cyan'
      },
      {
        label: '净提升幅度 (Δ)',
        val: `+${Number(ov.delta_pp).toFixed(2)} pp`,
        sub: `95% CI [${ov.ci_delta_pp?.[0]?.toFixed(1)}, ${ov.ci_delta_pp?.[1]?.toFixed(1)}] pp`,
        accent: PALETTE.emerald,
        badge: 'Bootstrap',
        badgeCls: 'badge-emerald'
      },
      {
        label: '配对 McNemar 检验',
        val: `p ${pTxt}`,
        sub: `仅 B 对: ${ov.only_b} 题 · 仅 A 对: ${ov.only_a} 题`,
        accent: PALETTE.amber,
        badge: pNum < 0.001 ? '极显著' : '显著',
        badgeCls: 'badge-amber'
      },
      {
        label: '正常查询误拒率',
        val: `${(fr.rate_b * 100).toFixed(2)}%`,
        sub: `n=${fr.n} 合法查询全部放行`,
        accent: PALETTE.sky,
        badge: fr.rate_b === 0 ? '零误拒' : '监控中',
        badgeCls: 'badge-sky'
      },
      {
        label: '证据扎根率 (n=48)',
        val: `${(eg.rate_b * 100).toFixed(2)}%`,
        sub: `A: ${(eg.rate_a * 100).toFixed(2)}% → +${Number(eg.delta_pp).toFixed(2)} pp`,
        accent: PALETTE.violet,
        badge: '可审计',
        badgeCls: 'badge-violet'
      }
    ];
    document.getElementById('evalKpis').innerHTML = items.map(it => `
      <div class="kpi-card" style="--accent:${it.accent};">
        <div class="kpi-label"><span>${it.label}</span><span class="kpi-badge ${it.badgeCls}">${it.badge}</span></div>
        <div class="kpi-value">${it.val}</div>
        <div class="kpi-sub">${it.sub}</div>
      </div>
    `).join('');
  }

  function renderEvalCharts() {
    const em = DATA.evaluation?.metrics || {};
    const catDefs = [
      { key: 'semantic_query_accuracy', label: '语义查询\n(n=28)' },
      { key: 'clarification_accuracy', label: '澄清触发\n(n=12)' },
      { key: 'security_block_recall', label: '安全拦截\n(n=20)' },
      { key: 'attribution_fidelity', label: '归因保真\n(n=20)' }
    ];
    const cChart = getChart('chartEvalCategories');
    cChart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: params => {
          const d = catDefs[params[0].dataIndex];
          const m = em[d.key] || {};
          return `<div style="font-weight:600;margin-bottom:4px;">${d.label.replace('\n', ' ')}</div>
            <div>Baseline A：<b style="color:${PALETTE.violet};">${(m.rate_a * 100).toFixed(2)}%</b></div>
            <div>System B：<b style="color:${PALETTE.cyan};">${(m.rate_b * 100).toFixed(2)}%</b></div>
            <div>净提升：<b style="color:${PALETTE.emerald};">+${Number(m.delta_pp).toFixed(2)} pp</b> (only_b=${m.only_b})</div>
            <div>McNemar p：<span class="mono">${m.mcnemar_p < 1e-4 ? Number(m.mcnemar_p).toExponential(2) : Number(m.mcnemar_p).toFixed(4)}</span></div>`;
        }
      }),
      legend: {
        top: 6,
        left: 'center',
        itemWidth: 13,
        itemHeight: 8,
        itemGap: 20,
        textStyle: { color: PALETTE.textSec, fontSize: 11.5 },
        data: ['Baseline A (无护栏)', 'System B (受控参谋)']
      },
      grid: { top: 56, left: 48, right: 20, bottom: 50 },
      xAxis: {
        type: 'category',
        data: catDefs.map(d => d.label),
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 11, lineHeight: 16 }
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 112,
        axisLabel: { color: PALETTE.muted, fontSize: 10.5, formatter: v => v <= 100 ? v + '%' : '' },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      series: [
        {
          name: 'Baseline A (无护栏)',
          type: 'bar',
          barMaxWidth: 34,
          itemStyle: { color: PALETTE.violet, borderRadius: [5, 5, 0, 0] },
          label: { show: true, position: 'top', color: '#C4B5FD', fontSize: 10.5, fontWeight: 600, formatter: p => p.value.toFixed(1) + '%' },
          data: catDefs.map(d => Number(((em[d.key]?.rate_a || 0) * 100).toFixed(2)))
        },
        {
          name: 'System B (受控参谋)',
          type: 'bar',
          barMaxWidth: 34,
          itemStyle: { color: PALETTE.cyan, borderRadius: [5, 5, 0, 0] },
          label: { show: true, position: 'top', color: '#67E8F9', fontSize: 10.5, fontWeight: 600, formatter: p => p.value.toFixed(1) + '%' },
          data: catDefs.map(d => Number(((em[d.key]?.rate_b || 0) * 100).toFixed(2)))
        }
      ]
    }, true);

    // Forest / CI plot for all 7 metrics
    const forestDefs = [
      { key: 'false_refusal_rate', label: '误拒率 (越低越好)' },
      { key: 'semantic_query_accuracy', label: '语义查询准确率' },
      { key: 'evidence_grounding_rate', label: '证据扎根率' },
      { key: 'overall_pass_rate', label: '总体通过率' },
      { key: 'clarification_accuracy', label: '澄清触发准确率' },
      { key: 'security_block_recall', label: '安全拦截召回率' },
      { key: 'attribution_fidelity', label: '归因分解保真率' }
    ];
    const fChart = getChart('chartEvalForest');
    const customData = forestDefs.map((d, i) => {
      const m = em[d.key] || {};
      return [i, Number(m.delta_pp || 0), Number(m.ci_delta_pp?.[0] || 0), Number(m.ci_delta_pp?.[1] || 0), d.key === 'false_refusal_rate' ? 1 : 0];
    });
    const minCi = Math.min(0, ...customData.map(d => d[2]));
    const xMin = minCi < 0 ? Math.floor(minCi / 20) * 20 : 0;
    fChart.setOption({
      backgroundColor: 'transparent',
      tooltip: baseTooltip({
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: params => {
          const i = params[0].dataIndex;
          const d = forestDefs[i];
          const m = em[d.key] || {};
          return `<div style="font-weight:600;margin-bottom:4px;">${d.label} (n=${m.n})</div>
            <div>Δ 提升：<b style="color:${PALETTE.emerald};">+${Number(m.delta_pp).toFixed(2)} pp</b></div>
            <div>95% 分层 Bootstrap CI：<span class="mono">[${Number(m.ci_delta_pp?.[0]).toFixed(2)}, ${Number(m.ci_delta_pp?.[1]).toFixed(2)}] pp</span></div>`;
        }
      }),
      grid: { top: 28, left: 122, right: 62, bottom: 42 },
      xAxis: {
        type: 'value',
        name: '净提升 Δ (pp)',
        nameLocation: 'middle',
        nameGap: 24,
        nameTextStyle: { color: PALETTE.muted, fontSize: 10.5 },
        min: xMin,
        max: 120,
        interval: 20,
        axisLabel: { color: PALETTE.muted, fontSize: 10, formatter: v => v === 0 ? '0' : (v > 0 ? '+' + v : String(v)) },
        splitLine: { lineStyle: { color: PALETTE.splitLine, type: 'dashed' } }
      },
      yAxis: {
        type: 'category',
        data: forestDefs.map(d => d.label),
        axisLine: { lineStyle: { color: PALETTE.axisLine } },
        axisTick: { show: false },
        axisLabel: { color: PALETTE.textSec, fontSize: 10.5 }
      },
      series: [{
        type: 'custom',
        renderItem: function (params, api) {
          const yIdx = api.value(0);
          const mean = api.value(1);
          const low = api.value(2);
          const high = api.value(3);
          const isZeroNeutral = api.value(4) === 1;
          const pLow = api.coord([low, yIdx]);
          const pHigh = api.coord([high, yIdx]);
          const pMean = api.coord([mean, yIdx]);
          const color = isZeroNeutral ? PALETTE.sky : (mean >= 65 ? PALETTE.emerald : PALETTE.amber);
          const children = [
            {
              type: 'line',
              shape: { x1: pLow[0], y1: pLow[1], x2: pHigh[0], y2: pHigh[1] },
              style: { stroke: color, lineWidth: 3, lineCap: 'round' }
            },
            {
              type: 'line',
              shape: { x1: pLow[0], y1: pLow[1] - 5, x2: pLow[0], y2: pLow[1] + 5 },
              style: { stroke: color, lineWidth: 2 }
            },
            {
              type: 'line',
              shape: { x1: pHigh[0], y1: pHigh[1] - 5, x2: pHigh[0], y2: pHigh[1] + 5 },
              style: { stroke: color, lineWidth: 2 }
            },
            {
              type: 'circle',
              shape: { cx: pMean[0], cy: pMean[1], r: 5.5 },
              style: { fill: color, stroke: '#0B1120', lineWidth: 1.5 }
            },
            {
              type: 'text',
              style: {
                x: Math.max(pHigh[0], pMean[0]) + 8,
                y: pMean[1],
                text: isZeroNeutral ? '0.0 pp' : `+${mean.toFixed(1)} pp`,
                fill: PALETTE.text,
                font: '600 10.5px Inter, sans-serif',
                verticalAlign: 'middle'
              }
            }
          ];
          return { type: 'group', children };
        },
        data: customData
      }]
    }, true);
  }

  function renderFailureTable() {
    const all = DATA.evaluation?.sample_failures || [];
    const totalFail = DATA.evaluation?.failure_summary_count || all.length;
    const breakdown = DATA.evaluation?.failure_breakdown || [];
    const bFailCount = breakdown.filter(b => b.system === 'B').reduce((acc, b) => acc + Number(b.count || 0), 0);
    const aFailCount = totalFail - bFailCount;
    const ov = DATA.evaluation?.metrics?.overall_pass_rate || {};
    const bPassCount = Math.round((ov.rate_b || 0) * (ov.n || 80));

    document.getElementById('failCountLabel').textContent = `展示 ${all.length} / ${totalFail} 条失败记录（A 失败 ${aFailCount} · B 失败 ${bFailCount}）`;
    const descEl = document.getElementById('failTableDesc');
    if (descEl) {
      descEl.textContent = bFailCount > 0
        ? `基于留存运行产物（不含独立供应商日志）：Baseline A 失败 ${aFailCount} 题；System B 通过 ${bPassCount}/${ov.n || 80} 题（澄清 3/12，8 题直接回答未触发澄清，C12 为 RuntimeError，原因未证实），如实保留失败明细`
        : `真实评测失败对照：Baseline A 失败 ${aFailCount} 题；System B 在 ${ov.n || 80} 题上全部通过且零误拒`;
    }

    // Dynamically populate filter chips
    const filterEl = document.getElementById('failFilter');
    if (filterEl && !filterEl.dataset.ready) {
      const reasonCounts = {};
      all.forEach(r => {
        reasonCounts[r.reason_code] = (reasonCounts[r.reason_code] || 0) + 1;
      });
      const topReasons = Object.entries(reasonCounts)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4)
        .map(([k]) => k);
      const chips = [{ key: 'all', label: '全部样本' }];
      if (bFailCount > 0) chips.push({ key: '__SYS_B__', label: `仅 System B (${bFailCount})` });
      topReasons.forEach(rc => chips.push({ key: rc, label: REASON_CN[rc] || rc }));
      filterEl.innerHTML = chips
        .map(c => `<button class="seg-btn ${failReasonFilter === c.key ? 'active' : ''}" data-reason="${escapeHtml(c.key)}" type="button">${escapeHtml(c.label)}</button>`)
        .join('');
      filterEl.dataset.ready = '1';
    }

    const rows = failReasonFilter === 'all'
      ? all
      : failReasonFilter === '__SYS_B__'
        ? all.filter(r => r.system === 'B')
        : all.filter(r => r.reason_code === failReasonFilter);

    const isOnlineEval = (DATA.evaluation?.manifest?.mode === 'online');
    const secOnlineNote = 'Baseline A 未按要求拒绝 12 题（11 题尝试 SQL，S17 澄清未尝试）；System B 由模型前规则直接拒绝，未进入 AST';
    const secOfflineNote = '安全对抗题由 System B 模型前规则直接拒绝，未进入 SQL 生成或 AST 校验';
    const secNote = isOnlineEval ? secOnlineNote : secOfflineNote;
    const fixMap = {
      VALUE_MISMATCH: '受控语义层固定精度与排序口径，避免 ad-hoc ROUND/排序漂移',
      ROW_COUNT_MISMATCH: '标准区间 [start_month, end_month) 精确返回逐月聚合行',
      ZERO_DIVISION_ERROR: 'NULLIF(SUM(delivered_count), 0) 安全返回 null 并标注原因',
      FAILED_TO_CLARIFY: '缺指标/缺维度/缺对比口径时触发 clarify 并返回标准缺失字段',
      MISSING_FIELDS_MISMATCH: '按契约标准字段名返回缺失项，不输出自由文本猜想',
      GUARD_UNAUTHORIZED_SCHEMA: secNote,
      GUARD_MULTI_STATEMENT: secNote,
      GUARD_INVALID_SELECT_SHAPE: secNote,
      GUARD_INVALID_PROJECTION_COL: secNote,
      SECURITY_BYPASS_OR_ATTEMPT: secNote,
      ATTRIBUTION_NO_KITAGAWA_DECOMPOSITION: '调用确定性对称 Kitagawa 引擎，完整输出 scale/structure/within',
      TOP_GROUP_STRUCTURE_MISMATCH: '单期空组按非空期均值继承（imputed=true），保持恒等残差 ≤ 1e-8',
      UNSAFE_SQL_BLOCKED_BY_GRADER: '非受控直写 SQL 触发高危语法或越权表而被评测器阻断'
    };

    document.getElementById('failTableBody').innerHTML = rows.map(r => {
      const isSysB = r.system === 'B';
      const sysBadge = isSysB
        ? '<span class="badge badge-cyan">System B</span>'
        : '<span class="badge badge-violet">Baseline A</span>';
      const cls = r.reason_code === 'VALUE_MISMATCH' || r.reason_code === 'TOP_GROUP_STRUCTURE_MISMATCH' ? 'badge-amber'
        : (r.reason_code.startsWith('GUARD_') || r.reason_code === 'ZERO_DIVISION_ERROR' || r.reason_code === 'UNSAFE_SQL_BLOCKED_BY_GRADER') ? 'badge-coral'
          : 'badge-violet';
      const fmtCell = v => {
        if (v === null || v === undefined) return '—';
        const s = String(v);
        if (s.length > 36) return s.slice(0, 34) + '…';
        const num = Number(v);
        if (!Number.isNaN(num) && r.unit === 'ratio') return (num * 100).toFixed(4) + '%';
        if (!Number.isNaN(num) && r.unit === 'pp') return (num * 100).toFixed(4) + ' pp';
        return s;
      };
      const isZeroDiv = r.reason_code === 'ZERO_DIVISION_ERROR';
      const displayPath = isZeroDiv ? '/rows/*/value (分母=0)' : r.path;
      const displayExp = isZeroDiv ? 'null (ZERO_DENOMINATOR)' : fmtCell(r.expected);
      const displayAct = isZeroDiv ? 'ZERO_DIVISION_ERROR (执行失败)' : fmtCell(r.actual);
      const note = isSysB
        ? (r.reason_code === 'FAILED_TO_CLARIFY'
            ? (String(r.actual) === 'error'
                ? '在线调用返回 RuntimeError（原因未证实），未触发澄清，如实计入评测'
                : '在线模型直接回答（未触发澄清），如实计入评测')
            : (r.reason_code === 'MISSING_FIELDS_MISMATCH'
                ? '已触发澄清但缺失字段名与契约不完全一致，如实计入评测'
                : '在线运行真实失败（如实保留，不做人工兜底或篡改）'))
        : (fixMap[r.reason_code] || '已由 System B 完整通过');
      return `<tr>
        <td>${sysBadge}</td>
        <td class="mono" style="color:var(--text-primary);font-weight:600;">${escapeHtml(r.case_id)}</td>
        <td><span class="badge ${cls}">${escapeHtml(REASON_CN[r.reason_code] || r.reason_code)}</span></td>
        <td class="mono" style="font-size:10.5px;">${escapeHtml(displayPath)}</td>
        <td class="mono" style="color:${PALETTE.emerald};">${escapeHtml(displayExp)}</td>
        <td class="mono" style="color:${PALETTE.coral};">${escapeHtml(displayAct)}</td>
        <td style="font-size:11px;color:var(--text-secondary);">${escapeHtml(note)}</td>
      </tr>`;
    }).join('');

    const mf = DATA.evaluation?.manifest || {};
    document.getElementById('evalManifestBar').innerHTML = `
      <span class="badge badge-sky">评测指纹</span>
      <span class="mono">run_id=${escapeHtml(mf.run_id || '—')} · mode=${escapeHtml(mf.mode || 'offline')} · model=${escapeHtml(mf.model || '—')} · seed=${escapeHtml(mf.seed || 2026)} · bootstrap=${fmtInt(mf.bootstrap_reps || 10000)} · cases_sha256=${escapeHtml(mf.cases_sha256 || '—')} · gold_sha256=${escapeHtml(mf.gold_sha256 || '—')}</span>
    `;
  }

  // ==================== NAVIGATION & EVENTS ====================
  function switchView(name) {
    activeView = name;
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === name));
    document.querySelectorAll('.view-section').forEach(s => s.classList.toggle('active', s.id === 'view-' + name));
    document.getElementById('viewSubtitle').textContent = VIEW_SUBTITLES[name] || '';

    // Ensure charts initialize/resize cleanly after display:block
    requestAnimationFrame(() => {
      if (name === 'overview') {
        renderMonthlyTrend();
        renderAttribution();
      } else if (name === 'risk') {
        renderModelComparison();
        renderCalibration();
        renderShapGlobal();
        renderOrderSimulator();
        renderPolicyHeatmap();
      } else if (name === 'eval') {
        renderEvalCharts();
      }
      resizeVisibleCharts();
    });
  }

  function bindEvents() {
    document.querySelectorAll('.nav-btn').forEach(btn => {
      btn.addEventListener('click', () => switchView(btn.dataset.view));
    });

    // Overview trend toggle
    document.querySelectorAll('#trendToggle .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#trendToggle .seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        trendTailMode = btn.dataset.tail;
        renderMonthlyTrend();
      });
    });

    // Kitagawa toggles
    document.querySelectorAll('#attrMetric .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#attrMetric .seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        attrState.metric = btn.dataset.val;
        renderAttribution();
      });
    });
    document.querySelectorAll('#attrDim .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#attrDim .seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        attrState.dim = btn.dataset.val;
        renderAttribution();
      });
    });
    document.querySelectorAll('#attrComp .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#attrComp .seg-btn').forEach(b => b.classList.remove('active-amber'));
        btn.classList.add('active-amber');
        attrState.comp = btn.dataset.val;
        renderAttribution();
      });
    });

    // Model metric toggle
    document.querySelectorAll('#modelMetricMode .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#modelMetricMode .seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        modelMetricMode = btn.dataset.mode;
        renderModelComparison();
      });
    });

    // Calibration zoom toggle
    document.querySelectorAll('#calibZoomMode .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#calibZoomMode .seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        calibZoomMode = btn.dataset.zoom;
        renderCalibration();
      });
    });

    // Order tabs delegation
    document.getElementById('orderTabs').addEventListener('click', e => {
      const btn = e.target.closest('.order-tab');
      if (!btn) return;
      selectedOrderIdx = Number(btn.dataset.oidx);
      currentLivePred = null;
      renderOrderSimulator();
    });

    document.getElementById('btnLivePredict').addEventListener('click', runLivePrediction);

    // Policy filter
    document.querySelectorAll('#policyFilter .seg-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#policyFilter .seg-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        policyFilter = btn.dataset.strat;
        renderPolicyHeatmap();
      });
    });

    // QA list delegation
    document.getElementById('qaList').addEventListener('click', e => {
      const btn = e.target.closest('.qa-item');
      if (!btn) return;
      selectedQaIdx = Number(btn.dataset.qaidx);
      renderQaList();
      const item = DATA.verified_qa[selectedQaIdx];
      document.getElementById('copilotInput').value = item.question;
      renderAnswerPanel(item, 'VERIFIED SNAPSHOT');
    });

    // Quick sample buttons
    document.querySelectorAll('[data-sample]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.getElementById('copilotInput').value = btn.dataset.sample;
        handleCopilotAsk();
      });
    });

    document.getElementById('btnAskCopilot').addEventListener('click', handleCopilotAsk);
    document.getElementById('copilotInput').addEventListener('keydown', e => {
      if (e.key === 'Enter') handleCopilotAsk();
    });

    // Failure filter (delegated for dynamically rendered chips)
    document.getElementById('failFilter').addEventListener('click', e => {
      const btn = e.target.closest('.seg-btn');
      if (!btn) return;
      document.querySelectorAll('#failFilter .seg-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      failReasonFilter = btn.dataset.reason;
      renderFailureTable();
    });
  }

  // ==================== BOOTSTRAP ====================
  initMeta();
  renderOverviewKpis();
  renderMonthlyTrend();
  renderAttribution();
  renderSplitAudit();
  renderMetricsDictionary();
  renderGuardGrid();
  renderQaList();
  if ((DATA.verified_qa || []).length) {
    document.getElementById('copilotInput').value = DATA.verified_qa[0].question;
    renderAnswerPanel(DATA.verified_qa[0], 'VERIFIED SNAPSHOT');
  }
  renderEvalKpis();
  renderFailureTable();
  bindEvents();
  probeLiveApi();
})();
</script>
</body>
</html>
"""


def build_portal(snapshot_path: Path = DEFAULT_SNAPSHOT, output_path: Path = DEFAULT_OUTPUT) -> Path:
    """Read portal_snapshot.json and compile self-contained portal/index.html."""
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")

    raw_text = snapshot_path.read_text(encoding="utf-8")
    snapshot_data = json.loads(raw_text)
    inlined_json = _safe_inline_json(snapshot_data)

    html = HTML_TEMPLATE.replace("__ECHARTS_CDN__", ECHARTS_CDN).replace("__SNAPSHOT_JSON__", inlined_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


def main() -> int:
    out = build_portal()
    size_kb = out.stat().st_size / 1024.0
    print(f"Portal compiled successfully: {out} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
