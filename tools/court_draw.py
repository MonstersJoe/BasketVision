"""俯视战术板的完整球场线绘制（米制 → 屏幕像素）。与 FIBA 场地几何一致。

坐标：x 沿长边 0..28.65，y 沿短边 0..15.24，原点在左底线与上边线交点。
约定：左半场"朝场内"方向为 +x，右半场为 -x。
"""
import numpy as np
import cv2

L, WD = 28.65, 15.24
BASE_OFF = 0.91
BASE_KEY = 4.24
FT_LINE = 5.79
FT_R = 1.83
BASKET = 1.60
PAINT_W = 4.88
RA_R = 1.25
CORNER_OFF = 0.90      # 底角三分线距边线
CORNER_LEN = 2.99      # 底角三分直线长度（自底线起）
PL = (WD - PAINT_W) * 0.5
PR = WD - PL


def _arc(cx, cy, r, a0_deg, a1_deg, n=120):
    th = np.linspace(np.radians(a0_deg), np.radians(a1_deg), n)
    return np.column_stack((cx + r * np.cos(th), cy + r * np.sin(th)))


def court_polylines():
    out = []
    # 外框 + 中线 + 中圈
    out.append(np.array([[0, 0], [L, 0], [L, WD], [0, WD], [0, 0]], np.float64))
    out.append(np.array([[L / 2, 0], [L / 2, WD]], np.float64))
    out.append(_arc(L / 2, WD / 2, FT_R, 0, 360, 160))

    for right in (False, True):
        def f(v, _r=right):
            return (L - v) if _r else v

        # 禁区矩形
        out.append(np.array([[f(0), PL], [f(FT_LINE), PL], [f(FT_LINE), PR],
                             [f(0), PR], [f(0), PL]], np.float64))
        # 罚球圈（整圆）
        out.append(_arc(f(FT_LINE), WD / 2, FT_R, 0, 360, 140))
        # 底线外沿短线
        out.append(np.array([[f(0), BASE_OFF], [f(BASE_KEY), BASE_OFF]], np.float64))
        out.append(np.array([[f(0), WD - BASE_OFF], [f(BASE_KEY), WD - BASE_OFF]], np.float64))

        # 限制区半圆：朝场内
        if right:
            out.append(_arc(f(BASKET), WD / 2, RA_R, 90, 270, 60))
        else:
            out.append(_arc(f(BASKET), WD / 2, RA_R, -90, 90, 60))

        # 篮板
        out.append(np.array([[f(BASKET - 0.15), WD / 2 - 0.90],
                             [f(BASKET - 0.15), WD / 2 + 0.90]], np.float64))

        # 三分：底角直线（平行边线）+ 圆弧（朝场内）
        for yline in (CORNER_OFF, WD - CORNER_OFF):
            out.append(np.array([[f(0), yline], [f(CORNER_LEN), yline]], np.float64))

        ex = CORNER_LEN - BASKET                  # 端点相对篮筐的 x 偏移
        ey = (WD - CORNER_OFF) - WD / 2           # 上侧端点相对篮筐的 y 偏移
        r3 = float(np.hypot(ex, ey))
        a = float(np.degrees(np.arctan2(ey, ex)))  # 端点角度（正）
        if right:
            out.append(_arc(f(BASKET), WD / 2, r3, 180 - a, 180 + a, 140))
        else:
            out.append(_arc(f(BASKET), WD / 2, r3, -a, a, 140))
    return out


def draw_court(img, ox, oy, sc, color=(70, 82, 98), lw=1):
    """ox/oy = 球场 (0,0) 的像素位置；sc = 像素/米"""
    for pl in court_polylines():
        for i in range(len(pl) - 1):
            p1 = (int(round(ox + pl[i][0] * sc)), int(round(oy + pl[i][1] * sc)))
            p2 = (int(round(ox + pl[i + 1][0] * sc)), int(round(oy + pl[i + 1][1] * sc)))
            cv2.line(img, p1, p2, color, lw, cv2.LINE_AA)
    return img
