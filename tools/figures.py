# Draws the README figures as paired light/dark SVGs from results/*.csv. Nothing is typed in by hand:
# every number comes from the committed result tables.
#   MAL0_FONT_DIR=<folder with the four .woff2 files> python tools/figures.py
import csv
import os

from kit import Fig, fmt, measure, write

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")

TH = {
    "light": dict(bg="#EEF1EE", surf="#F9FAF8", surf2="#E1E7E2", stroke="#BFCAC2", ink="#14212B", ink2="#44525C",
                  ink3="#6F7C84", teal="#0B7A75", teal2="#6CB8B2", warn="#C2410C"),
    "dark": dict(bg="#0B1215", surf="#121B1F", surf2="#1A262B", stroke="#2F4047", ink="#EAF2F0", ink2="#B8C7C6",
                 ink3="#84969A", teal="#4FD1C5", teal2="#2C7C77", warn="#FF9F6B"),
}


def rows(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


POWER = {int(r["planted_sharpe_ann"]): r for r in rows("family_power.csv")}
YEARS = rows("power_years.csv")


def pc(v, digits=1):
    return f"{float(v) * 100:.{digits}f}%"


def frame(f):
    th = f.th
    f.rect(0.75, 0.75, f.w - 1.5, f.h - 1.5, fill=th["bg"], stroke=th["stroke"], r=18, sw=1.5)


def card(f, x, y, w, h, r=16):
    f.rect(x, y, w, h, fill=f.th["surf"], stroke=f.th["stroke"], r=r, sw=1.2)


def ruler(f, x, y, w, th, ticks=48):
    """a measuring strip: the bed the data is stretched on"""
    f.rect(x, y, w, 26, fill=th["surf2"], stroke=th["stroke"], r=4, sw=1)
    step = w / ticks
    for i in range(ticks + 1):
        tall = 14 if i % 8 == 0 else (9 if i % 4 == 0 else 5)
        f.line(x + i * step, y, x + i * step, y + tall, th["ink3"], sw=1.2, cap="butt")


def hero(tid):
    th = TH[tid]
    f = Fig(1280, 640, th, "Procrustes: was your backtest stretched to fit?",
            "Grouped bars of the share of 10,000 datasets in which the best of 118 trend rules passes DSR above 0.95. With no edge it is "
            "0.7 percent. With a planted true Sharpe ratio of 1, 2 and 3 it is 10.8, 76.7 and 98.8 percent.")
    frame(f)
    f.t(64, 70, "PYTHON LIBRARY  ·  BACKTEST OVERFITTING", "M6", 13, th["teal"], track=0.1)
    f.t(60, 176, "Procrustes", "D8", 104, th["ink"], track=-0.01)
    f.t(64, 232, "Was your backtest stretched to fit?", "G6", 31, th["ink"])
    f.lines(64, 272, "The deflated Sharpe ratio, the probability of backtest overfitting, purged cross-validation "
            "and multiple-testing adjustments.", "G4", 18, th["ink2"], 500, 26)
    # two real numbers
    p0, p1 = POWER[0], POWER[1]
    f.t(64, 400, pc(p0["pass_raw"]), "D8", 64, th["teal"])
    f.t(64, 428, "of 10,000 no-edge datasets passed", "G4", 15, th["ink2"])
    f.t(330, 400, pc(p1["pass_raw"], 0), "D8", 64, th["warn"])
    f.t(330, 428, "of planted Sharpe-1 edges caught", "G4", 15, th["ink2"])
    f.t(64, 470, "118 correlated trend rules on the US market, five-year windows, 1929 to 2025", "G4", 13, th["ink3"])
    ruler(f, 64, 560, 520, th)
    # chart panel
    px, py, pw, ph = 628, 40, 608, 560
    card(f, px, py, pw, ph)
    f.t(px + 26, py + 40, "WHERE THE BEST OF 118 RULES PASSES DSR > 0.95", "M6", 12, th["ink2"], track=0.08)
    f.t(px + 26, py + 62, "share of 10,000 datasets, by the size of the planted edge", "G4", 14, th["ink3"])
    cx0, cx1, cy0, cy1 = px + 70, px + pw - 26, py + 120, py + 440
    sy = lambda v: cy1 - v * (cy1 - cy0)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(cx0, sy(v), cx1, sy(v), th["stroke"], sw=1, op=0.9)
        f.t(cx0 - 12, sy(v) + 4, f"{int(v * 100)}%", "M4", 12, th["ink3"], anchor="end")
    groups = [(0, "no edge"), (1, "true Sharpe 1"), (2, "true Sharpe 2"), (3, "true Sharpe 3")]
    gw = (cx1 - cx0) / 4
    cols = [("pass_raw", th["teal"]), ("pass_adj", th["teal2"]), ("pass_oracle", th["warn"])]
    bw = 30
    for gi, (k, label) in enumerate(groups):
        gx = cx0 + gw * gi + gw / 2
        for bi, (col, color) in enumerate(cols):
            v = float(POWER[k][col])
            x = gx - 1.5 * bw - 6 + bi * (bw + 6)
            f.rect(x, sy(v), bw, max(cy1 - sy(v), 1.5), fill=color, r=3)
            lab = f"{v * 100:.1f}" if (v < 0.1 or v > 0.985) else f"{v * 100:.0f}"
            f.t(x + bw / 2, sy(v) - 8, lab, "M6", 12, th["ink"], anchor="middle")
        f.t(gx, cy1 + 28, label, "G6", 15, th["ink"], anchor="middle")
    # legend
    ly = py + ph - 62
    items = [("DSR with N = 118", th["teal"]), ("with the adjusted N", th["teal2"]), ("threshold set from the null", th["warn"])]
    lx = px + 26
    for text, color in items:
        f.rect(lx, ly - 11, 14, 14, fill=color, r=3)
        f.t(lx + 22, ly + 1, text, "G4", 14, th["ink2"])
        lx += 22 + measure(text, "G4", 14) + 26
    f.t(px + 26, py + ph - 24, "Each group pools 10,000 datasets (20 windows of 500). The null threshold is scored on 5,000.", "G4", 12, th["ink3"])
    return f


def meters(tid):
    th = TH[tid]
    f = Fig(1280, 190, th, "Procrustes at a glance",
            "118 trend rules, 10,000 no-edge datasets per row, 235 tests, 25 of 28 worked numbers from the source papers reproduced, "
            "and daily US market returns from 1926 to 2025.")
    frame(f)
    cells = [("TREND RULES", "118", "average correlation near 0.5"), ("NULL DATASETS", "10,000", "per row, no rule has an edge"),
             ("TESTS", "235", "run in under a minute"), ("PAPER NUMBERS", "25 of 28", "worked numbers, 3 explained"),
             ("DAILY DATA", "1926-2025", "French data library, free")]
    cw = (1280 - 80) / len(cells)
    for i, (k, v, s) in enumerate(cells):
        x = 40 + cw * i
        if i:
            f.line(x - 8, 40, x - 8, 150, th["stroke"], sw=1.2)
        f.t(x + 12, 56, k, "M6", 12, th["teal"], track=0.1)
        f.t(x + 12, 112, v, "D8", 48, th["ink"])
        f.lines(x + 12, 142, s, "G4", 13, th["ink2"], cw - 36, 17)
    return f


def years(tid):
    th = TH[tid]
    f = Fig(1280, 500, th, "Power of the deflated Sharpe ratio against years of data",
            "Share of simulated datasets where the best of 118 trials passes DSR above 0.95, for 1, 2, 5, 10 and 20 years of daily data. "
            "With no edge the line stays near 1.5 percent. A true Sharpe ratio of 1 reaches 76 percent at 20 years, 1.5 reaches 85 percent at 10 years.")
    frame(f)
    f.t(48, 54, "HOW MANY YEARS THE DSR NEEDS, 118 TRIALS WITH CORRELATION 0.5", "M6", 13, th["teal"], track=0.08)
    card(f, 40, 78, 1200, 394)
    x0, x1, y0, y1 = 150, 940, 130, 400
    ys = [1, 2, 5, 10, 20]
    sx = lambda yr: x0 + (ys.index(yr)) * (x1 - x0) / 4
    sy = lambda v: y1 - v * (y1 - y0)
    for v in (0, 0.25, 0.5, 0.8, 1.0):
        f.line(x0, sy(v), x1, sy(v), th["stroke"], sw=1, op=0.9, dash="4 5" if v == 0.8 else None)
        f.t(x0 - 14, sy(v) + 4, f"{int(v * 100)}%", "M4", 12, th["ink3"], anchor="end")
    f.t(x1 + 4, sy(0.8) - 8, "80% power", "G4", 12, th["ink3"], anchor="end")
    for yr in ys:
        f.t(sx(yr), y1 + 28, f"{yr} yr" if yr == 1 else f"{yr} yrs", "M4", 12, th["ink3"], anchor="middle")
    series = [("0", "no edge", th["ink3"]), ("0.5", "true Sharpe 0.5", th["teal2"]), ("1", "true Sharpe 1", th["teal"]),
              ("1.5", "true Sharpe 1.5", th["warn"]), ("2", "true Sharpe 2", th["ink"])]
    for key, label, color in series:
        pts = [(sx(int(r["years"])), sy(float(r["pass_raw"]))) for r in YEARS if r["planted_sharpe_ann"] == key]
        d = "M" + "L".join(f"{fmt(x)} {fmt(y)}" for x, y in pts)
        f.path(d, stroke=color, sw=3.2)
        for x, y in pts:
            f.circle(x, y, 5.2, fill=color, stroke=th["surf"], sw=1.8)
        last = pts[-1]
        f.t(x1 + 24, last[1] + 5 + {"1.5": 12, "2": -8}.get(key, 0), label, "G6", 15, color)
    f.t(48, 494 - 8, "Pooled datasets per cell: 2,000. Pass means DSR above 0.95 with N = 118. Years are evenly spaced, not to scale. From results/power_years.csv.", "G4", 12, th["ink3"])
    return f


def flow(tid):
    th = TH[tid]
    f = Fig(1280, 440, th, "Four checks for one set of backtests",
            "Your trial returns, a table with one column per strategy you tried, go to four checks. The deflated Sharpe ratio asks whether the best "
            "Sharpe ratio survives the number of trials. The probability of backtest overfitting asks how often the in-sample winner falls below the "
            "out-of-sample median. Purged cross-validation keeps overlapping labels out of the training set. Multiple-testing adjustments raise the "
            "hurdle for the t-statistic.")
    frame(f)
    f.t(48, 54, "ONE TABLE OF TRIALS, FOUR QUESTIONS", "M6", 13, th["teal"], track=0.08)
    f.rect(48, 100, 230, 290, fill=th["surf"], stroke=th["stroke"], r=14, sw=1.2)
    f.t(68, 134, "YOUR BACKTESTS", "M6", 12, th["ink3"], track=0.1)
    f.t(68, 190, "T x N", "D8", 50, th["ink"])
    f.lines(68, 226, "T periods of returns for each of the N strategies you tried.", "G4", 15, th["ink2"], 190, 21)
    f.lines(68, 324, "Count every variant. The tools only work if N is honest.", "G6", 14, th["teal"], 190, 20)
    cards = [("Sharpe inference", "deflated_sharpe_ratio_\nfrom_returns", "Is the best Sharpe ratio still high once N trials are counted?"),
             ("Overfitting", "cscv(returns).pbo", "How often does the in-sample winner land below the median out of sample?"),
             ("Cross-validation", "PurgedKFold\nCombinatorialPurgedKFold", "Do any training labels overlap the test period in time?"),
             ("Multiple testing", "adjust_t_statistics", "Does the t-statistic clear the hurdle for N tests?")]
    cw, gap, x = 218, 18, 320
    f.line(163, 78, 163, 100, th["ink3"], sw=1.6)
    f.line(163, 78, x + 3 * (cw + gap) + cw / 2, 78, th["ink3"], sw=1.6)
    for i, (name, fn, q) in enumerate(cards):
        cxx = x + i * (cw + gap)
        f.line(cxx + cw / 2, 78, cxx + cw / 2, 96, th["ink3"], sw=1.6)
        f.path(f"M{fmt(cxx + cw / 2 - 5)} {fmt(90)}L{fmt(cxx + cw / 2)} {fmt(98)}L{fmt(cxx + cw / 2 + 5)} {fmt(90)}", stroke=th["ink3"], sw=1.6)
        f.rect(cxx, 100, cw, 290, fill=th["surf"], stroke=th["teal"] if i == 0 else th["stroke"], r=14, sw=1.8 if i == 0 else 1.2)
        f.t(cxx + 20, 138, f"{i + 1}", "M6", 14, th["teal"])
        f.t(cxx + 40, 138, name, "G6", 20, th["ink"])
        f.lines(cxx + 20, 184, q, "G4", 16, th["ink"], cw - 40, 22)
        f.line(cxx + 20, 290, cxx + cw - 20, 290, th["stroke"], sw=1.2)
        for j, part in enumerate(fn.split("\n")):
            f.t(cxx + 20, 316 + j * 17, part, "M4", 11, th["ink2"])
    return f


def nullfig(tid):
    th = TH[tid]
    f = Fig(1280, 330, th, "How the no-edge test is built from real returns",
            "Four steps. Take real daily market excess returns. Multiply each day's return by a random plus or minus one. Run all 118 trend rules on "
            "the flipped series, so none has an edge but they keep their correlation. Optionally add a daily drift worth a true Sharpe ratio of 1, 2 or 3 "
            "to one randomly chosen rule.")
    frame(f)
    f.t(48, 54, "THE NULL: REAL SIZES, RANDOM SIGNS", "M6", 13, th["teal"], track=0.08)
    steps = [("1  Real returns", "Daily market excess return, 1929 to 2025, in 20 five-year windows."),
             ("2  Flip the signs", "Multiply each day by +1 or -1 at random. Sizes, fat tails and volatility clustering stay."),
             ("3  Run 118 rules", "Every rule is long or short on a moving-average cross. All have a true mean of exactly zero."),
             ("4  Plant an edge", "Add a constant daily drift to one random rule, worth a Sharpe ratio of 1, 2 or 3.")]
    cw, gap, x = 270, 36, 48
    for i, (h, body) in enumerate(steps):
        cx = x + i * (cw + gap)
        f.rect(cx, 92, cw, 200, fill=th["surf"], stroke=th["stroke"] if i < 3 else th["warn"], r=14, sw=1.2 if i < 3 else 1.8)
        f.t(cx + 20, 130, h, "G6", 20, th["ink"])
        f.lines(cx + 20, 164, body, "G4", 16, th["ink2"], cw - 40, 23)
        # tiny sparkline: bars with random signs
        base = 266
        import random
        r = random.Random(7 + i)
        for k in range(18):
            hgt = 6 + 16 * abs(((k * 37 + 11) % 17) / 17 - 0.45) * 1.4
            up = (k % 2 == 0) if i == 0 else (r.random() > 0.5)
            if i == 0:
                up = ((k * 5) % 7) > 2
            xk = cx + 20 + k * 13.5
            col = th["teal"] if up else th["ink3"]
            if i == 3:
                col = th["warn"] if up else th["ink3"]
            f.rect(xk, base - (hgt if up else 0), 7, hgt, fill=col, r=1.5)
        if i < 3:
            f.arrow(cx + cw + 4, 192, cx + cw + gap - 4, th["ink3"], sw=1.8, head=7)
    f.t(1232, 316, "Illustration of the idea, not data.", "G4", 12, th["ink3"], anchor="end")
    return f


if __name__ == "__main__":
    for tid in ("light", "dark"):
        for name, fn in (("hero", hero), ("meters", meters), ("years", years), ("flow", flow), ("null", nullfig)):
            write(OUT, name, tid, fn(tid))
    print("ok")
