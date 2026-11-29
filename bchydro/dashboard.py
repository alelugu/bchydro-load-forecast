"""Data, answers and charts for the Gradio app (app.py).

Every view follows the same pattern, so a reader always knows what they are looking at:
    question  - the tab's heading (in app.py)
    answer    - one sentence computed from the data (the functions below return it first)
    action    - what an operator should do, where there is something to do
    chart     - titled with the finding, units on every axis and tooltip
Everything reads the one SQLite database.
"""
from __future__ import annotations

import json
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import config, db
from .modeling import features as F
from .modeling import models as M
from .modeling.forecast_job import one_run_per_day

TZ = config.LOCAL_TZ
LIVE = "retrained"

# Plain-language names for the four model versions.
VERSION_LABEL = {"retrained": "Live forecast (self-correcting)",
                 "bias_corrected": "Original model + daily bias fix",
                 "frozen": "Original model (never updated)",
                 "baseline": "Same hour last week"}
LABEL_VERSION = {v: k for k, v in VERSION_LABEL.items()}
# Distinct hues (not two blues); grey for the baseline, black for what happened.
COLOR = {"actual": "#111827", "retrained": "#1d4ed8", "bias_corrected": "#7c3aed",
         "frozen": "#ea580c", "baseline": "#9ca3af", "whatif": "#db2777", "temp": "#0891b2"}
# Neutral for Normal so only days that need attention stand out; labels always beside the colour.
ALERT_COLOR = {"Normal": "#64748b", "High alert": "#f59e0b", "Critical alert": "#dc2626"}
ALERT_TINT = {"Normal": "rgba(255,255,255,0)", "High alert": "rgba(245,158,11,0.16)", "Critical alert": "rgba(220,38,38,0.16)"}
ALERT_MARK = {"Normal": "⚪", "High alert": "🟠", "Critical alert": "🔴"}
ACTIONS = {
    "Normal": "No action needed. The lowest-demand hours (shaded) are the best candidates for exports through Powerex.",
    "High alert": "Check reserve and import availability for the evening peak (16:00-20:00) and hold back reservoir water where possible.",
    "Critical alert": "Line up imports now, defer planned maintenance, and prepare a conservation appeal.",
}
SHORT_ACTIONS = {"Normal": "No action; look for export hours",
                 "High alert": "Check reserves and imports for 16:00-20:00",
                 "Critical alert": "Arrange imports, defer maintenance, prepare appeal"}
DEFAULT_PCT = (75, 95)
CITY_COL = {"Provincial (population-weighted)": "temp_w", "Vancouver": "temp_van", "Victoria": "temp_vic",
            "Kelowna": "temp_kel", "Prince George": "temp_pg"}
PRESETS = ["Last 7 days", "Last 30 days", "Winter 2025-26 (Nov-Feb)", "Full year since cutoff", "Custom"]
CORRECTION_PRESETS = [p for p in PRESETS if not p.startswith("Winter")]   # Self-correction period options
GROUPS = ["Temperature", "Hour of day", "Day type"]
FONT = dict(family="Arial, Helvetica, sans-serif", size=13, color="#1f2937")


def layout(fig: go.Figure, title: str, height: int = 420, legend_below: bool = True, **kw) -> go.Figure:
    kw.setdefault("margin", dict(l=70, r=30, t=60, b=50))
    fig.update_layout(template="plotly_white", height=height, font=FONT,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      title=dict(text=title, x=0, xanchor="left", font=dict(size=16)),
                      legend=dict(orientation="h", y=-0.2, x=0) if legend_below else dict(),
                      hoverlabel=dict(font_size=13), **kw)
    return fig


def mw(x: float) -> str:
    return f"{x:,.0f} MW"


# ---------------------------------------------------------------- data access
def _mtime() -> float:
    p = Path(config.DB_PATH)
    return p.stat().st_mtime if p.exists() else 0.0


def refresh() -> None:
    """Fetch a newer published database if configured; the cache below is keyed on the
    file's modification time, so a new download is picked up automatically."""
    try:
        db.refresh_db_if_stale()
    except Exception:  # noqa: BLE001 - keep serving the copy on disk
        pass


@lru_cache(maxsize=2)
def _cached(mtime: float) -> dict:
    con = db.connect(read_only=True)
    load = F.load_series(con)
    scores = pd.read_sql("""
        SELECT r.run_id, r.phase, r.model_name, r.issued_at, r.trigger, r.accepted, f.target_ts_utc,
               f.yhat_mw, f.yhat_lo_mw, f.yhat_hi_mw, f.bias_mw, l.load_mw AS actual_mw
        FROM forecasts f JOIN model_runs r ON r.run_id = f.run_id
        LEFT JOIN load_hourly l ON l.ts_utc = f.target_ts_utc
        WHERE r.model_name != 'outlook'""", con)
    scores = one_run_per_day(scores)      # the job runs twice a day: keep one forecast per version and day
    t = pd.to_datetime(scores["target_ts_utc"], utc=True).dt.tz_convert(TZ)
    scores["t"], scores["day"], scores["hour"] = t, pd.to_datetime(t.dt.date), t.dt.hour
    scores["err"] = scores["actual_mw"] - scores["yhat_mw"]
    scores["ape"] = scores["err"].abs() / scores["actual_mw"] * 100
    runs = pd.read_sql("SELECT * FROM model_runs", con)
    ingest = pd.read_sql("SELECT * FROM ingest_log ORDER BY id DESC LIMIT 200", con)
    val = con.execute("SELECT model_json FROM model_store WHERE name='validation'").fetchone()
    cal = F.calendar_frame(con)
    # daily provincial temperature for grouping errors by how cold the day was
    wx = F.weather_frame(con, pd.Timestamp(config.CUTOFF, tz=TZ) - pd.Timedelta(days=2), load.index.max(), "train")
    day_temp = wx["temp_w"].groupby(wx.index.tz_convert(TZ).date).mean()
    day_temp.index = pd.to_datetime(day_temp.index)
    return dict(load=load, scores=scores, runs=runs, ingest=ingest, cal=cal, day_temp=day_temp,
                validation=json.loads(val[0]) if val else None)


def data() -> dict:
    return _cached(_mtime())


def last_actual_day() -> pd.Timestamp:
    last = data()["load"].index.max().tz_convert(TZ)
    return pd.Timestamp(last.date()) - (pd.Timedelta(0) if last.hour == 23 else pd.Timedelta(days=1))


def winter_daily_peaks() -> pd.Series:
    load = data()["load"]
    loc = load.index.tz_convert(TZ)
    s = load[(loc.month.isin([11, 12, 1, 2])) & (loc < pd.Timestamp(config.CUTOFF, tz=TZ))]
    return s.groupby(s.index.tz_convert(TZ).date).max()


def record_peak() -> tuple[float, pd.Timestamp]:
    """The highest hour in the load data and when it happened (12,334 MW on 12 Jan 2024 as of Nov 2026)."""
    load = data()["load"]
    return float(load.max()), load.idxmax().tz_convert(TZ)


def thresholds(watch_pct: float = DEFAULT_PCT[0], high_pct: float = DEFAULT_PCT[1]) -> tuple[float, float]:
    p = winter_daily_peaks()
    return float(np.percentile(p, watch_pct)), float(np.percentile(p, high_pct))


def threshold_note(watch_pct: float, high_pct: float) -> str:
    w, h = thresholds(watch_pct, high_pct)
    return (f"**High alert** from **{mw(w)}** · **Critical alert** from **{mw(h)}** (or within 3% of the "
            f"{record_peak()[0]:,.0f} MW record). Set as percentiles of winter daily peaks, 2015 to Nov 2025.")


def level(peak: float, thr: tuple[float, float]) -> str:
    if peak >= thr[1] or peak >= 0.97 * record_peak()[0]:
        return "Critical alert"
    return "High alert" if peak >= thr[0] else "Normal"


def status_line() -> str:
    d = data()
    last = d["load"].index.max().tz_convert(TZ)
    ok = d["ingest"][d["ingest"]["status"] == "ok"]
    ran = pd.to_datetime(ok["ran_at"].iloc[0], utc=True).tz_convert(TZ) if len(ok) else None
    parts = [f"**Actual load up to** {last:%a %d %b, %H:00}"]
    if ran is not None:
        parts.append(f"**data refreshed** {ran:%a %d %b %H:%M}")
    note = (" BC Hydro posts yesterday's data each weekday morning and nothing on weekends "
            "(Monday's update covers Friday to Sunday). All times Pacific.")
    return " · ".join(parts) + "." + note


BAD_DATE = "Dates must look like 2026-11-24 (YYYY-MM-DD), and the start must come before the end."


def parse_day(text: str) -> pd.Timestamp | None:
    """A date typed by the user, or None if it is not a date."""
    try:
        t = pd.Timestamp(str(text).strip())
    except (ValueError, TypeError):
        return None
    return None if pd.isna(t) else t.normalize().tz_localize(None)


def period(preset: str, start: str = "", end: str = "") -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """The days a preset covers. Raises ValueError(BAD_DATE) for unreadable custom dates."""
    last = last_actual_day()
    if preset == "Last 7 days":
        return last - pd.Timedelta(days=6), last, "the last 7 days"
    if preset == "Last 30 days":
        return last - pd.Timedelta(days=29), last, "the last 30 days"
    if preset.startswith("Winter"):
        return pd.Timestamp("2025-11-16"), pd.Timestamp("2026-02-28"), "winter 2025-26"
    if preset.startswith("Full"):
        return pd.Timestamp("2025-11-16"), last, "the year since the cutoff"
    a, b = parse_day(start), parse_day(end)
    if a is None or b is None or a > b:
        raise ValueError(BAD_DATE)
    return a, b, f"{a:%d %b %Y} to {b:%d %b %Y}"


def _help(text: str) -> str:
    return text.strip()


# ================================================================ OPERATE: Tomorrow
def latest_live_day() -> tuple[pd.Timestamp | None, str]:
    s = data()["scores"]
    s = s[s["model_name"] == LIVE]
    if not len(s):
        return None, "none"
    live = s[s["phase"] == "live"]
    if len(live):
        return live["day"].max(), "live"
    return s["day"].max(), "backtest"


def _run_for(version: str, day: pd.Timestamp) -> pd.DataFrame:
    s = data()["scores"]
    r = s[(s["model_name"] == version) & (s["day"] == day)]
    if r["phase"].eq("live").any():
        r = r[r["phase"] == "live"]
    r = r[r["run_id"] == r["run_id"].max()]
    return r.sort_values("t")


def whatif_delta(run: pd.DataFrame, version: str, shift: float) -> np.ndarray | None:
    """MW change if every temperature were `shift` degrees different: the model run on the
    same weather twice, once shifted. Corrections stay as they were."""
    if shift == 0 or version == "baseline" or not len(run):
        return None
    con = db.connect(read_only=True)
    model = (M.load(con, "champion") if version == "retrained" else None) or M.load(con, "frozen")
    idx = pd.DatetimeIndex(pd.to_datetime(run["target_ts_utc"], utc=True))
    live = run["phase"].iloc[0] == "live"
    wx = F.weather_frame(con, idx[0] - pd.Timedelta(days=4), idx[-1], "live" if live else "replay",
                         run["issued_at"].iloc[0] if live else None)
    d = data()
    base = model.predict(F.build(idx, d["load"], wx, d["cal"]))["yhat"].to_numpy()
    shifted = model.predict(F.build(idx, d["load"], wx, d["cal"], temp_shift_c=shift))["yhat"].to_numpy()
    return shifted - base


def _threshold_lines(fig, thr, peak, row=None, col=None, x_label=True):
    kw = dict(row=row, col=col) if row else {}
    lines = [("High alert", thr[0], ALERT_COLOR["High alert"]), ("Critical alert", thr[1], ALERT_COLOR["Critical alert"])]
    rec = record_peak()[0]
    if peak > 0.85 * rec:
        lines.append(("Record", rec, "#374151"))
    for name, y, c in lines:
        fig.add_hline(y=y, line=dict(color=c, dash="dot", width=1.5),
                      annotation=dict(text=f"{name} {y:,.0f} MW" if x_label else name, font=dict(color=c, size=12),
                                      xanchor="right", x=1, yanchor="bottom"), **kw)


def tomorrow(shift: float, watch_pct: float, high_pct: float):
    """Answer, action and chart for the newest day-ahead forecast."""
    day, phase = latest_live_day()
    if day is None:
        return "No forecasts yet: run the replay and the daily job.", "", go.Figure()
    run = _run_for(LIVE, day)
    thr = thresholds(watch_pct, high_pct)
    peak_i = run["yhat_mw"].idxmax()
    peak, peak_t = float(run.loc[peak_i, "yhat_mw"]), run.loc[peak_i, "t"]
    lvl = level(peak, thr)
    headroom = thr[0] - peak
    room = (f"{mw(headroom)} below the High alert level" if headroom > 0
            else f"{mw(-headroom)} above the High alert level" if peak < thr[1] else f"{mw(peak - thr[1])} above the Critical alert level")
    issued = pd.to_datetime(run["issued_at"].iloc[0], utc=True).tz_convert(TZ)
    answer = (f"### {ALERT_MARK[lvl]} {day:%A %d %B}: peak **{mw(peak)} at {peak_t:%H:00}**, level **{lvl}** "
              f"({room}).\n"
              f"Total energy {run['yhat_mw'].sum() / 1000:,.1f} GWh. "
              f"Forecast issued {issued:%a %d %b %H:%M}.")
    if phase != "live" or day < pd.Timestamp.now(tz=TZ).normalize().tz_localize(None):
        answer += (f"\n\n*This is the newest forecast in the database. A newer one appears after the next daily "
                   f"run and database refresh.*")
    delta = whatif_delta(run, LIVE, shift)
    if delta is not None:
        wpeak = float((run["yhat_mw"] + delta).max())
        answer += (f"\n\n**What if it were {abs(shift):.0f} °C {'colder' if shift < 0 else 'warmer'}?** "
                   f"Peak {mw(wpeak)} ({wpeak - peak:+,.0f} MW), level **{level(wpeak, thr)}**.")
    action = f"**What to do:** {ACTIONS[lvl]}"

    fig = go.Figure()
    x = run["t"]
    low = run.nsmallest(6, "yhat_mw")["t"]
    for t in low:
        fig.add_vrect(x0=t - pd.Timedelta(minutes=30), x1=t + pd.Timedelta(minutes=30),
                      fillcolor="rgba(8,145,178,0.10)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Lowest-demand hours (export window)",
                             marker=dict(symbol="square", size=12, color="rgba(8,145,178,0.25)")))
    fig.add_trace(go.Scatter(x=x, y=run["yhat_hi_mw"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=run["yhat_lo_mw"], fill="tonexty", fillcolor="rgba(29,78,216,0.14)",
                             line=dict(width=0), name="Likely range (80% of hours fall inside)",
                             hovertemplate="%{y:,.0f} MW<extra>low end</extra>"))
    fig.add_trace(go.Scatter(x=x, y=run["yhat_mw"], name="Forecast", line=dict(color=COLOR["retrained"], width=3),
                             hovertemplate="%{x|%H:00}: <b>%{y:,.0f} MW</b><extra>forecast</extra>"))
    if delta is not None:
        fig.add_trace(go.Scatter(x=x, y=run["yhat_mw"] + delta, name=f"If {abs(shift):.0f} °C {'colder' if shift < 0 else 'warmer'}",
                                 line=dict(color=COLOR["whatif"], dash="dash", width=2),
                                 hovertemplate="%{y:,.0f} MW<extra>what-if</extra>"))
    if run["actual_mw"].notna().any():
        fig.add_trace(go.Scatter(x=x, y=run["actual_mw"], name="Actual", line=dict(color=COLOR["actual"], width=2),
                                 hovertemplate="%{y:,.0f} MW<extra>actual</extra>"))
    _threshold_lines(fig, thr, peak)
    fig.add_annotation(x=peak_t, y=peak, text=f"<b>Peak {peak:,.0f} MW</b><br>{peak_t:%H:00}", showarrow=True,
                       arrowhead=0, ay=-45, font=dict(color=COLOR["retrained"]), bgcolor="white")
    top = max(thr[0], float(run["yhat_hi_mw"].max()), float((run["yhat_mw"] + (delta if delta is not None else 0)).max()))
    layout(fig, f"Hourly demand forecast for {day:%A %d %B %Y}", height=440, hovermode="x unified",
           yaxis=dict(title="Demand (MW)", range=[float(run["yhat_lo_mw"].min()) * 0.95, top * 1.06]),
           xaxis=dict(title="Hour (Pacific time)", type="date", tickformat="%H:00", dtick=3 * 3600000))
    return answer, action, fig


TOMORROW_HELP = _help("""
**Blue line**: the forecast for each hour. **Blue band**: the likely range; in the past year about 80% of
actual hours fell inside it. **Dotted lines**: the High alert and Critical alert levels from the alert settings.
**Shaded hours**: the six lowest-demand hours, the cheapest time to export.
The **what-if slider** reruns the model with every temperature moved, to show how much a colder
day than forecast would add. Forecasts are made at 09:30 for the next day.
""")


# ================================================================ OPERATE: This week
def this_week(watch_pct: float, high_pct: float, temp_source: str):
    con = db.connect(read_only=True)
    r = con.execute("SELECT run_id, issued_at FROM model_runs WHERE model_name='outlook' ORDER BY run_id DESC LIMIT 1").fetchone()
    if r is None:
        return "No outlook yet: the daily job writes it.", go.Figure(), pd.DataFrame()
    f = pd.read_sql("SELECT target_ts_utc, yhat_mw, yhat_lo_mw, yhat_hi_mw FROM forecasts WHERE run_id=?", con, params=[r[0]])
    f["t"] = pd.to_datetime(f["target_ts_utc"], utc=True).dt.tz_convert(TZ)
    f["day"] = f["t"].dt.date
    g = f.loc[f.groupby("day")["yhat_mw"].idxmax()].set_index("day")
    thr = thresholds(watch_pct, high_pct)
    idx = pd.DatetimeIndex(pd.to_datetime(f["target_ts_utc"], utc=True))
    wx = F.weather_frame(con, idx[0], idx[-1], "live", r[1])
    tt = wx[CITY_COL[temp_source]].groupby(wx.index.tz_convert(TZ).date)
    tmin, tmean = tt.min().reindex(g.index), tt.mean().reindex(g.index)
    g["level"] = [level(p, thr) for p in g["yhat_mw"]]
    labels = [f"{pd.Timestamp(d):%a %d %b}" for d in g.index]
    n = len(g)
    worst = g["yhat_mw"].idxmax()
    wl = g.loc[worst, "level"]
    counts = g["level"].value_counts()
    flagged = ", ".join(f"{counts[l]} {l} day{'s' if counts[l] != 1 else ''}" for l in ["Critical alert", "High alert"] if l in counts) or "no alert days"
    overall = "Critical alert" if "Critical alert" in counts else "High alert" if "High alert" in counts else "Normal"
    answer = (f"### {ALERT_MARK[wl]} Highest peak in the next {n} days: **{pd.Timestamp(worst):%A %d %b}, "
              f"{mw(g.loc[worst, 'yhat_mw'])}** at {g.loc[worst, 't']:%H:00}, "
              f"{mw(abs(thr[0] - g.loc[worst, 'yhat_mw']))} {'below' if g.loc[worst, 'yhat_mw'] < thr[0] else 'above'} "
              f"the High alert level.\nOutlook: {flagged}. "
              f"**What to do:** {ACTIONS[overall]}")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    ylo = min(float(g["yhat_lo_mw"].min()), thr[0]) * 0.96
    yhi = max(float(g["yhat_hi_mw"].max()), thr[1]) * 1.03
    fig.add_trace(go.Scatter(
        x=labels, y=g["yhat_mw"], mode="markers+text", name="Forecast daily peak (whisker: likely range)",
        text=[f"{v:,.0f}" for v in g["yhat_mw"]], textposition="middle left",
        marker=dict(size=15, color=[ALERT_COLOR[l] for l in g["level"]], line=dict(color="white", width=2)),
        error_y=dict(type="data", symmetric=False, color="#374151", thickness=1.5, width=8,
                     array=(g["yhat_hi_mw"] - g["yhat_mw"]).clip(lower=0),
                     arrayminus=(g["yhat_mw"] - g["yhat_lo_mw"]).clip(lower=0)),
        hovertemplate="%{x}: peak <b>%{y:,.0f} MW</b><extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=tmean, name=f"Daily mean temperature, {temp_source} (°C)",
                         marker_color=COLOR["temp"], opacity=0.75, text=[f"{v:.1f}°" for v in tmean],
                         textposition="outside", hovertemplate="%{x}: mean %{y:.1f} °C<extra></extra>"), row=2, col=1)
    for name, a, b in [("Normal", ylo, thr[0]), ("High alert", thr[0], thr[1]), ("Critical alert", thr[1], yhi)]:
        fig.add_hrect(y0=a, y1=b, fillcolor=ALERT_TINT[name], line_width=0, layer="below", row=1, col=1, exclude_empty_subplots=False)
        fig.add_annotation(x=1, xref="x domain", y=(a + b) / 2, yref="y", text=f"<b>{name}</b>", showarrow=False,
                           xanchor="right", font=dict(color=ALERT_COLOR[name], size=12))
    layout(fig, f"Daily peak outlook, next {n} days (as far as the weather forecast reaches)", height=520)
    fig.update_yaxes(title_text="Daily peak (MW)", range=[ylo, yhi], row=1, col=1)
    fig.update_yaxes(title_text="°C", row=2, col=1, range=[min(0, float(tmean.min()) * 1.3), max(1, float(tmean.max())) * 1.4])
    issued = pd.Timestamp(r[1]).tz_convert(TZ)
    fig.add_annotation(text=f"Issued {issued:%a %d %b %H:%M}", x=0, xref="paper", y=1.07, yref="paper",
                       showarrow=False, xanchor="left", font=dict(size=12, color="#6b7280"))
    table = pd.DataFrame({
        "Day": labels, "Alert": [f"{ALERT_MARK[l]} {l}" for l in g["level"]],
        "Peak (MW)": g["yhat_mw"].round(0).astype(int), "Peak hour": g["t"].dt.strftime("%H:00"),
        "Headroom to High alert (MW)": (thr[0] - g["yhat_mw"]).round(0).astype(int),
        "Coldest (°C)": tmin.round(1).values, "What to do": [SHORT_ACTIONS[l] for l in g["level"]]})
    return answer, fig, table


WEEK_HELP = _help("""
Each dot is a day's **highest forecast hour**; the whisker is its likely range. The background shows the
alert zones, so a dot in the amber or red band needs preparation. The lower panel shows how cold each day
is forecast to be, the main driver of winter peaks. **Headroom** is how many MW a day's peak sits below the
High alert level (negative means above it). The outlook covers as many days as the weather forecast reaches.
""")


# ================================================================ TRUST: forecast accuracy
def _scored(versions: list[str], a: pd.Timestamp, b: pd.Timestamp, phase: str = "Both") -> pd.DataFrame:
    s = data()["scores"]
    s = s[s["actual_mw"].notna() & s["model_name"].isin(versions) & (s["day"] >= a) & (s["day"] <= b)]
    if phase != "Both":
        s = s[s["phase"] == ("backtest" if phase == "Replay" else "live")]
    return s


def temp_band(t: float) -> str:
    if pd.isna(t):
        return "unknown"
    for lim, name in [(0, "Very cold (below 0 °C)"), (5, "Cold (0 to 5 °C)"), (10, "Cool (5 to 10 °C)"), (15, "Mild (10 to 15 °C)")]:
        if t < lim:
            return name
    return "Warm (15 °C and up)"


TEMP_ORDER = ["Very cold (below 0 °C)", "Cold (0 to 5 °C)", "Cool (5 to 10 °C)", "Mild (10 to 15 °C)", "Warm (15 °C and up)"]


def past_days(preset: str, start: str, end: str) -> list[str]:
    try:
        a, b, _ = period(preset, start, end)
    except ValueError:
        return []
    s = _scored([LIVE], a, b)
    return [f"{d:%a %d %b %Y}" for d in sorted(s["day"].unique(), reverse=True)]


def accuracy(preset: str, start: str, end: str, group: str, look_day: str | None):
    try:
        a, b, label = period(preset, start, end)
    except ValueError as e:
        return f"### {e}", "", go.Figure(), go.Figure(), go.Figure(), ""
    s = _scored([LIVE, "baseline"], a, b)
    live, base = s[s["model_name"] == LIVE], s[s["model_name"] == "baseline"]
    if not len(live):
        return "No scored forecasts in that period.", "", go.Figure(), go.Figure(), go.Figure(), ""
    mape, mae = live["ape"].mean(), live["err"].abs().mean()
    times = base["err"].abs().mean() / mae if len(base) else np.nan
    g = live.groupby("day")
    peak_err = g.apply(lambda q: abs(q["actual_mw"].max() - q["yhat_mw"].max()), include_groups=False).mean()
    cov = ((live["actual_mw"] >= live["yhat_lo_mw"]) & (live["actual_mw"] <= live["yhat_hi_mw"])).mean() * 100

    # group errors
    d = data()
    s = s.assign(tband=s["day"].map(d["day_temp"]).map(temp_band),
                 dtype=np.where(s["day"].dt.date.map(d["cal"]["is_holiday"]).fillna(0).astype(bool), "Holiday",
                                np.where(s["day"].dt.dayofweek >= 5, "Weekend", "Weekday")))
    key, order, xtitle = {"Temperature": ("tband", TEMP_ORDER, "Daily mean temperature (provincial)"),
                          "Hour of day": ("hour", list(range(24)), "Hour of day"),
                          "Day type": ("dtype", ["Weekday", "Weekend", "Holiday"], "Day type")}[group]
    by = s.groupby(["model_name", key])["ape"].agg(["mean", "size"]).reset_index()
    fig1 = go.Figure()
    for v in ["baseline", LIVE]:
        q = by[by["model_name"] == v].set_index(key).reindex(order).dropna()
        fig1.add_trace(go.Bar(x=[str(i) for i in q.index], y=q["mean"], name=VERSION_LABEL[v],
                              marker_color=COLOR[v], text=[f"{m:.1f}%" for m in q["mean"]],
                              textposition="outside", customdata=q["size"] / 24,
                              hovertemplate="%{x}: %{y:.2f}% average error<br>%{customdata:.0f} days<extra></extra>"))
    lq = by[by["model_name"] == LIVE].set_index(key).reindex(order).dropna()
    worst = lq["mean"].idxmax() if len(lq) else None
    worst_phrase = {"Temperature": f"on **{str(worst)[0].lower() + str(worst)[1:]}** days",
                    "Hour of day": f"at **{worst}:00**",
                    "Day type": f"on **{str(worst).lower()}s**"}[group]
    layout(fig1, f"Average hourly error by {group.lower()}: largest {worst_phrase.replace('**', '')}",
           height=400, barmode="group", yaxis=dict(title="Average error (% of actual)", range=[0, float(by["mean"].max()) * 1.18]),
           xaxis=dict(title=xtitle, type="category"))

    answer = (f"### Over {label}, the live forecast was off by **{mape:.1f}%** on average (**{mw(mae)}** an hour), "
              f"{times:.1f}× more accurate than 'same hour last week'.\n"
              f"It was least accurate {worst_phrase} ({lq.loc[worst, 'mean']:.1f}%). Daily peaks were missed by {mw(peak_err)} on average; "
              f"{cov:.0f}% of actual hours fell inside the likely range (target 80%).")
    lv = live[live["phase"] == "live"]
    if len(lv):
        lb = base[base["phase"] == "live"]
        answer += (f"\n\n**Live days only** ({lv['day'].nunique()} scored so far): {lv['ape'].mean():.1f}% average error, "
                   f"against {lb['ape'].mean():.1f}% for 'same hour last week'. Live errors run higher than the replay, "
                   f"mainly from under-forecast evening peaks; see *Live forecasts so far* below.")

    # look back at one day
    fig2 = go.Figure()
    if look_day:
        day = pd.Timestamp(pd.to_datetime(look_day, format="%a %d %b %Y"))
        run = _run_for(LIVE, day)
        if len(run):
            fig2.add_trace(go.Scatter(x=run["t"], y=run["yhat_hi_mw"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig2.add_trace(go.Scatter(x=run["t"], y=run["yhat_lo_mw"], fill="tonexty", fillcolor="rgba(29,78,216,0.14)",
                                      line=dict(width=0), name="Likely range"))
            fig2.add_trace(go.Scatter(x=run["t"], y=run["yhat_mw"], name="Forecast", line=dict(color=COLOR[LIVE], width=3),
                                      hovertemplate="%{y:,.0f} MW<extra>forecast</extra>"))
            fig2.add_trace(go.Scatter(x=run["t"], y=run["actual_mw"], name="Actual", line=dict(color=COLOR["actual"], width=2),
                                      hovertemplate="%{y:,.0f} MW<extra>actual</extra>"))
            layout(fig2, f"{day:%A %d %B %Y}: forecast vs actual, off by {run['ape'].mean():.1f}% on average",
                   height=380, hovermode="x unified", yaxis=dict(title="Demand (MW)"),
                   xaxis=dict(title="Hour (Pacific time)", tickformat="%H:00", dtick=3 * 3600000))

    # alert accuracy (default thresholds)
    thr = thresholds()
    order3 = ["Normal", "High alert", "Critical alert"]
    dd = live.groupby("day").agg(f=("yhat_mw", "max"), a=("actual_mw", "max"))
    fl, al = dd["f"].map(lambda p: level(p, thr)), dd["a"].map(lambda p: level(p, thr))
    cm = pd.crosstab(al, fl).reindex(index=order3, columns=order3, fill_value=0)
    meaning = [["Correct", "False alarm", "False alarm"], ["Missed", "Correct", "Over-warned"], ["Missed", "Under-warned", "Correct"]]
    z = cm.to_numpy()
    text = [[f"<b>{z[i][j]}</b><br>{meaning[i][j]}" for j in range(3)] for i in range(3)]
    fig3 = go.Figure(go.Heatmap(z=z, x=[f"Forecast {c}" for c in order3], y=[f"Actually {c}" for c in order3],
                                text=text, texttemplate="%{text}", colorscale=[[0, "#f8fafc"], [1, "#1d4ed8"]],
                                showscale=False, hovertemplate="%{y}, %{x}: %{z} days<extra></extra>"))
    real = int(al.isin(["High alert", "Critical alert"]).sum())
    caught = int((al.isin(["High alert", "Critical alert"]) & fl.isin(["High alert", "Critical alert"])).sum())
    false_al = int((~al.isin(["High alert", "Critical alert"]) & fl.isin(["High alert", "Critical alert"])).sum())
    hi_real, hi_caught = int((al == "Critical alert").sum()), int(((al == "Critical alert") & (fl == "Critical alert")).sum())
    layout(fig3, f"Warned on {caught} of {real} alert days (High or Critical), with {false_al} false alarm{'s' if false_al != 1 else ''}",
           height=360, legend_below=False)
    fig3.update_yaxes(autorange="reversed")
    alert_note = (f"Days are classed by their peak, using the default thresholds ({mw(thr[0])} High alert, {mw(thr[1])} Critical alert). "
                  f"Out of {len(dd)} days, **{real}** reached an alert level (High or Critical) and the forecast flagged **{caught}** of them. "
                  + (f"Only **{hi_real}** day{'s' if hi_real != 1 else ''} reached the Critical alert level, and the forecast caught "
                     f"**{hi_caught}**: it warns early but under-states extreme peaks." if hi_real else
                     "No day reached the Critical alert level in this period."))
    return answer, alert_note, fig1, fig2, fig3, ""


ACCURACY_HELP = _help("""
**Average error** is how far the forecast was from what happened, as a percentage of actual demand,
averaged over every hour (often called MAPE). The comparison bar, *same hour last week*, is the simple
rule any forecast must beat. Grouping by **temperature** answers the question operators care about most:
is the forecast still reliable on the coldest days? The look-back chart shows any single past day.
These scores combine the year-long replay (forecasts re-run day by day, seeing only data published at
the time) with live forecasts since 18 Nov 2026.
""")


# ================================================================ EDA: demand drivers
DRIVER_PRESETS = ["Last 12 months", "All years (2015 on)"]


def drivers(preset: str, day_types: list[str], city: str):
    last = last_actual_day()
    a, b = {"Last 12 months": (last - pd.Timedelta(days=364), last),
            "All years (2015 on)": (pd.Timestamp(config.TRAIN_START), last)}[preset]
    d = data()
    load = d["load"]
    s = load[(load.index >= pd.Timestamp(a, tz=TZ)) & (load.index < pd.Timestamp(b, tz=TZ) + pd.Timedelta(days=1))]
    con = db.connect(read_only=True)
    wx = F.weather_frame(con, s.index.min() - pd.Timedelta(days=1), s.index.max(), "train")
    df = pd.DataFrame({"load": s, "temp": wx[CITY_COL[city]].reindex(s.index)})
    loc = df.index.tz_convert(TZ)
    hol = pd.Index(loc.date).map(d["cal"]["is_holiday"]).fillna(0).to_numpy().astype(bool)
    df["dtype"] = np.where(hol, "Holiday", np.where(loc.dayofweek >= 5, "Weekend", "Weekday"))
    df = df[df["dtype"].isin(day_types)]
    if not len(df):
        return "No days of those types in the period.", go.Figure(), go.Figure(), go.Figure()
    loc = df.index.tz_convert(TZ)
    daily = df.groupby(loc.date).agg(load=("load", "mean"), temp=("temp", "mean"), dtype=("dtype", "first"))
    daily.index = pd.to_datetime(daily.index)

    # 1. load vs temperature, with a line on each side of the V
    fig1 = go.Figure()
    for t, c in [("Weekday", "#1d4ed8"), ("Weekend", "#f59e0b"), ("Holiday", "#db2777")]:
        q = daily[daily["dtype"] == t]
        if len(q):
            fig1.add_trace(go.Scatter(x=q["temp"], y=q["load"], mode="markers", name=t, opacity=0.55,
                                      marker=dict(size=6, color=c), customdata=q.index.strftime("%a %d %b %Y"),
                                      hovertemplate="%{customdata}<br>%{x:.1f} °C, %{y:,.0f} MW<extra></extra>"))
    notes = []
    cold = daily[daily["temp"] <= 15]
    if len(cold) > 15:
        k, c0 = np.polyfit(cold["temp"], cold["load"], 1)
        xs = np.linspace(cold["temp"].min(), 15, 20)
        fig1.add_trace(go.Scatter(x=xs, y=c0 + k * xs, name=f"Heating side: {-k:,.0f} MW per °C colder",
                                  line=dict(color="#111827", width=2.5)))
        notes.append(f"below 15 °C, every 1 °C colder adds about **{-k:,.0f} MW** of average demand")
    warm = daily[daily["temp"] >= 18]
    if len(warm) > 15:
        k2, c2 = np.polyfit(warm["temp"], warm["load"], 1)
        xs = np.linspace(18, warm["temp"].max(), 10)
        fig1.add_trace(go.Scatter(x=xs, y=c2 + k2 * xs, name=f"Cooling side: {k2:+,.0f} MW per °C warmer",
                                  line=dict(color="#111827", width=2.5, dash="dash")))
        notes.append(f"above 18 °C, each extra degree changes demand by about **{k2:+,.0f} MW**")
    wkd = daily[daily["dtype"] == "Weekday"]["load"].mean()
    wke = daily[daily["dtype"] == "Weekend"]["load"].mean()
    if not np.isnan(wkd) and not np.isnan(wke):
        notes.append(f"weekends run **{mw(wkd - wke)}** lower than weekdays")
    layout(fig1, "Colder days mean higher demand: daily mean demand vs temperature", height=440,
           hovermode="closest", xaxis=dict(title=f"Daily mean temperature, {city} (°C)"),
           yaxis=dict(title="Daily mean demand (MW)"))

    # 2. hour x month heatmap
    hm = df.groupby([loc.hour, loc.month])["load"].mean().unstack()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig2 = go.Figure(go.Heatmap(z=hm.to_numpy(), x=[months[m - 1] for m in hm.columns], y=hm.index,
                                colorscale="YlOrRd", colorbar=dict(title="MW"),
                                hovertemplate="%{x}, %{y}:00: %{z:,.0f} MW<extra></extra>"))
    layout(fig2, "When demand is highest: winter evenings (average demand by hour and month)", height=440,
           legend_below=False, xaxis=dict(title="Month"), yaxis=dict(title="Hour of day", autorange="reversed", dtick=3))

    # 3. stacked time series, no second y-axis
    rule = "W" if (b - a).days > 400 else "D"
    ts = df.set_index(loc).resample(rule).agg({"load": "mean", "temp": "mean"}).dropna()
    fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.05)
    fig3.add_trace(go.Scatter(x=ts.index, y=ts["load"], name="Demand (MW)", line=dict(color=COLOR["actual"], width=1.5),
                              hovertemplate="%{x|%d %b %Y}: %{y:,.0f} MW<extra></extra>"), row=1, col=1)
    fig3.add_trace(go.Scatter(x=ts.index, y=ts["temp"], name=f"Temperature, {city} (°C)",
                              line=dict(color=COLOR["temp"], width=1.5),
                              hovertemplate="%{x|%d %b %Y}: %{y:.1f} °C<extra></extra>"), row=2, col=1)
    layout(fig3, f"Demand rises as temperature falls ({'weekly' if rule == 'W' else 'daily'} averages)", height=460,
           hovermode="x unified")
    fig3.update_yaxes(title_text="Demand (MW)", row=1, col=1)
    fig3.update_yaxes(title_text="°C", row=2, col=1)
    answer = "### " + ("In this period, " + "; ".join(notes) + "." if notes else "Not enough days to fit a trend.")
    return answer, fig1, fig2, fig3


DRIVERS_HELP = _help("""
This tab explains the patterns the model learns from. **Each dot** is one day: its average temperature and
average demand. The black lines are straight-line fits on the cold side (heating) and the warm side
(cooling); together they form the V shape that makes temperature the strongest predictor. The heatmap shows
the daily routine through the year: the darkest cells, winter evenings around 17:00-19:00, are when peaks
happen. The time series shows the two moving in opposite directions through the seasons.
""")


# ================================================================ MODEL LAB: self-correction
def self_correction(phase: str, preset: str, start: str, end: str, version_labels: list[str], focus_label: str):
    try:
        a, b, label = period(preset, start, end)
    except ValueError as e:
        return f"### {e}", go.Figure(), go.Figure(), go.Figure(), go.Figure(), pd.DataFrame()
    versions = [LABEL_VERSION[v] for v in version_labels] or [LIVE, "frozen"]
    s = _scored(versions, a, b, phase)
    if not len(s):
        return "No scored forecasts in that range.", go.Figure(), go.Figure(), go.Figure(), go.Figure(), pd.DataFrame()

    rows = []
    for v in versions:
        x = s[s["model_name"] == v]
        if not len(x):
            continue
        g = x.groupby("day")
        cov = (((x["actual_mw"] >= x["yhat_lo_mw"]) & (x["actual_mw"] <= x["yhat_hi_mw"])).mean() * 100
               if x["yhat_lo_mw"].notna().any() else np.nan)
        rows.append({"Version": VERSION_LABEL[v], "key": v, "Average error (%)": x["ape"].mean(),
                     "Average error (MW)": x["err"].abs().mean(), "RMSE (MW)": np.sqrt((x["err"] ** 2).mean()),
                     "Bias (%)": (x["err"] / x["actual_mw"]).mean() * 100,
                     "Peak error (%)": g.apply(lambda q: abs(q["actual_mw"].max() - q["yhat_mw"].max()) / q["actual_mw"].max() * 100,
                                               include_groups=False).mean(),
                     "Inside likely range (%)": cov, "Days": x["day"].nunique()})
    summ = pd.DataFrame(rows).sort_values("Average error (%)")
    byv = summ.set_index("key")["Average error (%)"]
    scope = {"Live": f"live days only, within {label}", "Replay": f"the replay, within {label}"}.get(phase, label)
    answer = f"### Over {scope}: "
    if LIVE in byv and "frozen" in byv:
        cut = (1 - byv[LIVE] / byv["frozen"]) * 100
        answer += (f"self-correction cut average error from **{byv['frozen']:.2f}%** (original model) to "
                   f"**{byv[LIVE]:.2f}%** ({cut:.0f}% lower).")
        if "bias_corrected" in byv:
            gain = byv["bias_corrected"] - byv[LIVE]
            answer += (f" Most of the gain comes from the daily bias fix alone ({byv['bias_corrected']:.2f}%); "
                       + (f"retraining lowers it by a further {gain:.2f} points." if gain > 0
                          else f"retraining does not lower it further ({-gain:.2f} points higher)."))
        bias = summ.set_index("key")["Bias (%)"]
        answer += (f"\nThe original model under-forecast by {bias['frozen']:.1f}% on average; the live forecast's bias is "
                   f"{bias[LIVE]:+.1f}%.")
    else:
        answer += " ".join(f"{VERSION_LABEL[k]} {v:.2f}%." for k, v in byv.items())

    # 1. sorted bar chart
    fig1 = go.Figure(go.Bar(y=summ["Version"], x=summ["Average error (%)"], orientation="h",
                            marker_color=[COLOR[k] for k in summ["key"]],
                            text=[f"{v:.2f}%" for v in summ["Average error (%)"]], textposition="outside",
                            hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    layout(fig1, "Average hourly error by version (lower is better)", height=300, legend_below=False,
           xaxis=dict(title="Average error (% of actual)", rangemode="tozero"),
           yaxis=dict(autorange="reversed"), margin=dict(l=250, r=60, t=60, b=50))

    # 2. rolling error over time, with the self-correction made visible:
    #    green = error the corrections removed (gap between the original model and the live forecast),
    #    markers on the live line = each retrain, shaped by why it happened.
    roll = {v: s[s["model_name"] == v].groupby("day")["ape"].mean().rolling(7, min_periods=4).mean() for v in versions}
    fig2 = go.Figure()
    if LIVE in roll and "frozen" in roll:
        fz, lv = roll["frozen"].align(roll[LIVE], join="inner")
        fig2.add_trace(go.Scatter(x=fz.index, y=fz, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig2.add_trace(go.Scatter(x=fz.index, y=np.minimum(fz, lv), fill="tonexty", fillcolor="rgba(22,163,74,0.22)",
                                  line=dict(width=0), name="Error removed by self-correction", hoverinfo="skip"))
    for v in versions:
        m = roll[v]
        focus = v == LIVE
        fig2.add_trace(go.Scatter(x=m.index, y=m, name=VERSION_LABEL[v],
                                  line=dict(color=COLOR[v], width=3 if focus else 1.4,
                                            dash="dot" if v == "baseline" else "solid"),
                                  opacity=1 if focus or v == "frozen" else 0.7,
                                  hovertemplate="%{x|%d %b}: %{y:.2f}%<extra>" + VERSION_LABEL[v] + "</extra>"))
    runs = data()["runs"]
    rt = runs[(runs["model_name"] == LIVE) & runs["trigger"].notna()].copy()
    rt["day"] = pd.to_datetime(pd.to_datetime(rt["issued_at"], utc=True).dt.tz_convert(TZ).dt.date)
    rt = rt[(rt["day"] >= a) & (rt["day"] <= b)]
    if phase in ("Replay", "Live"):
        rt = rt[rt["phase"] == {"Replay": "backtest", "Live": "live"}[phase]]
    if len(rt):
        base_line = roll.get(LIVE, next(iter(roll.values())))
        rt["y"] = base_line.reindex(rt["day"]).to_numpy()
        rt["y"] = rt["y"].fillna(0)
        for trig, (name, symbol, size, colour) in RETRAIN_STYLE.items():
            x = rt[(rt["trigger"] == trig) & (rt["accepted"] == 1)]
            if len(x):
                fig2.add_trace(go.Scatter(
                    x=x["day"], y=x["y"], mode="markers", name=name,
                    marker=dict(symbol=symbol, size=size, color=colour, line=dict(color=colour, width=2)),
                    hovertemplate="%{x|%a %d %b %Y}: " + name + ", new model kept<extra></extra>"))
        x = rt[rt["accepted"] != 1]
        if len(x):
            fig2.add_trace(go.Scatter(
                x=x["day"], y=x["y"], mode="markers", name="Retrain tried, old model kept",
                marker=dict(symbol="x-thin", size=8, color="#9ca3af", line=dict(color="#9ca3af", width=2)),
                text=x["trigger"].map(lambda t: RETRAIN_STYLE.get(t, (t,))[0]),
                hovertemplate="%{x|%a %d %b %Y}: %{text}, but the old model was better<extra></extra>"))
        # point at the clearest example: the triggered retrain followed by the biggest drop in error a week later
        if LIVE in roll:
            trig = rt[(rt["trigger"] != "scheduled") & (rt["accepted"] == 1)]
            best = None
            for d, t in zip(trig["day"], trig["trigger"]):
                before, after = roll[LIVE].get(d, np.nan), roll[LIVE].get(d + pd.Timedelta(days=7), np.nan)
                if np.isfinite(before) and np.isfinite(after) and (best is None or before - after > best[1] - best[2]):
                    best = (d, before, after, t)
            if best and best[1] - best[2] > 0.2:
                d, before, after, t = best
                fig2.add_annotation(x=d, y=before, ax=40, ay=-60, showarrow=True, arrowhead=2, arrowcolor="#6b7280", align="left",
                                    text=f"<b>{d:%d %b}: retrained because {RETRAIN_REASON.get(t, t)}</b><br>"
                                         f"7-day error {before:.1f}% → {after:.1f}% a week later",
                                    font=dict(size=12), bgcolor="rgba(255,255,255,0.85)", bordercolor="#d1d5db")
    vals = [float(m.max()) for v, m in roll.items() if v != "baseline" and m.notna().any()]
    ymax = max(vals) if vals else 5
    layout(fig2, "Error over time (7-day average): green is the error self-correction removed; markers show each retrain",
           height=460, hovermode="closest",
           yaxis=dict(title="Average error (%)", range=[-0.3, float(np.nanmax([ymax, 1])) * 1.3]))
    fig2.update_layout(legend=dict(orientation="h", y=-0.22))
    if "baseline" in versions:
        fig2.add_annotation(text="'Same hour last week' runs off the top of the chart in cold spells",
                            x=0, xref="paper", y=1.0, yref="paper", showarrow=False, xanchor="left",
                            font=dict(size=11, color="#6b7280"))

    # 3. heatmap for the focus version
    focus = LABEL_VERSION.get(focus_label, LIVE)
    hm = s[s["model_name"] == focus].copy()
    hm["week"] = hm["day"].dt.to_period("W").dt.start_time
    piv = hm.assign(pct=hm["err"] / hm["actual_mw"] * 100).pivot_table(index="hour", columns="week", values="pct", aggfunc="mean")
    lim = float(np.nanpercentile(np.abs(piv.to_numpy()), 98)) if piv.size else 5
    fig3 = go.Figure(go.Heatmap(z=piv.to_numpy(), x=piv.columns, y=piv.index, colorscale="RdBu_r", zmid=0,
                                zmin=-lim, zmax=lim,
                                colorbar=dict(tickvals=[-lim, 0, lim],
                                              ticktext=[f"{-lim:.0f}%<br>over-forecast", "0", f"+{lim:.0f}%<br>under-forecast"]),
                                hovertemplate="week of %{x|%d %b}, %{y}:00: %{z:+.1f}%<extra></extra>"))
    layout(fig3, f"Where the errors are: {VERSION_LABEL[focus]}, by hour and week (red = demand higher than forecast)",
           height=430, legend_below=False, yaxis=dict(title="Hour of day", autorange="reversed", dtick=3),
           xaxis=dict(title="Week"))

    # 4. predicted vs actual with a slider
    fig4 = go.Figure()
    act = s.drop_duplicates("t").sort_values("t")
    hours = pd.date_range(act["t"].min(), act["t"].max(), freq="h")   # every hour, so days with no forecast show as gaps
    fig4.add_trace(go.Scatter(x=hours, y=act.set_index("t")["actual_mw"].reindex(hours), name="Actual",
                              line=dict(color=COLOR["actual"], width=1.6), connectgaps=False))
    for v in versions:
        x = s[s["model_name"] == v].set_index("t")["yhat_mw"]
        fig4.add_trace(go.Scatter(x=hours, y=x[~x.index.duplicated()].reindex(hours), name=VERSION_LABEL[v],
                                  line=dict(color=COLOR[v], width=2 if v == LIVE else 1.2), connectgaps=False))
    last = act["t"].max()
    layout(fig4, "Forecast vs actual, hour by hour (drag the slider under the chart to move)", height=520,
           hovermode="x unified", yaxis=dict(title="Demand (MW)"))
    fig4.update_layout(legend=dict(orientation="h", y=-0.38))
    fig4.update_xaxes(range=[max(act["t"].min(), last - pd.Timedelta(days=21)), last],
                      rangeslider=dict(visible=True, thickness=0.08))

    table = summ.drop(columns="key").round(2)
    return answer, fig1, fig2, fig3, fig4, table


RETRAIN_STYLE = {   # trigger: (legend name, marker, size, colour)
    "scheduled": ("Weekly retrain (Sunday)", "circle-open", 8, "#1d4ed8"),
    "persistent_bias": ("Retrain: errors leaned one way 5 days", "diamond", 11, "#db2777"),
    "peak_miss": ("Retrain: daily peak missed by >5%", "star", 15, "#dc2626"),
    "drift": ("Retrain: 7-day error above limit", "square", 10, "#a21caf"),
}


RETRAIN_REASON = {"persistent_bias": "errors leaned one way for 5 days", "peak_miss": "a daily peak was missed by >5%",
                  "drift": "the 7-day error went above its limit"}


CORRECTION_HELP = _help("""
Four versions forecast every day of the year since the 15 Nov 2025 cutoff. **Original model**: trained once
and never updated. **Daily bias fix**: the same model plus a correction for each hour based on its recent
errors. **Live forecast**: the bias fix plus weekly retraining (or sooner when errors grow), kept only if
the new model beats the old one on the last 14 days. **Same hour last week**: the simple rule to beat.
*Replay* re-runs the year one day at a time, revealing each day's actual demand only when BC Hydro would have
published it; *Live* is the daily job since 18 Nov 2026. In the heatmap, red means demand came in above the
forecast (an under-forecast), the costly kind of error for operators.
In the error-over-time chart, the **green area** is the gap between the original model and the live
forecast: the error that self-correction removed. Each marker on the live line is a retrain: **open blue
circles** are the weekly Sunday retrains, **pink diamonds** are retrains triggered because errors leaned the
same way for 5 days, a **red star** is one triggered by a daily peak missed by more than 5%, and **grey
crosses** are retrains that were tried but rejected because the old model was still better. The label
points at the triggered retrain followed by the biggest drop in error a week later; that drop also includes
the daily bias fix, so it shows the correction system working together rather than the retrain alone.
""")


# ================================================================ MODEL LAB: model selection, log
def model_selection():
    v = data()["validation"]
    if not v:
        return "Run python -m bchydro.modeling.validate.", go.Figure(), pd.DataFrame()
    t = pd.DataFrame(v["results"]).T
    t = t.sort_values("mape")
    fig = go.Figure(go.Bar(y=t.index, x=t["mape"], orientation="h",
                           marker_color=["#1d4ed8" if "700 trees" in i else "#9ca3af" for i in t.index],
                           text=[f"{x:.2f}%" for x in t["mape"]], textposition="outside"))
    layout(fig, "2024 validation: LightGBM beats the baseline by a third (lower is better)", height=360,
           legend_below=False, xaxis=dict(title="Average hourly error, 2024 (%)", rangemode="tozero"),
           yaxis=dict(autorange="reversed"), margin=dict(l=300, r=60, t=60, b=50))
    best, base = t.iloc[0], t.loc[[i for i in t.index if "baseline" in i][0]]
    answer = (f"### LightGBM (700 trees, 63 leaves) was chosen: **{t.loc['LightGBM, 700 trees, 63 leaves', 'mape']:.2f}%** "
              f"average error on 2024, against **{base['mape']:.2f}%** for 'same hour last week'.\n"
              f"Bigger or smaller tree models scored within 0.05 points, so the middle setting was kept. "
              f"Its raw likely-range band held only {t.loc['LightGBM, 700 trees, 63 leaves', 'coverage']:.0f}% of hours, "
              f"so the band is widened {v.get('band_scale', 1):.1f}× (the width that covered 80% in 2024).")
    table = t.reset_index().rename(columns={"index": "Model", "mape": "Average error (%)", "mae": "Average error (MW)",
                                            "rmse": "RMSE (MW)", "peak_mape": "Peak error (%)",
                                            "peak_hour_off": "Peak hour off (h)", "coverage": "Raw band coverage (%)"}).round(2)
    return answer, fig, table


SELECTION_HELP = _help("""
Models were trained on 2015-2023 and scored on 2024, a year none of them saw, using the weather forecasts
available at the time rather than the weather that actually happened. 2024 was a hard test: demand jumped
about 3% that year, which is why every model under-forecast it and why the live system corrects itself.
""")


FEATURE_GROUPS = {
    "Load 7+ days ago": ["lag_7d", "lag_14d", "lag_21d", "lag_28d", "same_hour_4wk", "mean_8_14d", "growth_ratio"],
    "Temperature and degree days": ["temp_van", "temp_vic", "temp_kel", "temp_pg", "temp_w", "hdh", "cdh",
                                    "hdd_day", "cdd_day", "hdd_3d", "temp_w_24h", "wind_x_hdh"],
    "Calendar": ["hour", "hour_sin", "hour_cos", "dow", "is_weekend", "is_holiday", "near_holiday", "xmas",
                 "doy_sin", "doy_cos", "daylight_hours"],
    "Other weather": ["cloud", "precip", "rh"],
}
RELIANCE_MODELS = {"frozen": "Original model (never updated)", "champion": "Live model (latest retrain)"}


@lru_cache(maxsize=2)
def _reliance(mtime: float) -> dict:
    """Permutation importance by feature group on the replay year: shuffle one group's values
    (the same shuffle for every column in the group, so they stay consistent with each other)
    and measure how much the raw model's hourly error rises, in MW. 3 shuffles, fixed seed.
    Only the original (frozen) model is scored: the live model was retrained on the replay year,
    so scoring it there would be in-sample. Gain shares are reported for both."""
    con = db.connect(read_only=True)
    last = last_actual_day()
    X = F.training_table(con, "2025-11-16", str(last.date()), "replay", data()["load"], data()["cal"])
    X = X[X["y"].notna()]
    rng = np.random.default_rng(4820)
    perms = [rng.permutation(len(X)) for _ in range(3)]
    perm_rows, gain_rows = [], []
    for key, label in RELIANCE_MODELS.items():
        m = M.load(con, key)
        if m is None:
            continue
        y = X["y"].to_numpy()
        base = float(np.mean(np.abs(y - m.predict(X)["yhat"].to_numpy())))
        for grp, cols in (FEATURE_GROUPS.items() if key == "frozen" else []):
            rises = []
            for idx in perms:
                Xp = X.copy()
                Xp[cols] = X[cols].to_numpy()[idx]
                rises.append(float(np.mean(np.abs(y - m.predict(Xp)["yhat"].to_numpy()))) - base)
            perm_rows.append({"model": label, "group": grp, "rise": float(np.mean(rises)), "base": base})
        g = pd.Series(m.point.feature_importance("gain"), index=m.features)
        g = g / g.sum() * 100
        for f, v in g.items():
            grp = next((k for k, c in FEATURE_GROUPS.items() if f in c), "Other")
            gain_rows.append({"model": label, "feature": f, "group": grp, "share": float(v)})
    return dict(perm=pd.DataFrame(perm_rows), gain=pd.DataFrame(gain_rows), days=X.index.tz_convert(TZ).normalize().nunique())


def feature_reliance():
    """Answer, chart and detail table: what the model relies on."""
    r = _reliance(_mtime())
    pm, gn = r["perm"], r["gain"]
    if not len(pm):
        return "No trained models found.", go.Figure(), pd.DataFrame()
    q = pm.set_index("group")["rise"].sort_values(ascending=False)
    base = float(pm["base"].iloc[0])
    fig = go.Figure(go.Bar(y=q.index, x=q.values, orientation="h", marker_color=COLOR["frozen"],
                           text=[f"+{v:,.0f} MW" for v in q.values], textposition="outside",
                           hovertemplate="%{y}: error rises by %{x:,.0f} MW an hour<extra></extra>"))
    layout(fig, f"Scrambling last week's load or the temperature roughly doubles to triples the error "
                f"(original model, {mw(base)} an hour to start)", height=330, legend_below=False,
           xaxis=dict(title="Rise in average hourly error when the group is scrambled (MW)", rangemode="tozero",
                      range=[0, float(q.max()) * 1.22]),
           yaxis=dict(autorange="reversed"), margin=dict(l=210, r=60, t=60, b=50))
    share = gn.groupby(["model", "group"])["share"].sum().unstack(0)
    fz, lv = RELIANCE_MODELS["frozen"], RELIANCE_MODELS["champion"]
    same = ""
    if lv in share.columns:
        same = (f" The live model's retrains kept the same balance: last week's load takes "
                f"{share.loc['Load 7+ days ago', lv]:.0f}% of its internal decisions, against "
                f"{share.loc['Load 7+ days ago', fz]:.0f}% for the original, consistent with retraining adding little "
                f"over the daily bias fix.")
    answer = (f"### The forecast depends on **last week's load** most (+{mw(q['Load 7+ days ago'])} of error when "
              f"scrambled), then **temperature** (+{mw(q['Temperature and degree days'])}) and the **calendar** "
              f"(+{mw(q['Calendar'])}); cloud, rain and humidity barely matter (+{mw(q['Other weather'])}).\n"
              f"The model starts from last week's demand and adjusts it for the forecast weather and the day. When a "
              f"cold snap starts, last week was milder, so the first cold evenings are likely to be under-forecast."
              f"{same} Scored on the {r['days']} replay days, before the bias fix.")
    top = (gn.pivot_table(index=["feature", "group"], columns="model", values="share").reset_index())
    sort_col = lv if lv in top.columns else fz
    top = top.sort_values(sort_col, ascending=False).head(12).round(1)
    top = top.rename(columns={"feature": "Input", "group": "Group",
                              fz: "Share of decisions, original model (%)", lv: "Share of decisions, live model (%)"})
    top.columns.name = None
    return answer, fig, top


RELIANCE_HELP = _help("""
To see what a model relies on, each group of inputs is **scrambled** (its values shuffled between hours) and the
forecast is re-scored on the replay year. The bigger the rise in error, the more the model depends on that group.
Only the original model is scored this way: the live model has since been retrained on the replay year, so
scoring it there would test it on data it has already seen.
The four city temperatures and the degree days move together, so they are scrambled as one group; the same for
the load features. The detail table shows **gain**: each input's share of the model's internal decisions. It is
quicker to compute but splits credit unpredictably between inputs that carry the same information.
Importance shows what the model *uses*, not what *causes* demand: cold drives demand, but last week's load
already contains last week's cold, so it takes much of the credit.
""")


def retrain_log():
    r = data()["runs"]
    r = r[(r["model_name"] == LIVE) & r["trigger"].notna()].copy()
    if not len(r):
        return "No retrains yet.", pd.DataFrame()
    names = {"scheduled": "Weekly (Sunday)", "persistent_bias": "Errors leaning one way 5 days",
             "peak_miss": "Daily peak missed by >5%", "drift": "7-day error above limit"}
    r["When"] = pd.to_datetime(r["issued_at"], utc=True).dt.tz_convert(TZ).dt.strftime("%a %d %b %Y")
    r["Why"] = r["trigger"].map(names).fillna(r["trigger"])
    r["Result"] = r["accepted"].map({1: "Accepted: new model better", 0: "Rejected: old model better"}).fillna(
        "Skipped: not enough history")
    r["Phase"] = r["phase"].map({"backtest": "Replay", "live": "Live"})
    r["Trained on data to"] = r["train_end"]
    counts = r["Result"].str.split(":").str[0].value_counts()
    answer = (f"### {len(r)} retrains were attempted: **{counts.get('Accepted', 0)} accepted**, "
              f"{counts.get('Rejected', 0)} rejected because the old model was better, {counts.get('Skipped', 0)} skipped "
              f"in the first weeks.\nTriggers: " + "; ".join(f"{names.get(k, k)}: {n}"
                                                             for k, n in r["trigger"].value_counts().items()) + ".")
    return answer, r.sort_values("issued_at", ascending=False)[["When", "Phase", "Why", "Result", "Trained on data to"]]


LOG_HELP = _help("""
A retrain is tried every Sunday, or sooner when a daily peak misses by more than 5%, errors lean the same
way for 5 days by more than 2%, or the 7-day error rises above 1.25 times its 2024 level. The new model is
trained without the last 14 days, scored on them, and kept only if it beats the current model there.
""")


# ================================================================ OVERVIEW
def overview(watch_pct: float = DEFAULT_PCT[0], high_pct: float = DEFAULT_PCT[1]) -> tuple[str, str, str]:
    thr = thresholds(watch_pct, high_pct)
    day, _ = latest_live_day()
    if day is None:
        return ("No forecast yet.",) * 3
    run = _run_for(LIVE, day)
    pk = run.loc[run["yhat_mw"].idxmax()]
    lvl = level(pk["yhat_mw"], thr)
    c1 = (f"#### Will tomorrow need action?\n## {ALERT_MARK[lvl]} {lvl}\n"
          f"**{day:%a %d %b}**: peak **{mw(pk['yhat_mw'])}** at {pk['t']:%H:00}.\n\n{SHORT_ACTIONS[lvl]}.")
    con = db.connect(read_only=True)
    r = con.execute("SELECT run_id FROM model_runs WHERE model_name='outlook' ORDER BY run_id DESC LIMIT 1").fetchone()
    if r:
        f = pd.read_sql("SELECT target_ts_utc, yhat_mw FROM forecasts WHERE run_id=?", con, params=[r[0]])
        f["day"] = pd.to_datetime(f["target_ts_utc"], utc=True).dt.tz_convert(TZ).dt.date
        g = f.groupby("day")["yhat_mw"].max()
        lv = g.map(lambda p: level(p, thr))
        worst = g.idxmax()
        wl = "Critical alert" if (lv == "Critical alert").any() else "High alert" if (lv == "High alert").any() else "Normal"
        c2 = (f"#### Is a cold snap coming?\n## {ALERT_MARK[wl]} {(lv != 'Normal').sum()} alert day{'s' if (lv != 'Normal').sum() != 1 else ''}\n"
              f"Next {len(g)} days; highest **{pd.Timestamp(worst):%a %d %b}, {mw(g.max())}**.\n\n"
              f"{'Prepare for the flagged days.' if wl != 'Normal' else 'No preparation needed.'}")
    else:
        c2 = "#### Is a cold snap coming?\nNo outlook yet."
    a, b, _ = period("Last 30 days")
    s = _scored([LIVE, "baseline"], a, b)
    live, base = s[s["model_name"] == LIVE], s[s["model_name"] == "baseline"]
    if len(live):
        c3 = (f"#### How accurate has the forecast been?\n## {live['ape'].mean():.1f}% average error\n"
              f"Last 30 days with data: off by **{mw(live['err'].abs().mean())}** an hour, "
              f"{base['err'].abs().mean() / live['err'].abs().mean():.1f}× better than 'same hour last week'.")
    else:
        c3 = "#### How accurate has the forecast been?\nNo scored forecasts yet."
    return c1, c2, c3


# ================================================================ TRUST: live days, and downloads
def live_days_table() -> pd.DataFrame:
    """One row per day forecast by the daily job: what it said, what happened, how far off."""
    s = data()["scores"]
    s = s[s["phase"] == "live"]
    cols = ["Day", "Issued (Pacific)", "Forecast peak (MW)", "Actual peak (MW)", "Peak error (%)",
            "Hourly error: live forecast (%)", "Hourly error: original model (%)",
            "Hourly error: same hour last week (%)", "Status"]
    if not len(s):
        return pd.DataFrame(columns=cols)
    by = {v: s[s["model_name"] == v].groupby("day")["ape"].mean() for v in ("frozen", "baseline")}
    rows = []
    for day, x in s[s["model_name"] == LIVE].groupby("day"):
        scored = x["actual_mw"].notna().sum() >= 23
        issued = pd.to_datetime(x["issued_at"].iloc[0], utc=True).tz_convert(TZ)
        fp, ap = x["yhat_mw"].max(), x["actual_mw"].max()
        ok = lambda v: round(v, 1) if scored and pd.notna(v) else None  # noqa: E731
        rows.append({"Day": f"{day:%a %Y-%m-%d}", "Issued (Pacific)": f"{issued:%a %d %b %H:%M}",
                     "Forecast peak (MW)": round(fp), "Actual peak (MW)": round(ap) if scored else None,
                     "Peak error (%)": ok((ap - fp) / ap * 100) if scored else None,
                     "Hourly error: live forecast (%)": ok(x["ape"].mean()),
                     "Hourly error: original model (%)": ok(by["frozen"].get(day, np.nan)),
                     "Hourly error: same hour last week (%)": ok(by["baseline"].get(day, np.nan)),
                     "Status": "scored" if scored else "waiting for BC Hydro actuals"})
    return pd.DataFrame(rows, columns=cols).sort_values("Day", ascending=False, key=lambda c: c.str[4:])


LIVE_TABLE_NOTE = ("Each row is a forecast the daily job issued the day before, scored once BC Hydro published the actual "
                   "load. **Peak error** is signed: positive means demand peaked higher than forecast.")


def _xlsx(name: str, sheets: dict[str, pd.DataFrame]) -> str:
    """Write the tables to one Excel file (one sheet each) and return its path."""
    path = Path(tempfile.gettempdir()) / name
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for sheet, df in sheets.items():
            (df if len(df.columns) else pd.DataFrame({"note": ["no data"]})).to_excel(xl, sheet_name=sheet[:31], index=False)
    return str(path)


def export_forecast(watch_pct: float, high_pct: float) -> str | None:
    """Excel file for the Operations tabs: tomorrow's hourly forecast and the 7-day outlook."""
    day, _ = latest_live_day()
    if day is None:
        return None
    run = _run_for(LIVE, day)
    hourly = pd.DataFrame({
        "Hour (Pacific)": run["t"].dt.strftime("%Y-%m-%d %H:%M"), "Forecast (MW)": run["yhat_mw"].round(0),
        "Likely range, low (MW)": run["yhat_lo_mw"].round(0), "Likely range, high (MW)": run["yhat_hi_mw"].round(0),
        "Actual (MW)": run["actual_mw"], "Error (%)": run["ape"].round(2)})
    outlook = this_week(watch_pct, high_pct, "Provincial (population-weighted)")[2]
    return _xlsx(f"bchydro_forecast_{day:%Y-%m-%d}.xlsx", {"Hourly forecast": hourly, "7-day outlook": outlook})


def export_correction(phase: str, preset: str, start: str, end: str, version_labels: list[str],
                      focus_label: str) -> str | None:
    """Excel file for Model Selection & Calibration > Self-correction: accuracy, daily errors, live days, retrain log."""
    try:
        a, b, _ = period(preset, start, end)
    except ValueError:
        return None
    summary = self_correction(phase, preset, start, end, version_labels, focus_label)[5]
    if not len(summary):
        return None
    versions = [LABEL_VERSION[v] for v in version_labels] or [LIVE, "frozen"]
    s = _scored(versions, a, b, phase)
    daily = (s.assign(Version=s["model_name"].map(VERSION_LABEL), Day=s["day"].dt.strftime("%Y-%m-%d"),
                      Phase=s["phase"].map({"backtest": "replay", "live": "live"}))
               .groupby(["Day", "Phase", "Version"], as_index=False)
               .agg(**{"Forecast peak (MW)": ("yhat_mw", "max"), "Actual peak (MW)": ("actual_mw", "max"),
                       "Average error (%)": ("ape", "mean"), "Average error (MW)": ("err", lambda e: e.abs().mean())})
               .round(2))
    return _xlsx(f"bchydro_correction_{a:%Y%m%d}_{b:%Y%m%d}.xlsx",
                 {"Accuracy": summary, "Daily errors": daily, "Live days": live_days_table(),
                  "Retrain log": retrain_log()[1]})
