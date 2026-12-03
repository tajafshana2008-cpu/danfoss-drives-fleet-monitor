"""
app.py
======
Streamlit dashboard for a SIMULATED fleet of variable frequency drives.
Reads from and writes to a Supabase (PostgreSQL) table called `drive_readings`.

Run with:  streamlit run app.py
"""

import html as htmllib
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

import simulator as sim

load_dotenv()  # reads the .env file when running locally

st.set_page_config(page_title="Drive Fleet Monitor", page_icon="⚡", layout="wide")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
TABLE = sim.TABLE_NAME
DISPLAY_TZ = "Asia/Kolkata"
AUTO_REFRESH_SECONDS = 10
PAGES = ["Fleet Overview", "Drive Detail"]
STATUS_COLORS = {
    "Healthy": "#2e9e5b",
    "Watch": "#e6a100",
    "Action Needed": "#d63a3a",
    "Offline": "#7a8594",
}
DECIMALS = {"voltage": 1, "current": 2, "temperature": 1, "vibration": 2, "frequency": 2}
NUMERIC_COLS = list(sim.THRESHOLDS) + ["health_score"]
DRIVE_LOOKUP = {d["drive_id"]: d for d in sim.DRIVES}
TIME_WINDOWS = {"Last 15 minutes": 15, "Last hour": 60, "Last 6 hours": 360, "Last 24 hours": 1440}

st.markdown(
    """
<style>
.app-title{font-size:1.9rem;font-weight:700;margin-bottom:0}
.app-sub{opacity:.7;margin-bottom:.4rem}
.sim-banner{border-left:4px solid #E2000F;background:rgba(226,0,15,.08);padding:.5rem .8rem;
  border-radius:4px;font-size:.9rem;margin:.4rem 0 1rem 0}
.drive-card{border:1px solid rgba(128,128,128,.3);border-left-width:6px;border-radius:8px;
  padding:.9rem 1rem;margin-bottom:.4rem;background:rgba(128,128,128,.06)}
.drive-head{display:flex;justify-content:space-between;align-items:center}
.drive-name{font-weight:600;font-size:1.05rem}
.drive-id{opacity:.6;font-size:.8rem}
.badge{color:#fff;padding:2px 10px;border-radius:12px;font-size:.75rem;font-weight:600}
.score{font-size:2rem;font-weight:700;line-height:1.1;margin:.4rem 0}
.score small{font-size:.9rem;opacity:.6;font-weight:400}
.readings{display:grid;grid-template-columns:1fr 1fr;gap:2px 12px;font-size:.85rem}
.readings span{opacity:.65}
.seen{opacity:.65;font-size:.78rem;margin-top:.4rem}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Supabase connection
# ----------------------------------------------------------------------------
def get_config():
    """Read credentials from environment variables (.env) or Streamlit secrets."""
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not (url and key):
        try:
            url = url or st.secrets.get("SUPABASE_URL")
            key = key or st.secrets.get("SUPABASE_KEY")
        except Exception:
            pass  # no secrets file - that's fine locally
    return url, key


@st.cache_resource
def get_client(url, key):
    return create_client(url, key)


def check_connection(client):
    """Run a REAL test query. Returns (True, None) only if the database answered."""
    try:
        client.table(TABLE).select("id").limit(1).execute()
        return True, None
    except Exception as exc:
        return False, str(exc)


def explain_db_error(message):
    m = message.lower()
    if "row-level security" in m or "42501" in m:
        return "Row Level Security is blocking this action. Re-run the policy SQL (check 3) in the Supabase SQL Editor."
    if "invalid api key" in m or "jwt" in m or "401" in m or "apikey" in m:
        return "The API key looks wrong. Copy the anon/publishable key again from Project Settings -> API."
    if "pgrst205" in m or "could not find the table" in m or "does not exist" in m:
        return f"The table '{TABLE}' was not found. Check the table name and that it is in the 'public' schema."
    if "violates not-null" in m or "null value" in m:
        return "A column rejected a missing value. Make sure 'id' is an identity column (check 1 in the SQL)."
    if "getaddrinfo" in m or "name or service" in m or "connect" in m or "timed out" in m:
        return "Could not reach Supabase. Check your internet connection and the SUPABASE_URL value."
    return "Check your .env values, table name, column names and the Supabase policies."


# ----------------------------------------------------------------------------
# Data access
# ----------------------------------------------------------------------------
def to_frame(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["recorded_at"] = pd.to_datetime(df["recorded_at"], utc=True).dt.tz_convert(DISPLAY_TZ)
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("recorded_at").reset_index(drop=True)


def fetch_latest(client):
    """Latest stored reading for each drive. Returns {drive_id: row or None}."""
    latest = {}
    for d in sim.DRIVES:
        res = (client.table(TABLE).select("*").eq("drive_id", d["drive_id"])
               .order("recorded_at", desc=True).limit(1).execute())
        latest[d["drive_id"]] = res.data[0] if res.data else None
    return latest


def fetch_history(client, drive_id, minutes):
    since = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    res = (client.table(TABLE).select("*").eq("drive_id", drive_id)
           .gte("recorded_at", since).order("recorded_at", desc=True).limit(1000).execute())
    return to_frame(res.data)


def fetch_fleet_trend(client, minutes):
    since = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    res = (client.table(TABLE).select("drive_id,health_score,recorded_at")
           .gte("recorded_at", since).order("recorded_at", desc=True).limit(1000).execute())
    return to_frame(res.data)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def compact(markup):
    """Strip indentation so Streamlit doesn't treat the HTML as a code block."""
    return "".join(line.strip() for line in markup.splitlines())


def fmt(param, value):
    return f"{float(value):.{DECIMALS[param]}f}"


def format_age(minutes):
    if minutes is None:
        return "never"
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{int(minutes)} min ago"
    return f"{int(minutes // 60)} h {int(minutes % 60)} min ago"


def drive_state(row):
    """Combine the stored status with a freshness check (Offline if data is stale)."""
    if row is None:
        return {"status": "Offline", "age_min": None, "last_seen": "never (no readings stored)"}
    last = pd.to_datetime(row["recorded_at"], utc=True)
    age = (pd.Timestamp.now(tz="UTC") - last).total_seconds() / 60
    status = "Offline" if age > sim.OFFLINE_AFTER_MINUTES else row["status"]
    return {"status": status, "age_min": age, "last_seen": format_age(age)}


def open_drive(drive_id):
    """Button callback: jump to the detail page for one drive."""
    st.session_state["page"] = "Drive Detail"
    st.session_state["selected_drive"] = drive_id


def drive_card_html(drive, row, state):
    status = state["status"]
    color = STATUS_COLORS.get(status, STATUS_COLORS["Offline"])
    anomaly = ""
    if row is None:
        score = "–"
        lines = "<div>No readings stored yet</div>"
    else:
        score = f"{float(row['health_score']):.0f}"
        lines = "".join(
            f"<div><span>{t['label']}</span> {fmt(p, row[p])} {t['unit']}</div>"
            for p, t in sim.THRESHOLDS.items()
        )
        if status in ("Watch", "Action Needed") and row.get("anomaly") not in (None, "None"):
            anomaly = f"<div class='seen'>⚠ {htmllib.escape(str(row['anomaly']))}</div>"
    prefix = "Last known values · " if (status == "Offline" and row is not None) else ""
    return f"""
    <div class="drive-card" style="border-left-color:{color}">
      <div class="drive-head">
        <div><div class="drive-name">{drive['name']}</div><div class="drive-id">{drive['drive_id']}</div></div>
        <span class="badge" style="background:{color}">{status}</span>
      </div>
      <div class="score" style="color:{color}">{score}<small> / 100</small></div>
      <div class="readings">{lines}</div>
      {anomaly}
      <div class="seen">{prefix}Last reading: {state['last_seen']}</div>
    </div>
    """


def health_gauge(score, status):
    color = STATUS_COLORS.get(status, STATUS_COLORS["Offline"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 50], "color": "rgba(214,58,58,0.25)"},
                {"range": [50, 80], "color": "rgba(230,161,0,0.25)"},
                {"range": [80, 100], "color": "rgba(46,158,91,0.25)"},
            ],
        },
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=10))
    return fig


def line_chart(df, param, outliers):
    t = sim.THRESHOLDS[param]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["recorded_at"], y=df[param], mode="lines", name=t["label"]))
    out = df[outliers]
    if not out.empty:
        fig.add_trace(go.Scatter(x=out["recorded_at"], y=out[param], mode="markers",
                                 name="Statistical outlier",
                                 marker=dict(color="#d63a3a", size=9, symbol="x")))
    for level, dash, color in (("watch", "dash", "#e6a100"), ("action", "dot", "#d63a3a")):
        if t["mode"] == "high":
            fig.add_hline(y=t[level], line_dash=dash, line_color=color, opacity=0.7)
        else:
            fig.add_hline(y=t["nominal"] + t[level], line_dash=dash, line_color=color, opacity=0.7)
            fig.add_hline(y=t["nominal"] - t[level], line_dash=dash, line_color=color, opacity=0.7)
    fig.update_layout(title=f"{t['label']} ({t['unit']})", height=300,
                      margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    return fig


def health_chart(df):
    fig = go.Figure(go.Scatter(x=df["recorded_at"], y=df["health_score"], mode="lines"))
    fig.add_hrect(y0=80, y1=100, fillcolor=STATUS_COLORS["Healthy"], opacity=0.10, line_width=0)
    fig.add_hrect(y0=50, y1=80, fillcolor=STATUS_COLORS["Watch"], opacity=0.10, line_width=0)
    fig.add_hrect(y0=0, y1=50, fillcolor=STATUS_COLORS["Action Needed"], opacity=0.10, line_width=0)
    fig.update_yaxes(range=[0, 100])
    fig.update_layout(title="Health score (0-100)", height=300,
                      margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    return fig


# ----------------------------------------------------------------------------
# Page: Fleet Overview
# ----------------------------------------------------------------------------
def show_empty_state():
    st.info(
        "The connection works, but the `drive_readings` table returned no rows.\n\n"
        "**To fill it:** click **Seed 60 minutes of history** in the sidebar.\n\n"
        "**Already inserted data but still see this?** Row Level Security may be blocking "
        "SELECT. Re-run the policy SQL (check 3) in the Supabase SQL Editor."
    )


def page_overview(client):
    latest = fetch_latest(client)
    if all(row is None for row in latest.values()):
        show_empty_state()
        return

    states = {d["drive_id"]: drive_state(latest[d["drive_id"]]) for d in sim.DRIVES}
    counts = {s: sum(1 for st_ in states.values() if st_["status"] == s) for s in STATUS_COLORS}

    cols = st.columns(5)
    cols[0].metric("Total drives", len(sim.DRIVES))
    cols[1].metric("Healthy", counts["Healthy"])
    cols[2].metric("Watch", counts["Watch"])
    cols[3].metric("Action needed", counts["Action Needed"])
    cols[4].metric("Offline", counts["Offline"])

    st.subheader("Active alerts")
    any_alert = False
    for d in sim.DRIVES:
        row, state = latest[d["drive_id"]], states[d["drive_id"]]
        tag = f"**{d['drive_id']} · {d['name']}**"
        if state["status"] == "Offline":
            st.info(f"{tag} - Offline. No reading received (last: {state['last_seen']}).")
            any_alert = True
        elif state["status"] in ("Watch", "Action Needed"):
            for f in sim.evaluate_reading(row)["findings"]:
                (st.error if f["level"] == "action" else st.warning)(f"{tag} - {f['message']}")
            any_alert = True
    if not any_alert:
        st.success("No active alerts. All reporting drives are within normal limits.")

    st.subheader("Drives")
    for start in range(0, len(sim.DRIVES), 3):
        cols = st.columns(3)
        for col, d in zip(cols, sim.DRIVES[start:start + 3]):
            with col:
                st.markdown(compact(drive_card_html(d, latest[d["drive_id"]], states[d["drive_id"]])),
                            unsafe_allow_html=True)
                st.button("View details", key=f"view_{d['drive_id']}",
                          on_click=open_drive, args=(d["drive_id"],))

    st.subheader("Fleet health trend (last hour)")
    trend = fetch_fleet_trend(client, 60)
    if trend.empty:
        st.info("No readings in the last hour. Add new readings from the sidebar.")
    else:
        fig = px.line(trend, x="recorded_at", y="health_score", color="drive_id",
                      labels={"recorded_at": "Time", "health_score": "Health score", "drive_id": "Drive"})
        fig.add_hline(y=80, line_dash="dash", line_color=STATUS_COLORS["Healthy"], opacity=0.6)
        fig.add_hline(y=50, line_dash="dash", line_color=STATUS_COLORS["Action Needed"], opacity=0.6)
        fig.update_yaxes(range=[0, 105])
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig)


# ----------------------------------------------------------------------------
# Page: Drive Detail
# ----------------------------------------------------------------------------
def page_detail(client):
    c1, c2 = st.columns([2, 1])
    drive_id = c1.selectbox("Select drive", list(DRIVE_LOOKUP), key="selected_drive",
                            format_func=lambda i: f"{i} · {DRIVE_LOOKUP[i]['name']}")
    window_label = c2.selectbox("Time window", list(TIME_WINDOWS), index=1)

    drive = DRIVE_LOOKUP[drive_id]
    latest = fetch_latest(client)[drive_id]
    state = drive_state(latest)
    status = state["status"]
    color = STATUS_COLORS.get(status, STATUS_COLORS["Offline"])

    st.markdown(
        compact(f"""<div class="app-title">{drive['name']}
        <span class="badge" style="background:{color};vertical-align:middle">{status}</span></div>
        <div class="app-sub">{drive['drive_id']} · last reading: {state['last_seen']}</div>"""),
        unsafe_allow_html=True,
    )
    st.caption(sim.SCENARIO_NOTES[drive["scenario"]])

    if latest is None:
        st.info("No readings stored for this drive yet. Use the sidebar tools to add simulated data.")
        return
    if status == "Offline":
        st.warning(f"No reading received for {state['last_seen']}. Values below are the last known values.")

    df = fetch_history(client, drive_id, TIME_WINDOWS[window_label])
    cur = df.iloc[-1] if not df.empty else latest
    prev = df.iloc[-2] if len(df) >= 2 else None

    left, right = st.columns([1, 2])
    with left:
        st.plotly_chart(health_gauge(float(latest["health_score"]), status))
    with right:
        mcols = st.columns(5)
        for col, (p, t) in zip(mcols, sim.THRESHOLDS.items()):
            delta = None if prev is None else f"{float(cur[p]) - float(prev[p]):+.{DECIMALS[p]}f}"
            col.metric(t["label"], f"{fmt(p, cur[p])} {t['unit']}", delta=delta, delta_color="off")
        st.caption("Small numbers show the change since the previous reading.")

    st.subheader("Anomaly detection and fault explanation")
    findings = sim.evaluate_reading(latest)["findings"]
    if not findings:
        st.success("All parameters are within their normal limits in the latest reading.")
    for f in findings:
        (st.error if f["level"] == "action" else st.warning)(f["message"])
    st.caption("Explanations are generic, rule-based hints for a simulated demo - not a real diagnosis.")

    table_rows = []
    for p, t in sim.THRESHOLDS.items():
        a = sim.assess_parameter(p, float(latest[p]))
        if t["mode"] == "band":
            watch, action = f"±{t['watch']:g}", f"±{t['action']:g}"
        else:
            watch, action = f"≥ {t['watch']:g}", f"≥ {t['action']:g}"
        table_rows.append({
            "Parameter": f"{t['label']} ({t['unit']})",
            "Latest": fmt(p, latest[p]),
            "Nominal": f"{t['nominal']:g}",
            "Watch limit": watch,
            "Action limit": action,
            "State": {"ok": "Normal", "watch": "Watch", "action": "Action"}[a["level"]],
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True)
    st.caption("For voltage and frequency, the limits are deviations from the nominal value.")

    st.subheader(f"Historical performance - {window_label.lower()}")
    if df.empty:
        st.info("No readings in this time window. Try a longer window.")
        return

    outliers = {p: sim.zscore_outliers(df[p]) for p in sim.THRESHOLDS}
    total = int(sum(o.sum() for o in outliers.values()))
    st.caption(f"Dashed amber = watch limit, dotted red = action limit, red × = statistical outlier "
               f"(more than 3 standard deviations from the previous 20 readings). "
               f"Outliers in this window: {total}.")

    order = ["voltage", "current", "temperature", "vibration", "frequency"]
    for i in range(0, len(order), 2):
        cols = st.columns(2)
        for col, p in zip(cols, order[i:i + 2]):
            col.plotly_chart(line_chart(df, p, outliers[p]))
        if i + 2 >= len(order):
            cols[1].plotly_chart(health_chart(df))

    st.subheader("Recent readings")
    table = df.sort_values("recorded_at", ascending=False).head(50).copy()
    table["recorded_at"] = table["recorded_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    st.dataframe(table[["recorded_at", "voltage", "current", "temperature", "vibration",
                        "frequency", "health_score", "status", "anomaly"]], hide_index=True)


# ----------------------------------------------------------------------------
# Sidebar tools and main
# ----------------------------------------------------------------------------
def run_insert(client, rows, what):
    """Insert rows and remember the REAL outcome to show after the page reloads."""
    try:
        count = sim.insert_rows(client, rows)
        st.session_state["flash"] = ("success", f"Database confirmed {count} simulated rows inserted ({what}).")
    except Exception as exc:
        st.session_state["flash"] = ("error", f"Insert failed: {exc}. {explain_db_error(str(exc))}")
    st.rerun()


def sidebar_tools(client):
    st.sidebar.divider()
    st.sidebar.subheader("Simulation tools")
    st.sidebar.caption("These buttons write SIMULATED readings into your Supabase table.")
    if st.sidebar.button("Add one new reading per drive"):
        run_insert(client, sim.generate_live_batch(), "one live batch")
    if st.sidebar.button("Seed 60 minutes of history"):
        run_insert(client, sim.generate_history(60, 30), "60 minutes of history")
    live = st.sidebar.checkbox(f"Live simulation (new readings every {AUTO_REFRESH_SECONDS} s)")
    auto = st.sidebar.checkbox(f"Auto-refresh every {AUTO_REFRESH_SECONDS} s")
    return auto, live


def maybe_live_insert(client):
    last = st.session_state.get("last_live_insert", 0.0)
    if time.time() - last < AUTO_REFRESH_SECONDS - 1:
        return
    try:
        sim.insert_rows(client, sim.generate_live_batch())
    except Exception as exc:
        st.session_state["flash"] = ("error", f"Live insert failed: {exc}. {explain_db_error(str(exc))}")
    st.session_state["last_live_insert"] = time.time()


def show_setup_help():
    st.error("Supabase credentials were not found.")
    st.markdown("Create a file named `.env` in the project folder (next to `app.py`) containing:")
    st.code("SUPABASE_URL=https://YOUR-PROJECT-ID.supabase.co\nSUPABASE_KEY=YOUR-ANON-OR-PUBLISHABLE-KEY",
            language="text")
    st.markdown("Then stop the app (Ctrl+C in the terminal) and run `streamlit run app.py` again.")


def main():
    st.session_state.setdefault("page", PAGES[0])
    st.session_state.setdefault("selected_drive", sim.DRIVES[0]["drive_id"])

    st.markdown('<div class="app-title">Drive Fleet Monitoring Dashboard</div>'
                '<div class="app-sub">Centralized cloud-based remote monitoring prototype</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="sim-banner"><b>Simulated data.</b> Readings are generated by a Python simulator '
        'and are not measurements from real hardware. Independent student prototype, not affiliated '
        'with or endorsed by Danfoss. Thresholds and health scores are simple illustrative rules.</div>',
        unsafe_allow_html=True)

    st.sidebar.title("Fleet Monitor")
    st.sidebar.radio("Navigation", PAGES, key="page")

    url, key = get_config()
    if not url or not key:
        show_setup_help()
        st.stop()

    try:
        client = get_client(url, key)
    except Exception as exc:
        st.sidebar.error("Could not create the Supabase client.")
        st.error(f"Could not create the Supabase client: {exc}")
        st.info("Check that SUPABASE_URL starts with https:// and ends with .supabase.co")
        st.stop()

    ok, error = check_connection(client)
    if not ok:
        st.sidebar.error("Database NOT reachable.")
        st.error(f"The test query to Supabase failed: {error}")
        st.info(explain_db_error(error))
        st.stop()
    st.sidebar.success("Database reachable (test query succeeded).")

    auto, live = sidebar_tools(client)
    if live:
        maybe_live_insert(client)

    flash = st.session_state.pop("flash", None)
    if flash:
        (st.success if flash[0] == "success" else st.error)(flash[1])

    try:
        if st.session_state["page"] == "Fleet Overview":
            page_overview(client)
        else:
            page_detail(client)
    except Exception as exc:
        st.error(f"Could not load data from Supabase: {exc}")
        st.info(explain_db_error(str(exc)))

    if auto or live:
        time.sleep(AUTO_REFRESH_SECONDS)
        st.rerun()


main()