"""
AURELIA GLOBAL AIRWAYS  |  BUSINESS OPERATIONS PREDICTIVE SUPPORT SYSTEM  (Streamlit app, version 3)
====================================================================================================
One file. Save it as  app.py  next to your  aurelia_deploy  folder and run it.

    my_project/
        app.py
        aurelia_deploy/   (models, scalers, features, encoding, config.json ... from step 18)

HOW TO RUN (terminal, inside my_project):
    pip install streamlit pandas numpy scikit-learn joblib
    streamlit run app.py

THE MENU (one page per business objective, the same layout as your other Streamlit apps):
    Home                               what is in the app and which models loaded
    1  Sales and channel demand        ticket forecast, revenue forecast
    2  Safety and margin               flight delay, flight incident, flight profit margin
    3  Booking and account fraud       booking fraud, loyalty redemption fraud
    4  Churn and satisfaction          churn risk, satisfaction score, customer segment
    5  Customers and route expansion   route profit margin, route incident rate
    Prediction log                     every prediction you ran in this session, with a download button

EACH OBJECTIVE PAGE HAS TWO TABS:
    Single case          fill in a short form (drop-downs for categories, number boxes for the rest) and press Predict
    Many cases (CSV)     upload a file, score every row, download the result

HOW A PREDICTION WORKS (the same path you built in steps 7 to 17):
    your inputs -> typical values fill anything you leave alone -> saved scaler -> saved model -> result
"""
import os, re, glob, json, datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Aurelia Predictive Support System", page_icon="✈️", layout="wide")

# ------------------------------------------------------------------ 1. SETTINGS (edit the wording here)
HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = next((p for p in (os.path.join(HERE, "aurelia_deploy"), os.path.join(os.getcwd(), "aurelia_deploy")) if os.path.isdir(p)), None)

OBJECTIVES = {
    1: "Sales and Channel Demand Forecaster",
    2: "Operational Safety and Profit Margin Predictor",
    3: "Booking and Account Fraud Detector",
    4: "Churn and Satisfaction Predictor",
    5: "Customer and Route Expansion Engine",
}
PAGE_NAMES = {1: "1  Sales and channel demand", 2: "2  Safety and margin", 3: "3  Booking and account fraud",
              4: "4  Churn and satisfaction", 5: "5  Customers and route expansion"}
ABOUT_OBJ = {
    1: "How many tickets and how much revenue will a sales channel bring in? Use it to match seats, staff and budgets to demand.",
    2: "Which flights are likely to be delayed or have an incident, and what profit margin will a flight make?",
    3: "Which bookings and loyalty redemptions look like fraud? Rank them so reviewers look at the riskiest first.",
    4: "Which customers are likely to leave, how satisfied will they be, and which behaviour group do they belong to?",
    5: "What profit margin and incident rate should we expect on a route? Use it to compare routes and candidate destinations.",
}
# task -> (objective number, plain title, what the number means, display format)
TASKS = {
    "Demand_Tickets":        (1, "Ticket demand forecast",        "Expected tickets for the channel and month",       "{:,.0f} tickets"),
    "Demand_Revenue":        (1, "Revenue demand forecast",       "Expected revenue (USD) for the channel and month", "${:,.0f}"),
    "Flight_Delay":          (2, "Flight delay risk",             "Delay risk score",                                 "{:.1%}"),
    "Flight_Incident":       (2, "Flight incident risk",          "Incident risk score",                              "{:.1%}"),
    "Flight_Margin":         (2, "Flight profit margin",          "Expected profit margin (percentage points)",       "{:.1f}"),
    "Booking_Fraud":         (3, "Booking fraud risk",            "Booking fraud risk score",                         "{:.1%}"),
    "Redemption_Fraud":      (3, "Loyalty redemption fraud risk", "Redemption fraud risk score",                      "{:.1%}"),
    "Customer_Churn":        (4, "Customer churn risk",           "Churn risk score",                                 "{:.1%}"),
    "Customer_Satisfaction": (4, "Customer satisfaction score",   "Expected satisfaction score",                      "{:.2f}"),
    "Customer_Segmentation": (4, "Customer segment",              "Behaviour group the customer belongs to",          "Segment {:.0f}"),
    "Route_Margin":          (5, "Route profit margin",           "Expected route margin",                            "{:.1f}"),
    "Route_Incident":        (5, "Route incident rate",           "Expected incident rate on the route",              "{:.3f}"),
}
# which analytical base table (ABT) each task came from; used to read the saved encoding recipe (category names)
TASK_ABT = {"Demand_Tickets": "Channel_Demand", "Demand_Revenue": "Channel_Demand", "Flight_Delay": "Flight_Safety", "Flight_Incident": "Flight_Safety",
            "Flight_Margin": "Flight_Safety", "Booking_Fraud": "Booking_Fraud", "Redemption_Fraud": "Redemption_Fraud", "Customer_Churn": "Customer_Churn",
            "Customer_Satisfaction": "Customer_Satisfaction", "Customer_Segmentation": "Customer_Churn", "Route_Margin": "Route_Training",
            "Route_Incident": "Route_Training"}
ORDERS = {"loyalty_tier": ["Blue", "Silver", "Gold", "Platinum"], "fare_class": ["Economy", "Premium economy", "Business", "First"],
          "preferred_cabin": ["Economy", "Premium economy", "Business", "First"], "priority": ["Low", "Medium", "High", "Urgent", "Critical"]}
# risk tasks: (advice if Act now, advice if Watch, advice if Normal)
ADVICE = {
    "Flight_Delay": ("Add a buffer: spare aircraft or crew, tighter turnaround checks, earlier alerts.", "Some risk. Watch this flight and keep a quick backup plan ready.", "Low risk. Normal handling."),
    "Flight_Incident": ("Add extra pre-departure checks and keep operations control informed.", "Some risk. Make sure the routine checks are complete.", "Low risk. Normal handling."),
    "Booking_Fraud": ("Send to manual review or ask for extra verification (OTP, card check).", "Some risk. Check the payment details before ticketing.", "Low risk. Process as normal."),
    "Redemption_Fraud": ("Hold the redemption for review or ask for extra verification.", "Some risk. Confirm the account owner before approving.", "Low risk. Process as normal."),
    "Customer_Churn": ("Add to the retention offer list and plan personal outreach.", "Some risk. Include in the next loyalty campaign.", "Low risk. Keep the usual contact plan."),
}
ACT_AT, WATCH_AT = 1.5, 1.15      # a score 1.5x the typical case = "Act now"; 1.15x = "Watch"
LOWER = 0.67                       # below 0.67x the typical case = clearly lower than typical
KEY_INPUTS = 12                    # how many inputs are shown up front (the rest sit under "More inputs")


# ------------------------------------------------------------------ 2. LOADING (cached so the app stays fast)
@st.cache_resource
def load_task(task):
    """Load the saved model, scaler and feature list for one task. Returns a dict with 'error' if anything is missing."""
    try:
        model = joblib.load(os.path.join(DEPLOY, "models", f"{task}_model.joblib"))
        scaler = joblib.load(os.path.join(DEPLOY, "scalers", f"{task}_scaler.joblib"))
        with open(os.path.join(DEPLOY, "features", f"{task}_features.json"), encoding="utf-8") as f:
            spec = json.load(f)
        return dict(task=task, model=model["model"], name=model.get("name", ""), prep=scaler["prep"], features_in=list(scaler["features_in"]),
                    model_features=list(spec["model_features"]))
    except Exception as e:
        return dict(task=task, error=str(e)[:200])


@st.cache_resource
def load_encoding():
    """The saved step 7 recipe (names of categories). Optional: without it the app still works, with plainer labels."""
    try:
        return pd.read_pickle(os.path.join(DEPLOY, "encoding", "_spec.pkl"))
    except Exception:
        return {}


def available_tasks():
    files = glob.glob(os.path.join(DEPLOY, "models", "*_model.joblib"))
    return sorted(os.path.basename(f)[:-len("_model.joblib")] for f in files)


@st.cache_data
def load_config():
    p = os.path.join(DEPLOY, "config.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ 3. HELPERS
def kind_of(task, model):
    if "Segmentation" in task:
        return "clustering"
    return "classification" if hasattr(model, "predict_proba") else "regression"


def nice(name):
    return str(name).replace("_", " ").strip().capitalize()


def clean(text):
    return re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_")


def title_of(task):
    return TASKS.get(task, (0, nice(task)))[1]


def show_table(df, **kw):
    """Show a table full width. Works on old and new Streamlit versions (no warnings)."""
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def typical_values(prep):
    """Typical (median) value and a 'normal range' for every input column, read from the fitted scaler."""
    info = {}
    for name, trans, cols in prep.transformers_:
        if name in ("miss", "remainder"):
            continue
        imp = trans.named_steps["imp"] if isinstance(trans, Pipeline) else trans
        sc = trans.named_steps.get("sc") if isinstance(trans, Pipeline) else None
        for i, c in enumerate(cols):
            d = float(imp.statistics_[i]) if np.isfinite(imp.statistics_[i]) else 0.0
            item = dict(default=d, is_flag=sc is None, range=None)
            if sc is not None and hasattr(sc, "mean_") and np.isfinite(sc.scale_[i]):
                item["range"] = (float(sc.mean_[i] - 2 * sc.scale_[i]), float(sc.mean_[i] + 2 * sc.scale_[i]))
            info[c] = item
    return info


def importances(t):
    """How much each input matters to the model (linear, tree and clustering models). Only inputs the model really uses are kept."""
    m = t["model"]
    for attr in ("regressor_", "best_estimator_"):
        m = getattr(m, attr, m)
    if isinstance(m, Pipeline):
        m = m.steps[-1][1]
    n = len(t["model_features"])
    try:
        if hasattr(m, "feature_importances_"):
            v = np.asarray(m.feature_importances_, dtype=float)
        elif hasattr(m, "coef_"):
            v = np.abs(np.asarray(m.coef_, dtype=float)).reshape(-1, n).max(axis=0)
        elif hasattr(m, "cluster_centers_"):
            v = np.var(m.cluster_centers_, axis=0)
        elif hasattr(m, "means_"):
            v = np.var(m.means_, axis=0)
        else:
            v = np.zeros(n)
    except Exception:
        v = np.zeros(n)
    s = pd.Series(v, index=t["model_features"])
    return s[[c for c in s.index if c in t["features_in"]]].sort_values(ascending=False)


def predict(t, raw):
    """raw = DataFrame with the input columns. Returns the prediction for every row."""
    full = pd.DataFrame({c: raw[c] if c in raw.columns else np.nan for c in t["features_in"]}, index=raw.index)
    Z = t["prep"].transform(full)
    if not isinstance(Z, pd.DataFrame):
        Z = pd.DataFrame(Z, columns=t["prep"].get_feature_names_out(), index=raw.index)
    X = Z[t["model_features"]]
    m, kind = t["model"], kind_of(t["task"], t["model"])
    if kind == "classification":
        classes = list(getattr(m, "classes_", [0, 1]))
        return m.predict_proba(X)[:, classes.index(1) if 1 in classes else -1]
    return np.asarray(m.predict(X), dtype=float)


def fill_defaults(t, df, info):
    """Any input the user did not give gets the typical value from the training data."""
    out = df.copy()
    for c in t["features_in"]:
        d = info.get(c, {}).get("default", 0.0)
        out[c] = d if c not in out.columns else pd.to_numeric(out[c], errors="coerce").fillna(d)
    return out


def add_to_log(objective, case, result, verdict):
    st.session_state.setdefault("log", [])
    st.session_state["log"].append({"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "objective": objective, "model": case,
                                    "result": result, "verdict": verdict})


# ------------------------------------------------------------------ 4. THE INPUT FORM (built from the model's own inputs)
def build_items(task, imp, info):
    """Turn the model's inputs into form fields, most important first.
    One-hot columns (channel__Web, channel__OTA ...) become ONE drop-down; ordered, yes/no and frequency columns get readable drop-downs."""
    items, seen = [], {}
    for c in imp.index:
        if "__" in c:
            base = c.split("__")[0]
            if base in seen:
                seen[base]["cols"].append(c)
                continue
            it = dict(kind="cat", base=base, cols=[c])
        elif c.endswith("_ord"):
            it = dict(kind="ord", base=c[:-4], cols=[c])
        elif c.endswith("_bin"):
            it = dict(kind="bin", base=c[:-4], cols=[c])
        elif c.endswith("_freq"):
            it = dict(kind="freq", base=c[:-5], cols=[c])
        elif info.get(c, {}).get("is_flag"):
            it = dict(kind="flag", base=c, cols=[c])
        else:
            it = dict(kind="num", base=c, cols=[c])
        seen[it["base"]] = it
        items.append(it)
    return items


def col_spec(task, base):
    spec = load_encoding().get(TASK_ABT.get(task), {})
    return spec.get(base) if isinstance(spec, dict) else None


def render_item(task, it, info):
    """Draw ONE input and return {column: value}. Every widget has a unique key."""
    key, base, label = f"{task}_{it['base']}", it["base"], nice(it["base"])
    sp = col_spec(task, base) or {}
    c0 = it["cols"][0]
    d0 = info.get(c0, {}).get("default", 0.0)

    if it["kind"] == "cat":
        levels = {}
        for col in it["cols"]:
            lvl = col.split("__", 1)[1]
            orig = next((l for l in sp.get("levels", []) if clean(l) == lvl), lvl.replace("_", " "))
            levels[str(orig)] = col
        baseline = str(sp["levels"][0]) if sp.get("levels") else "Most common / not listed"
        options = [baseline] + list(levels)
        start = next((i + 1 for i, col in enumerate(levels.values()) if info.get(col, {}).get("default", 0) >= 0.5), 0)
        pick = st.selectbox(label, options, index=start, key=key)
        return {col: float(pick == name) for name, col in levels.items()}

    if it["kind"] == "ord":
        order = ORDERS.get(base) or [str(k).capitalize() for k, _ in sorted(sp.get("mapping", {}).items(), key=lambda kv: kv[1])]
        if order:
            pick = st.selectbox(label, order, index=int(min(max(round(d0), 0), len(order) - 1)), key=key)
            return {c0: float(order.index(pick))}

    if it["kind"] == "bin":
        names = [str(k) for k, _ in sorted(sp.get("mapping", {"No": 0, "Yes": 1}).items(), key=lambda kv: kv[1])] if sp.get("mapping") else ["No", "Yes"]
        pick = st.selectbox(label, names, index=int(min(max(round(d0), 0), len(names) - 1)), key=key)
        return {c0: float(names.index(pick))}

    if it["kind"] == "freq" and sp.get("mapping"):
        mp = dict(sorted(sp["mapping"].items(), key=lambda kv: -kv[1]))
        names = [str(k) for k in mp]
        start = int(np.argmin([abs(v - d0) for v in mp.values()]))
        pick = st.selectbox(label, names, index=start, key=key)
        return {c0: float(list(mp.values())[names.index(pick)])}

    if it["kind"] == "flag":
        pick = st.selectbox(label, ["No", "Yes"], index=1 if d0 >= 0.5 else 0, key=key)
        return {c0: float(pick == "Yes")}

    rng = info.get(c0, {}).get("range")
    hint = f"Typical value {d0:,.2f}" + (f". Normal range about {rng[0]:,.1f} to {rng[1]:,.1f}." if rng else ".")
    return {c0: float(st.number_input(label, value=float(d0), step=float(max(round(abs(d0) * 0.05, 2), 0.01)), format="%.2f", help=hint, key=key))}


def warning_signs(values, info):
    """Inputs that sit outside the normal range seen in training."""
    out = []
    for c, v in values.items():
        rng = info.get(c, {}).get("range")
        if rng and not info[c]["is_flag"] and (v < rng[0] or v > rng[1]):
            out.append(f"{nice(re.sub(r'_(ord|bin|freq)$', '', c))} is {'high' if v > rng[1] else 'low'} ({v:,.1f}; normal about {rng[0]:,.1f} to {rng[1]:,.1f})")
    return out[:6]


# ------------------------------------------------------------------ 5. PAGES
def page_home():
    st.title("Aurelia Global Airways")
    st.subheader("Business Operations Predictive Support System")
    st.write("Five prediction objectives, twelve models, one app. Open an objective in the menu on the left, fill in a short form and press **Predict**, "
             "or upload a CSV file to score many cases at once.")
    tasks = available_tasks()
    health = {t: load_task(t) for t in tasks}
    a, b, c = st.columns(3)
    a.metric("Objectives", len(OBJECTIVES))
    b.metric("Models found", len(tasks))
    c.metric("Models loaded without errors", sum("error" not in h for h in health.values()))

    st.markdown("#### The five objectives")
    rows = []
    for n in OBJECTIVES:
        for t, meta in TASKS.items():
            if meta[0] != n:
                continue
            h = health.get(t)
            status = "Not found" if h is None else ("Error: " + h["error"] if "error" in h else "Ready")
            algo = "" if h is None or "error" in h else h.get("name", "")
            rows.append({"Objective": f"{n}. {OBJECTIVES[n]}", "What it predicts": meta[1], "Algorithm": algo, "Status": status})
    show_table(pd.DataFrame(rows), hide_index=True)

    st.markdown("#### How to use it")
    st.markdown("1. Pick an objective in the menu, then pick what you want to predict.\n"
                "2. Fill in what you know. The most important inputs come first; anything you leave alone uses the typical value from the training data.\n"
                "3. Press **Predict**. Every prediction is saved in the **Prediction log**, where you can download it.")
    st.info("Scores rank risk from low to high. They are not exact chances. The data behind the models is synthetic, "
            "so the app demonstrates the method, not real airline performance. Money figures in the project use placeholder costs.")


def single_case(task, t):
    meta = TASKS.get(task, (0, nice(task), "Prediction", "{:.3f}"))
    info, imp = typical_values(t["prep"]), importances(t)
    items = build_items(task, imp, info)
    st.caption(f"{meta[2]}. Algorithm: {t['name'] or 'saved model'}. Inputs are listed most important first.")

    values = {}
    with st.form(f"form_{task}"):
        cols = st.columns(3)
        for i, it in enumerate(items[:KEY_INPUTS]):
            with cols[i % 3]:
                values.update(render_item(task, it, info))
        if len(items) > KEY_INPUTS:
            with st.expander(f"More inputs (optional, {len(items) - KEY_INPUTS} more)"):
                more = st.columns(3)
                for i, it in enumerate(items[KEY_INPUTS:]):
                    with more[i % 3]:
                        values.update(render_item(task, it, info))
        go = st.form_submit_button("Predict", type="primary")
    if not go:
        st.info("Fill in what you know and press **Predict**. With nothing changed you will see the typical case.")
        return

    row = fill_defaults(t, pd.DataFrame([values]), info)
    typical = fill_defaults(t, pd.DataFrame([{}]), info)
    result, base = float(predict(t, row)[0]), float(predict(t, typical)[0])
    kind = kind_of(task, t["model"])
    signs = warning_signs(values, info)
    st.markdown(f"### Result: {meta[1]}")
    verdict = ""
    if kind == "classification":
        ratio = result / base if base > 0 else np.nan
        verdict = "n/a" if not np.isfinite(ratio) else ("Act now" if ratio >= ACT_AT else "Watch" if ratio >= WATCH_AT else "Normal")
        a, b, c = st.columns(3)
        a.metric(meta[2], meta[3].format(result))
        b.metric("Typical case", meta[3].format(base))
        c.metric("Verdict", verdict, f"{min(ratio, 10):.1f}x typical" if np.isfinite(ratio) else None, delta_color="off")
        st.progress(float(min(max(result, 0), 1)))
        act, watch, ok = ADVICE.get(task, ("Review this case.", "Some risk. Keep an eye on it.", "Low risk. Normal handling."))
        {"Act now": st.error, "Watch": st.warning}.get(verdict, st.success)(act if verdict == "Act now" else watch if verdict == "Watch" else ok)
        st.caption("The score ranks risk. It is not an exact probability.")
        shown = meta[3].format(result)
    elif kind == "regression":
        a, b, c = st.columns(3)
        a.metric(meta[2], meta[3].format(result))
        b.metric("Typical case", meta[3].format(base))
        c.metric("Difference from typical", f"{result - base:+,.2f}")
        shown = meta[3].format(result)
    else:
        a, b = st.columns(2)
        a.metric(meta[2], meta[3].format(result))
        b.metric("Typical case falls in", meta[3].format(base))
        st.caption("Segments are behaviour groups. The Power BI dashboard (page 5) shows what defines each group.")
        shown = meta[3].format(result)
    st.markdown("**Inputs outside the normal range:** " + ("; ".join(signs) if signs else "none"))
    with st.expander("Which inputs matter most for this model"):
        st.bar_chart(imp.head(10).rename(index=lambda c: nice(re.sub(r"_(ord|bin|freq)$", "", c).replace("__", " "))))
    add_to_log(f"{[k for k, v in OBJECTIVES.items() if k == meta[0]] and meta[0]}", meta[1], shown, verdict or "-")


def many_cases(task, t):
    info, imp = typical_values(t["prep"]), importances(t)
    st.write("Upload a CSV where each row is one case. Use the column names from the template. Columns you leave out use typical values.")
    template = pd.DataFrame([{c: info.get(c, {}).get("default", 0.0) for c in imp.index[:10]}])
    st.download_button("Download a CSV template", template.to_csv(index=False), file_name=f"{task}_template.csv", mime="text/csv", key=f"tpl_{task}")
    up = st.file_uploader("Your CSV file", type="csv", key=f"up_{task}")
    if up is None:
        return
    df = pd.read_csv(up)
    matched = [c for c in df.columns if c in t["features_in"]]
    st.caption(f"{len(df):,} rows. {len(matched)} of your columns match the model inputs; the rest use typical values.")
    if not matched:
        st.error("None of your columns match the model inputs. Download the template and use its column names.")
        return
    out = df.copy()
    kind = kind_of(task, t["model"])
    score = predict(t, fill_defaults(t, df, info))
    if kind == "classification":
        out["risk_score"] = score
        shares = load_config().get("risk_band_top_share", {}).get(task, [0.10, 0.20])
        rank = out["risk_score"].rank(ascending=False, method="first") / len(out)
        out["risk_band"] = np.where(rank <= shares[0], "High", np.where(rank <= shares[0] + shares[1], "Medium", "Low"))
        st.caption(f"Bands rank this file: High = top {shares[0]:.0%} of scores, Medium = next {shares[1]:.0%}, Low = the rest.")
        st.bar_chart(out["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0))
        out = out.sort_values("risk_score", ascending=False)
    elif kind == "regression":
        out["prediction"] = score
        st.metric("Average prediction", f"{score.mean():,.2f}")
        if task.startswith("Route"):
            out = out.sort_values("prediction", ascending=(task == "Route_Incident"))
    else:
        out["segment"] = score.astype(int)
        st.bar_chart(out["segment"].value_counts().sort_index())
    show_table(out.head(200))
    st.download_button("Download scored results", out.to_csv(index=False), file_name=f"{task}_scored.csv", mime="text/csv", key=f"dl_{task}")


def make_objective_page(n):
    def page():
        st.header(f"{n}. {OBJECTIVES[n]}")
        st.write(ABOUT_OBJ[n])
        found = available_tasks()
        mine = [t for t in TASKS if TASKS[t][0] == n and t in found]
        missing = [TASKS[t][1] for t in TASKS if TASKS[t][0] == n and t not in found]
        if missing:
            st.warning("Not found in aurelia_deploy/models: " + ", ".join(missing) + ". Re-run steps 17 and 18 and copy the new folder.")
        if not mine:
            st.error("No model for this objective was found.")
            return
        task = st.radio("What do you want to predict?", mine, format_func=title_of, horizontal=True, key=f"pick_{n}")
        t = load_task(task)
        if "error" in t:
            st.error(f"This model could not be loaded: {t['error']}. Check that scikit-learn matches the training version.")
            return
        one, many = st.tabs(["Single case", "Many cases (CSV file)"])
        with one:
            single_case(task, t)
        with many:
            many_cases(task, t)
    return page


def page_log():
    st.header("Prediction log")
    st.write("Every prediction you run in this session is listed here. Download it to keep a record.")
    log = st.session_state.get("log", [])
    if not log:
        st.info("Nothing yet. Run a prediction on one of the objective pages.")
        return
    table = pd.DataFrame(log)
    show_table(table)
    st.download_button("Download log as CSV", table.to_csv(index=False).encode("utf-8"), "aurelia_prediction_log.csv", "text/csv")
    if st.button("Clear log"):
        st.session_state["log"] = []
        st.rerun()


# ------------------------------------------------------------------ 6. APP START
if DEPLOY is None:
    st.error("The aurelia_deploy folder was not found. Put it next to app.py (see the top of this file), then refresh.")
    st.stop()
if not available_tasks():
    st.error("No models found in aurelia_deploy/models. Run steps 17 and 18 first.")
    st.stop()

PAGES = {"Home": page_home, **{PAGE_NAMES[n]: make_objective_page(n) for n in OBJECTIVES}, "Prediction log": page_log}
st.sidebar.title("Aurelia Global Airways")
st.sidebar.caption("Business Operations Predictive Support System")
choice = st.sidebar.radio("Go to", list(PAGES))
PAGES[choice]()
st.sidebar.caption("Decision support only. Built from the Aurelia ML project (synthetic data).")