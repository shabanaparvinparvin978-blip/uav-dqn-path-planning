import heapq
import math
import random
import time

import matplotlib.pyplot as plt
import requests
import streamlit as st
from matplotlib.patches import Rectangle

st.set_page_config(page_title="UAV DQN Path Planning", page_icon="🚁", layout="wide")

N = 50  # grid size

st.markdown("""
<style>
.hero {padding:1.4rem 1.8rem; border-radius:16px; margin-bottom:1rem;
       background:linear-gradient(120deg,#0f172a,#1e3a8a 60%,#0e7490); color:#fff;}
.hero h1 {color:#fff; margin:0; font-size:2rem;}
.hero p {margin:.3rem 0 0; opacity:.85;}
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.25);
       border-radius:12px; padding:.8rem 1rem;}
</style>
""", unsafe_allow_html=True)

# ---------- Language ----------
lang = st.sidebar.radio("Language / భాష", ["English", "తెలుగు"], horizontal=True)


def t(en, te):
    return te if lang == "తెలుగు" else en


# ---------- State ----------
ss = st.session_state
ss.setdefault("obstacles", set())
ss.setdefault("zones", set())
ss.setdefault("results", None)


def clear_results():
    ss.results = None


# ---------- Classical planners (run locally) ----------
def search(start, goal, blocked, heuristic=False):
    """BFS (heuristic=False) or A* (heuristic=True), 4-direction moves."""
    def h(p):
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1]) if heuristic else 0

    queue = [(h(start), 0, start)]
    parent, cost, seen = {start: None}, {start: 0}, []
    while queue:
        _, g, cur = heapq.heappop(queue)
        if g > cost[cur]:
            continue
        seen.append(cur)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1], seen
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < N and 0 <= nxt[1] < N) or nxt in blocked:
                continue
            if g + 1 < cost.get(nxt, math.inf):
                cost[nxt], parent[nxt] = g + 1, cur
                heapq.heappush(queue, (g + 1 + h(nxt), g + 1, nxt))
    return [], seen


def path_length(path):
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def is_valid(path, start, goal, blocked):
    """Independently verify a route: endpoints, bounds, obstacles, no jumps."""
    if not path or path[0] != start or path[-1] != goal:
        return False
    if any(p in blocked or not (0 <= p[0] < N and 0 <= p[1] < N) for p in path):
        return False
    return all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1
               for a, b in zip(path, path[1:]))


def call_dqn(url, start, goal, blocked):
    response = requests.post(
        url.rstrip("/") + "/api/dqn",
        json={"R": N, "C": N,
              "start": start[1] * N + start[0],
              "goal": goal[1] * N + goal[0],
              "blocked": [y * N + x for x, y in sorted(blocked)]},
        headers={"ngrok-skip-browser-warning": "true"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def draw_grid(start, goal, routes=None, explored=None):
    fig, ax = plt.subplots(figsize=(8, 8))
    for cells, color in ((explored or [], "#bfdbfe"),
                         (ss.obstacles, "#334155"),
                         (ss.zones, "#f87171")):
        for x, y in cells:
            ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, color=color))
    styles = {"DQN": ("#2563eb", "-"), "A*": ("#f59e0b", "--"), "BFS": ("#16a34a", ":")}
    for name, path in (routes or {}).items():
        if path:
            xs, ys = zip(*path)
            color, line = styles[name]
            ax.plot(xs, ys, line, color=color, linewidth=2.5, label=name)
    ax.scatter(*start, s=160, marker="s", color="#059669", label="Start (UAV)", zorder=5)
    ax.scatter(*goal, s=260, marker="*", color="#dc2626", label="Goal", zorder=5)
    ax.set(xlim=(-.5, N - .5), ylim=(-.5, N - .5), xlabel="X", ylabel="Y", aspect="equal")
    ax.grid(True, alpha=.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    st.pyplot(fig)
    plt.close(fig)


# ---------- Sidebar ----------
pages = {"dash": t("Dashboard", "డాష్‌బోర్డ్"),
         "plan": t("Path Planning", "మార్గ ప్రణాళిక"),
         "about": t("About Project", "ప్రాజెక్ట్ గురించి")}
page = st.sidebar.radio(t("Module", "విభాగం"), list(pages), format_func=pages.get)
url = st.sidebar.text_input("Backend (ngrok) URL", value="https://pull-blustery-constable.ngrok-free.dev")

st.sidebar.subheader(t("Mission points", "మిషన్ పాయింట్లు"))
c1, c2 = st.sidebar.columns(2)
start = (c1.number_input("Start X", 0, N - 1, 46, on_change=clear_results),
         c2.number_input("Start Y", 0, N - 1, 7, on_change=clear_results))
goal = (c1.number_input("Goal X", 0, N - 1, 22, on_change=clear_results),
        c2.number_input("Goal Y", 0, N - 1, 7, on_change=clear_results))

ss.obstacles -= {start, goal}
ss.zones -= {start, goal}
blocked = ss.obstacles | ss.zones

st.markdown(f"""<div class="hero"><h1>🚁 UAV DQN Path Planning</h1>
<p>{t("Intelligent UAV navigation using a Deep Q-Network",
      "Deep Q-Network తో తెలివైన UAV నావిగేషన్")}</p></div>""", unsafe_allow_html=True)

# ---------- Pages ----------
if page == "dash":
    st.subheader(t("Mission overview", "మిషన్ వివరాలు"))
    cols = st.columns(4)
    cols[0].metric(t("Grid size", "గ్రిడ్ సైజు"), f"{N} × {N}")
    cols[1].metric(t("Start", "ప్రారంభం"), str(start))
    cols[2].metric(t("Goal", "గమ్యం"), str(goal))
    cols[3].metric(t("Blocked cells", "అడ్డంకి సెల్స్"), len(blocked))
    draw_grid(start, goal)

elif page == "plan":
    with st.expander(t("Obstacles and restricted zones",
                       "అడ్డంకులు, నిషేధిత ప్రాంతాలు"), expanded=True):
        a, b, c, d, e = st.columns(5)
        x = a.number_input("X", 0, N - 1, 34)
        y = b.number_input("Y", 0, N - 1, 2)
        w = c.number_input(t("Width", "వెడల్పు"), 1, N, 2)
        h = d.number_input(t("Height", "ఎత్తు"), 1, N, 12)
        kind = e.selectbox(t("Type", "రకం"), ["obstacle", "zone"],
                           format_func=lambda k: t("Obstacle", "అడ్డంకి") if k == "obstacle"
                           else t("Restricted zone", "నిషేధిత ప్రాంతం"))
        cells = {(i, j) for i in range(x, min(x + w, N))
                 for j in range(y, min(y + h, N))} - {start, goal}
        b1, b2, b3, b4 = st.columns(4)
        if b1.button(t("➕ Add", "➕ జోడించు")):
            (ss.obstacles if kind == "obstacle" else ss.zones).update(cells)
            clear_results()
            st.rerun()
        if b2.button(t("➖ Remove", "➖ తొలగించు")):
            ss.obstacles -= cells
            ss.zones -= cells
            clear_results()
            st.rerun()
        if b3.button(t("🎲 Random obstacles", "🎲 రాండమ్ అడ్డంకులు")):
            free = [(i, j) for i in range(N) for j in range(N) if (i, j) not in (start, goal)]
            ss.obstacles = set(random.sample(free, 300))
            clear_results()
            st.rerun()
        if b4.button(t("♻️ Reset", "♻️ రీసెట్")):
            ss.obstacles, ss.zones = set(), set()
            clear_results()
            st.rerun()

    if st.button(t("🚀 Generate and compare routes", "🚀 మార్గాలు రూపొందించి పోల్చు"),
                 type="primary"):
        results = {}
        for name, use_h in (("A*", True), ("BFS", False)):
            t0 = time.perf_counter()
            path, seen = search(start, goal, blocked, use_h)
            results[name] = {"path": path, "seen": seen,
                             "ms": (time.perf_counter() - t0) * 1000}
        if not url:
            st.warning(t("Enter the backend URL to run DQN.",
                         "DQN రన్ చేయడానికి backend URL ఇవ్వండి."))
        else:
            try:
                with st.spinner("DQN..."):
                    t0 = time.perf_counter()
                    data = call_dqn(url, start, goal, blocked)
                    ms = (time.perf_counter() - t0) * 1000
                results["DQN"] = {"path": [tuple(p) for p in data["path"]], "ms": ms,
                                  "reward": data["reward"],
                                  "claimed": data["mission_success"]}
            except (requests.RequestException, KeyError, ValueError) as err:
                st.error(f"DQN backend error: {err}")
        ss.results = results

    results = ss.results or {}
    dqn = results.get("DQN")
    if dqn:
        ok = dqn["claimed"] and is_valid(dqn["path"], start, goal, blocked)
        if ok:
            st.success(t("DQN mission successful (route verified).",
                         "DQN మిషన్ విజయవంతం (మార్గం ధృవీకరించబడింది)."))
        else:
            st.error(t("DQN route failed: goal not reached, or route is invalid.",
                       "DQN మార్గం విఫలం: గమ్యం చేరలేదు లేదా మార్గం చెల్లదు."))
        cols = st.columns(4)
        cols[0].metric(t("Steps", "స్టెప్స్"), max(len(dqn["path"]) - 1, 0))
        cols[1].metric(t("Distance", "దూరం"), f"{path_length(dqn['path']):.1f}")
        cols[2].metric(t("Reward", "రివార్డ్"), dqn["reward"])
        cols[3].metric(t("Response time", "స్పందన సమయం"), f"{dqn['ms']:.0f} ms")
    if results and not results["A*"]["path"]:
        st.warning(t("No 4-direction route exists with these obstacles.",
                     "ఈ అడ్డంకులతో 4-దిశల మార్గం లేదు."))

    view = st.radio(t("Show explored cells", "పరిశీలించిన సెల్స్ చూపు"),
                    ["—", "A*", "BFS"], horizontal=True)
    draw_grid(start, goal,
              routes={k: v["path"] for k, v in results.items()},
              explored=results.get(view, {}).get("seen"))

    if results:
        st.subheader(t("Algorithm comparison", "అల్గారిథమ్‌ల పోలిక"))
        st.dataframe([{
            "Algorithm": name,
            "Valid route": "✅" if is_valid(r["path"], start, goal, blocked) else "❌",
            "Steps": max(len(r["path"]) - 1, 0),
            "Distance": round(path_length(r["path"]), 1),
            "Explored cells": str(len(r["seen"])) if "seen" in r else "N/A",
            "Time (ms)": round(r["ms"], 1),
        } for name, r in results.items()], hide_index=True)
        st.caption(t("DQN time includes network delay, so do not compare it directly.",
                     "DQN సమయంలో నెట్‌వర్క్ ఆలస్యం కలిసి ఉంది; నేరుగా పోల్చవద్దు."))

else:
    st.subheader(t("About the research", "పరిశోధన గురించి"))
    st.write(t("This project uses a Deep Q-Network (DQN) to plan a UAV route on a grid "
               "and compares it with the A* and BFS classical planners.",
               "ఈ ప్రాజెక్ట్ గ్రిడ్‌పై UAV మార్గాన్ని రూపొందించడానికి Deep Q-Network (DQN) "
               "వాడుతుంది, దాన్ని A*, BFS పద్ధతులతో పోలుస్తుంది."))
    left, right = st.columns(2)
    left.markdown(t(
        "#### Objectives\n- Intelligent path planning\n- Obstacle-aware navigation\n"
        "- Reward-based learning\n- Route quality comparison",
        "#### లక్ష్యాలు\n- తెలివైన మార్గ ప్రణాళిక\n- అడ్డంకులను తప్పించే నావిగేషన్\n"
        "- రివార్డ్ ఆధారిత లెర్నింగ్\n- మార్గాల నాణ్యత పోలిక"))
    right.markdown("#### Technology stack\n- Python\n- PyTorch (DQN)\n- Streamlit\n- Flask API")
