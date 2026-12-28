import json
import os
import random
import time
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim

# ==============================================================================
# 1. CONFIGURATION & BILINGUAL TRANSLATIONS (ENGLISH / TELUGU)
# ==============================================================================
st.set_page_config(
    page_title="AeroNav DQN — Faculty Review Console",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACTIONS = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
ACTION_DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

TRANSLATIONS = {
    "English": {
        "title": "UAV Path Planning Using DQN — Research Control Dashboard",
        "subtitle": "Educational Deep Reinforcement Learning Simulation Platform (Faculty Review)",
        "nav_dashboard": "Executive Dashboard",
        "nav_simulator": "Environment Simulator",
        "nav_planner": "DQN Path Planner",
        "nav_training": "Training Center",
        "nav_analytics": "Performance Analytics",
        "nav_scenarios": "Scenario & Baseline Comparison",
        "lang": "Language / భాష",
        "total_missions": "Total Missions",
        "success_missions": "Successful Missions",
        "failed_missions": "Failed Missions",
        "avg_reward": "Average Reward",
        "epsilon": "Epsilon",
        "episode": "Current Episode",
        "model_status": "Model Status",
        "env_status": "Environment Status",
        "objective": "Project Overview & Scope",
        "objective_text": (
            "Problem: Autonomous 2D grid navigation around static, restricted, and dynamic hazards. "
            "Approach: PyTorch Deep Q-Network (DQN) with experience replay and a target network. "
            "Limits: Educational discrete-grid simulation only; no wind physics, battery drain, or real flight control."
        ),
        "ready": "Loaded / Trained",
        "untrained": "Untrained / Initialized",
        "start_nav": "Start Navigation",
        "step_nav": "Step Navigation",
        "pause": "Pause",
        "resume": "Resume",
        "reset": "Reset",
        "run_sim": "Run Full Simulation",
        "start_train": "Start Training",
        "stop_train": "Stop Training",
        "save_model": "Save Checkpoint",
        "load_model": "Load Checkpoint",
        "presentation_mode": "Presentation Mode",
        "how_to_read": "How to read this dashboard",
    },
    "Telugu": {
        "title": "DQN ఆధారిత UAV పాత్ ప్లానింగ్ — రీసెర్చ్ డాష్‌బోర్డ్",
        "subtitle": "విద్యాపరమైన డీప్ రీఇన్‌ఫోర్స్‌మెంట్ లెర్నింగ్ సిమ్యులేషన్ (ఫ్యాకల్టీ రివ్యూ)",
        "nav_dashboard": "ఎగ్జిక్యూటివ్ డాష్‌బోర్డ్",
        "nav_simulator": "ఎన్విరాన్‌మెంట్ సిమ్యులేటర్",
        "nav_planner": "DQN పాత్ ప్లానర్",
        "nav_training": "ట్రైనింగ్ సెంటర్",
        "nav_analytics": "పెర్ఫార్మెన్స్ అనలిటిక్స్",
        "nav_scenarios": "సెనారియో & బేస్‌లైన్ పోలిక",
        "lang": "భాష / Language",
        "total_missions": "మొత్తం మిషన్లు",
        "success_missions": "విజయవంతమైన మిషన్లు",
        "failed_missions": "విఫలమైన మిషన్లు",
        "avg_reward": "సగటు రివార్డ్",
        "epsilon": "ఎప్సిలాన్ (Epsilon)",
        "episode": "ప్రస్తుత ఎపిసోడ్",
        "model_status": "మోడల్ స్థితి",
        "env_status": "ఎన్విరాన్‌మెంట్ స్థితి",
        "objective": "ప్రాజెక్ట్ పరిచయం & పరిమితులు",
        "objective_text": (
            "సమస్య: అడ్డంకులు, నియంత్రిత జోన్‌ల మధ్య 2D గ్రిడ్ నావిగేషన్. "
            "విధానం: Experience Replay, Target Networkతో PyTorch DQN. "
            "పరిమితులు: విద్యాపరమైన సిమ్యులేషన్ మాత్రమే; రియల్ ఎయిర్‌క్రాఫ్ట్ లేదా ఫ్లైట్ కంట్రోల్ లేదు."
        ),
        "ready": "లోడ్ అయింది / ట్రైన్డ్",
        "untrained": "ట్రైనింగ్ కాలేదు",
        "start_nav": "నావిగేషన్ ప్రారంభించు",
        "step_nav": "ఒక్కో అడుగు వేయి",
        "pause": "పాజ్",
        "resume": "రెజ్యూమ్",
        "reset": "రీసెట్",
        "run_sim": "పూర్తి సిమ్యులేషన్ రన్ చేయి",
        "start_train": "ట్రైనింగ్ ప్రారంభించు",
        "stop_train": "ట్రైనింగ్ ఆపు",
        "save_model": "చెక్‌పాయింట్ సేవ్ చేయి",
        "load_model": "చెక్‌పాయింట్ లోడ్ చేయి",
        "presentation_mode": "ప్రెజెంటేషన్ మోడ్",
        "how_to_read": "ఈ డాష్‌బోర్డ్‌ను ఎలా చదవాలి",
    },
}

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1320;
        color: #e6eef8;
        font-family: Inter, system-ui, -apple-system, sans-serif;
    }
    .aero-header {
        background-color: #101c2e;
        border: 1px solid #233856;
        border-radius: 10px;
        padding: 14px 20px;
        margin-bottom: 14px;
    }
    .kpi-card {
        background-color: #111f33;
        border: 1px solid #223652;
        border-radius: 8px;
        padding: 12px 14px;
        transition: border-color 0.15s ease;
    }
    .kpi-card:hover {
        border-color: #38bdf8;
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #9fb3c8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #f0f7ff;
        margin-top: 3px;
        font-variant-numeric: tabular-nums;
    }
    .guide-box {
        background-color: #0f1b2d;
        border-left: 3px solid #38bdf8;
        border-radius: 6px;
        padding: 10px 14px;
        color: #cbd5e1;
        font-size: 0.9rem;
    }
    .stButton > button {
        border-radius: 7px;
        border: 1px solid #2b4568;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover:not(:disabled) {
        border-color: #38bdf8;
    }
    .stButton > button:focus-visible {
        outline: 2px solid #38bdf8;
        outline-offset: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. BACKEND: REPLAY MEMORY, UAV ENVIRONMENT, DQN NETWORK & AGENT
# ==============================================================================
class ReplayMemory:
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class UAVEnvironment:
    def __init__(
        self,
        rows: int = 10,
        cols: int = 10,
        start=(0, 0),
        goal=(9, 9),
        obstacles=None,
        restricted=None,
        dynamic_obstacles=None,
    ):
        self.rows = rows
        self.cols = cols
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.obstacles = set(obstacles or [])
        self.restricted = set(restricted or [])
        self.dynamic_obstacles = list(dynamic_obstacles or [])
        self.reset()

    def reset(self):
        self.uav_pos = self.start
        self.visited = {self.start}
        self.explored = set()
        self.steps = 0
        self.max_steps = self.rows * self.cols * 3
        return self.get_state()

    def get_state(self) -> np.ndarray:
        r, c = self.uav_pos
        gr, gc = self.goal
        nr = (gr - r) / max(1, self.rows - 1)
        nc = (gc - c) / max(1, self.cols - 1)
        sensors = []
        for dr, dc in ACTION_DELTAS.values():
            rr, cc = r + dr, c + dc
            if rr < 0 or rr >= self.rows or cc < 0 or cc >= self.cols:
                sensors.append(1.0)
            elif (rr, cc) in self.obstacles or (rr, cc) in self.dynamic_obstacles:
                sensors.append(1.0)
            elif (rr, cc) in self.restricted:
                sensors.append(0.5)
            else:
                sensors.append(0.0)
        return np.array(
            [r / max(1, self.rows - 1), c / max(1, self.cols - 1), nr, nc, *sensors],
            dtype=np.float32,
        )

    def move_dynamic_obstacles(self):
        if not self.dynamic_obstacles:
            return
        updated = []
        for r, c in self.dynamic_obstacles:
            candidates = []
            for dr, dc in ACTION_DELTAS.values():
                rr, cc = r + dr, c + dc
                if (
                    0 <= rr < self.rows
                    and 0 <= cc < self.cols
                    and (rr, cc) not in self.obstacles
                    and (rr, cc) != self.start
                    and (rr, cc) != self.goal
                ):
                    candidates.append((rr, cc))
            updated.append(random.choice(candidates) if candidates else (r, c))
        self.dynamic_obstacles = updated

    def step(self, action: int):
        self.steps += 1
        prev_dist = abs(self.goal[0] - self.uav_pos[0]) + abs(self.goal[1] - self.uav_pos[1])

        for dr, dc in ACTION_DELTAS.values():
            er, ec = self.uav_pos[0] + dr, self.uav_pos[1] + dc
            if 0 <= er < self.rows and 0 <= ec < self.cols:
                self.explored.add((er, ec))

        dr, dc = ACTION_DELTAS[action]
        nr, nc = self.uav_pos[0] + dr, self.uav_pos[1] + dc

        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            return self.get_state(), -15.0, True, "boundary_collision"

        next_pos = (nr, nc)
        if next_pos in self.obstacles:
            return self.get_state(), -25.0, True, "obstacle_collision"

        self.move_dynamic_obstacles()
        if next_pos in self.dynamic_obstacles:
            return self.get_state(), -30.0, True, "dynamic_collision"

        self.uav_pos = next_pos
        self.visited.add(next_pos)

        if next_pos == self.goal:
            return self.get_state(), 100.0, True, "goal_reached"

        reward = -1.0
        status = "moving"
        if next_pos in self.restricted:
            reward -= 8.0
            status = "restricted_zone"

        new_dist = abs(self.goal[0] - nr) + abs(self.goal[1] - nc)
        reward += 1.5 if new_dist < prev_dist else -1.0

        if self.steps >= self.max_steps:
            return self.get_state(), -20.0, True, "max_steps"

        return self.get_state(), reward, False, status


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 8, action_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 4,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.05,
        memory_capacity: int = 10000,
        batch_size: int = 64,
        target_sync_freq: int = 10,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_sync_freq = target_sync_freq
        self.train_steps = 0
        self.is_trained = False

        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.memory = ReplayMemory(memory_capacity)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy_net(t).cpu().numpy()[0]

    def select_action(self, state: np.ndarray, greedy: bool = False):
        q_vals = self.get_q_values(state)
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.action_dim), "Exploration", q_vals
        return int(np.argmax(q_vals)), "Exploitation", q_vals

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        s = torch.tensor(states, device=self.device)
        a = torch.tensor(actions, device=self.device).unsqueeze(1)
        r = torch.tensor(rewards, device=self.device).unsqueeze(1)
        ns = torch.tensor(next_states, device=self.device)
        d = torch.tensor(dones, device=self.device).unsqueeze(1)

        q_curr = self.policy_net(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target_net(ns).max(1, keepdim=True)[0]
            q_target = r + self.gamma * q_next * (1.0 - d)

        loss = self.criterion(q_curr, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.train_steps += 1
        if self.train_steps % self.target_sync_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        torch.save(
            {
                "policy_state": self.policy_net.state_dict(),
                "target_state": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "train_steps": self.train_steps,
                "is_trained": self.is_trained,
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(ckpt["policy_state"])
        self.target_net.load_state_dict(ckpt["target_state"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_min)
        self.train_steps = ckpt.get("train_steps", 0)
        self.is_trained = ckpt.get("is_trained", True)


def run_manhattan_baseline(env: UAVEnvironment):
    """Measured deterministic baseline on the exact same grid/units (no fabricated numbers)."""
    r, c = env.start
    gr, gc = env.goal
    steps = 0
    reward = 0.0
    visited = {(r, c)}
    max_steps = env.max_steps
    while (r, c) != (gr, gc) and steps < max_steps:
        steps += 1
        candidates = []
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < env.rows and 0 <= nc < env.cols and (nr, nc) not in env.obstacles:
                dist = abs(gr - nr) + abs(gc - nc)
                penalty = 8.0 if (nr, nc) in env.restricted else 0.0
                candidates.append((dist + penalty, nr, nc))
        if not candidates:
            break
        candidates.sort(key=lambda x: x[0])
        _, nr, nc = candidates[0]
        if (nr, nc) in env.dynamic_obstacles:
            reward -= 30.0
            return {"method": "Greedy Heuristic Baseline", "success": 0.0, "reward": reward, "steps": steps, "source": "Measured"}
        r, c = nr, nc
        visited.add((r, c))
        reward += -1.0 + (-8.0 if (r, c) in env.restricted else 0.0)
    success = 1.0 if (r, c) == (gr, gc) else 0.0
    if success:
        reward += 100.0
    return {"method": "Greedy Heuristic Baseline", "success": success * 100.0, "reward": reward, "steps": steps, "source": "Measured"}


# ==============================================================================
# 3. SESSION STATE & HELPERS
# ==============================================================================
def init_state():
    defaults = {
        "lang": "English",
        "presentation_mode": False,
        "env": UAVEnvironment(
            rows=10,
            cols=10,
            start=(0, 0),
            goal=(9, 9),
            obstacles={(2, 2), (2, 3), (5, 5), (6, 5), (7, 2)},
            restricted={(4, 4), (4, 5), (7, 7)},
            dynamic_obstacles=[(3, 7)],
        ),
        "agent": DQNAgent(),
        "training_history": [],
        "mission_history": [],
        "nav_paused": False,
        "nav_route": [(0, 0)],
        "nav_log": [],
        "last_decision": None,
        "scenario_results": [],
        "baseline_results": [],
        "training_stop": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()
T = TRANSLATIONS[st.session_state.lang]


def render_grid_chart(env: UAVEnvironment, route=None, title="UAV Airspace Grid", height=440):
    route = route or []
    z = np.zeros((env.rows, env.cols), dtype=float)
    for r, c in env.explored:
        z[r, c] = 1.0
    for r, c in env.visited:
        z[r, c] = 2.0
    for r, c in env.restricted:
        z[r, c] = 3.0
    for r, c in env.obstacles:
        z[r, c] = 4.0
    for r, c in env.dynamic_obstacles:
        z[r, c] = 5.0

    colorscale = [
        [0.00, "#0f172a"],
        [0.20, "#1e3a5f"],
        [0.40, "#0284c7"],
        [0.60, "#ca8a04"],
        [0.80, "#334155"],
        [1.00, "#ea580c"],
    ]

    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=z, colorscale=colorscale, zmin=0, zmax=5, showscale=False, xgap=2, ygap=2))
    if len(route) > 1:
        fig.add_trace(
            go.Scatter(
                x=[c for _, c in route],
                y=[r for r, _ in route],
                mode="lines+markers",
                line=dict(color="#38bdf8", width=3),
                marker=dict(size=6, color="#38bdf8"),
                name="Route",
            )
        )
    fig.add_trace(go.Scatter(x=[env.start[1]], y=[env.start[0]], mode="markers", marker=dict(size=13, color="#22c55e", symbol="diamond"), name="Start"))
    fig.add_trace(go.Scatter(x=[env.goal[1]], y=[env.goal[0]], mode="markers", marker=dict(size=15, color="#ef4444", symbol="star"), name="Destination"))
    fig.add_trace(go.Scatter(x=[env.uav_pos[1]], y=[env.uav_pos[0]], mode="markers", marker=dict(size=16, color="#f8fafc", symbol="triangle-up"), name="UAV"))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed", dtick=1),
        xaxis=dict(dtick=1),
        height=height,
        margin=dict(l=16, r=16, t=42, b=16),
    )
    return fig


def kpi_row(items):
    cols = st.columns(len(items))
    for col, (label, val) in zip(cols, items):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',
            unsafe_allow_html=True,
        )


def render_guide_and_summary(missions):
    with st.expander(T["how_to_read"], expanded=False):
        st.markdown(
            """
            <div class="guide-box">
            1. <b>KPI Strip</b>: Shows live counts from recorded simulation runs (0 until executed).<br>
            2. <b>Airspace Grid</b>: Green diamond = Start, Red star = Goal, Slate = Static Obstacle, Amber = Restricted Zone, Cyan line = Route.<br>
            3. <b>Presentation Mode</b>: Toggle in the sidebar to hide editing controls and enlarge charts for faculty review.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.subheader("Results Summary")
    if not missions:
        st.info("Empty state: No simulation results recorded yet. Run a mission in **DQN Path Planner** or train in **Training Center**.")
        return
    df_m = pd.DataFrame(missions)
    success_rate = (df_m["status"] == "goal_reached").mean() * 100.0
    kpi_row([
        ("Recorded Runs", len(df_m)),
        ("Goal Reached (%)", f"{success_rate:.1f}%"),
        ("Mean Steps", f"{df_m['steps'].mean():.1f}"),
        ("Mean Reward", f"{df_m['reward'].mean():.2f}"),
    ])
    st.download_button(
        "Export Summary CSV",
        df_m.to_csv(index=False).encode("utf-8"),
        "uav_results_summary.csv",
        "text/csv",
    )


# ==============================================================================
# 4. TOP BAR & SIDEBAR NAVIGATION
# ==============================================================================
top_l, top_r = st.columns([5.2, 1.4])
with top_l:
    st.markdown(
        f'<div class="aero-header"><h3 style="margin:0;color:#f8fafc;">🛸 {T["title"]}</h3>'
        f'<div style="color:#9fb3c8;font-size:0.9rem;margin-top:3px;">{T["subtitle"]}</div></div>',
        unsafe_allow_html=True,
    )
with top_r:
    lang_choice = st.selectbox(T["lang"], ["English", "Telugu"], index=0 if st.session_state.lang == "English" else 1)
    if lang_choice != st.session_state.lang:
        st.session_state.lang = lang_choice
        st.rerun()

st.session_state.presentation_mode = st.sidebar.toggle(T["presentation_mode"], value=st.session_state.presentation_mode)
pres_mode = st.session_state.presentation_mode

page = st.sidebar.radio(
    "Navigation",
    [
        T["nav_dashboard"],
        T["nav_simulator"],
        T["nav_planner"],
        T["nav_training"],
        T["nav_analytics"],
        T["nav_scenarios"],
    ],
)

agent: DQNAgent = st.session_state.agent
env: UAVEnvironment = st.session_state.env

st.sidebar.markdown("---")
st.sidebar.caption(f"Device: `{agent.device}` | Buffer: `{len(agent.memory)}`")
st.sidebar.caption(f"Model: `{T['ready'] if agent.is_trained else T['untrained']}`")

# ==============================================================================
# MODULE 1: EXECUTIVE DASHBOARD
# ==============================================================================
if page == T["nav_dashboard"]:
    missions = st.session_state.mission_history
    total_m = len(missions)
    success_m = sum(1 for m in missions if m["status"] == "goal_reached")
    failed_m = total_m - success_m
    avg_rew = float(np.mean([m["reward"] for m in missions])) if missions else 0.0
    curr_ep = len(st.session_state.training_history)

    kpi_row([
        (T["total_missions"], total_m),
        (T["success_missions"], success_m),
        (T["failed_missions"], failed_m),
        (T["avg_reward"], f"{avg_rew:.2f}"),
        (T["epsilon"], f"{agent.epsilon:.3f}"),
        (T["episode"], curr_ep),
    ])

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([2.1, 1])
    with c1:
        st.subheader(T["objective"])
        st.write(T["objective_text"])
    with c2:
        st.subheader("System Status")
        st.write(f"**{T['model_status']}:** {T['ready'] if agent.is_trained else T['untrained']}")
        st.write(f"**{T['env_status']}:** {env.rows}x{env.cols} | Obs: {len(env.obstacles)} | Restricted: {len(env.restricted)}")
        st.write(f"**Dynamic Threats:** {len(env.dynamic_obstacles)}")

    render_guide_and_summary(missions)

    if st.session_state.training_history:
        df_t = pd.DataFrame(st.session_state.training_history)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_t["episode"], y=df_t["reward"], mode="lines", name="Episode Reward"))
        fig.add_trace(go.Scatter(x=df_t["episode"], y=df_t["avg_reward"], mode="lines", name="Average Reward"))
        fig.update_layout(template="plotly_dark", height=320 if pres_mode else 280, title="Measured Training Reward Progress")
        st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# MODULE 2: UAV ENVIRONMENT SIMULATOR
# ==============================================================================
elif page == T["nav_simulator"]:
    if pres_mode:
        st.info("Presentation Mode is active: editing controls are hidden. Toggle it off in the sidebar to edit the grid.")
        st.plotly_chart(render_grid_chart(env, st.session_state.nav_route, "UAV Airspace Grid", height=540), use_container_width=True)
    else:
        col_ctrl, col_map = st.columns([1.1, 2.2])
        with col_ctrl:
            st.subheader("Grid & Airspace Editor")
            rows = st.number_input("Rows", 5, 20, env.rows)
            cols = st.number_input("Columns", 5, 20, env.cols)
            sr = st.number_input("Start Row", 0, rows - 1, min(env.start[0], rows - 1))
            sc = st.number_input("Start Col", 0, cols - 1, min(env.start[1], cols - 1))
            gr = st.number_input("Goal Row", 0, rows - 1, min(env.goal[0], rows - 1))
            gc = st.number_input("Goal Col", 0, cols - 1, min(env.goal[1], cols - 1))

            mode = st.selectbox("Edit Mode", ["Add Obstacle", "Remove Obstacle", "Add Restricted Zone", "Add Dynamic UAV"])
            er = st.number_input("Cell Row", 0, rows - 1, 3)
            ec = st.number_input("Cell Col", 0, cols - 1, 3)

            b1, b2 = st.columns(2)
            if b1.button("Apply Cell", use_container_width=True):
                cell = (int(er), int(ec))
                if mode == "Add Obstacle":
                    env.obstacles.add(cell)
                elif mode == "Remove Obstacle":
                    env.obstacles.discard(cell)
                    env.restricted.discard(cell)
                elif mode == "Add Restricted Zone":
                    env.restricted.add(cell)
                elif mode == "Add Dynamic UAV":
                    env.dynamic_obstacles.append(cell)
                st.rerun()
            if b2.button(T["reset"], use_container_width=True):
                new_env = UAVEnvironment(int(rows), int(cols), (int(sr), int(sc)), (int(gr), int(gc)), env.obstacles, env.restricted, env.dynamic_obstacles)
                st.session_state.env = new_env
                st.session_state.nav_route = [new_env.start]
                st.rerun()

            if st.button("Clear Obstacles", use_container_width=True):
                env.obstacles.clear()
                env.restricted.clear()
                env.dynamic_obstacles.clear()
                env.reset()
                st.rerun()

            cfg_json = json.dumps({
                "rows": env.rows, "cols": env.cols,
                "start": list(env.start), "goal": list(env.goal),
                "obstacles": [list(x) for x in env.obstacles],
                "restricted": [list(x) for x in env.restricted],
            }, indent=2)
            st.download_button("Export Config JSON", cfg_json, "uav_env_config.json", "application/json")

        with col_map:
            st.write(f"**UAV:** `{env.uav_pos}` | **Destination:** `{env.goal}` | **Steps:** `{env.steps}`")
            st.plotly_chart(render_grid_chart(env, st.session_state.nav_route, "Interactive UAV Airspace"), use_container_width=True)

# ==============================================================================
# MODULE 3 & 4: DQN PATH PLANNER & LIVE NAVIGATION
# ==============================================================================
elif page == T["nav_planner"]:
    if not agent.is_trained:
        st.warning("Model is untrained. Q-values reflect initialized weights until trained or loaded.")

    if not pres_mode:
        c1, c2, c3, c4, c5 = st.columns(5)
        step_clicked = c1.button(T["step_nav"], use_container_width=True)
        run_clicked = c2.button(T["run_sim"], use_container_width=True)
        pause_clicked = c3.button(T["pause"], use_container_width=True)
        resume_clicked = c4.button(T["resume"], use_container_width=True)
        reset_clicked = c5.button(T["reset"], use_container_width=True)
        speed = st.slider("Step Delay (sec)", 0.02, 0.50, 0.12)
        greedy_mode = st.checkbox("Greedy Policy (Argmax Q)", value=True)
    else:
        step_clicked = run_clicked = pause_clicked = resume_clicked = reset_clicked = False
        speed, greedy_mode = 0.12, True

    if reset_clicked:
        env.reset()
        st.session_state.nav_route = [env.uav_pos]
        st.session_state.nav_log = []
        st.session_state.nav_paused = False
        st.rerun()
    if pause_clicked:
        st.session_state.nav_paused = True
    if resume_clicked:
        st.session_state.nav_paused = False

    def execute_one_step():
        state = env.get_state()
        action, mode_lbl, q_vals = agent.select_action(state, greedy=greedy_mode)
        _, reward, done, status = env.step(action)
        st.session_state.nav_route.append(env.uav_pos)
        entry = {
            "step": env.steps,
            "pos": env.uav_pos,
            "action": ACTIONS[action],
            "mode": mode_lbl,
            "reward": reward,
            "status": status,
            "q_values": q_vals.tolist(),
        }
        st.session_state.nav_log.append(entry)
        st.session_state.last_decision = entry
        if done:
            total_r = sum(x["reward"] for x in st.session_state.nav_log)
            st.session_state.mission_history.append({
                "steps": env.steps,
                "distance": len(st.session_state.nav_route) - 1,
                "reward": total_r,
                "status": status,
            })
        return done

    map_col, info_col = st.columns([2.2, 1] if not pres_mode else [3, 1])
    chart_slot = map_col.empty()

    if step_clicked and not st.session_state.nav_paused:
        execute_one_step()
    if run_clicked:
        env.reset()
        st.session_state.nav_route = [env.uav_pos]
        st.session_state.nav_log = []
        for _ in range(env.max_steps):
            done = execute_one_step()
            chart_slot.plotly_chart(render_grid_chart(env, st.session_state.nav_route, "Live DQN Navigation", height=520 if pres_mode else 440), use_container_width=True)
            time.sleep(speed)
            if done:
                break

    chart_slot.plotly_chart(render_grid_chart(env, st.session_state.nav_route, "Live DQN Navigation", height=520 if pres_mode else 440), use_container_width=True)

    with info_col:
        st.subheader("DQN Decision Inspector")
        dec = st.session_state.last_decision
        if dec:
            st.write(f"**Pos:** `{dec['pos']}` → **{dec['action']}** ({dec['mode']})")
            st.write(f"**Reward:** `{dec['reward']:.2f}` | **Status:** `{dec['status']}`")
            fig_q = go.Figure(go.Bar(x=[ACTIONS[i] for i in range(4)], y=dec["q_values"]))
            fig_q.update_layout(template="plotly_dark", height=240, margin=dict(l=10, r=10, t=24, b=10))
            st.plotly_chart(fig_q, use_container_width=True)
        else:
            st.caption("No step executed yet.")

# ==============================================================================
# MODULE 5: DQN MODEL TRAINING CENTER
# ==============================================================================
elif page == T["nav_training"]:
    if not pres_mode:
        p1, p2, p3, p4 = st.columns(4)
        episodes = p1.number_input("Episodes", 10, 2000, 150)
        batch_size = p2.number_input("Batch Size", 16, 256, 64)
        lr = p3.number_input("Learning Rate", 1e-5, 1e-2, 1e-3, format="%.5f")
        gamma = p4.slider("Discount Factor (γ)", 0.80, 0.999, 0.99)

        c_start, c_stop, c_save, c_load = st.columns(4)
        start_tr = c_start.button(T["start_train"], use_container_width=True)
        stop_tr = c_stop.button(T["stop_train"], use_container_width=True)
        ckpt_path = os.path.join(MODELS_DIR, "dqn_uav_checkpoint.pt")
        if c_save.button(T["save_model"], use_container_width=True):
            agent.save(ckpt_path)
            st.success(f"Saved checkpoint to `{ckpt_path}`")
        if c_load.button(T["load_model"], use_container_width=True):
            if os.path.exists(ckpt_path):
                agent.load(ckpt_path)
                st.success(f"Loaded checkpoint from `{ckpt_path}`")
            else:
                st.error("Checkpoint file not found.")
        if stop_tr:
            st.session_state.training_stop = True

        if start_tr:
            st.session_state.training_stop = False
            agent.batch_size = int(batch_size)
            for g in agent.optimizer.param_groups:
                g["lr"] = float(lr)
            agent.gamma = float(gamma)
            prog = st.progress(0)
            status_txt = st.empty()
            wins = 0
            for ep in range(1, int(episodes) + 1):
                if st.session_state.get("training_stop"):
                    break
                state = env.reset()
                ep_reward = 0.0
                losses = []
                done = False
                while not done:
                    action, _, _ = agent.select_action(state, greedy=False)
                    next_state, reward, done, info = env.step(action)
                    agent.memory.push(state, action, reward, next_state, done)
                    loss = agent.optimize()
                    if loss is not None:
                        losses.append(loss)
                    ep_reward += reward
                    state = next_state
                    if info == "goal_reached":
                        wins += 1
                agent.decay_epsilon()
                agent.is_trained = True
                hist = st.session_state.training_history
                hist.append({
                    "episode": len(hist) + 1,
                    "reward": ep_reward,
                    "avg_reward": float(np.mean([x["reward"] for x in hist[-20:]] + [ep_reward])),
                    "epsilon": agent.epsilon,
                    "loss": float(np.mean(losses)) if losses else 0.0,
                    "success_rate": (wins / ep) * 100.0,
                })
                prog.progress(ep / int(episodes))
                status_txt.write(f"Episode {ep}/{episodes} | Reward: {ep_reward:.2f} | Epsilon: {agent.epsilon:.3f}")

    if st.session_state.training_history:
        df = pd.DataFrame(st.session_state.training_history)
        g1, g2 = st.columns(2)
        for col, metric, title in [(g1, "reward", "1. Episode vs Reward"), (g2, "avg_reward", "2. Episode vs Avg Reward")]:
            fig = go.Figure(go.Scatter(x=df["episode"], y=df[metric], mode="lines"))
            fig.update_layout(template="plotly_dark", title=title, height=270)
            col.plotly_chart(fig, use_container_width=True)
        g3, g4, g5 = st.columns(3)
        for col, metric, title in [(g3, "epsilon", "3. Epsilon"), (g4, "loss", "4. Loss"), (g5, "success_rate", "5. Success Rate (%)")]:
            fig = go.Figure(go.Scatter(x=df["episode"], y=df[metric], mode="lines"))
            fig.update_layout(template="plotly_dark", title=title, height=250)
            col.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No training curves recorded yet.")

# ==============================================================================
# MODULE 6: PERFORMANCE ANALYTICS
# ==============================================================================
elif page == T["nav_analytics"]:
    render_guide_and_summary(st.session_state.mission_history)
    if st.session_state.mission_history:
        df_m = pd.DataFrame(st.session_state.mission_history)
        st.dataframe(df_m, use_container_width=True)
        st.download_button("Download Analytics CSV", df_m.to_csv(index=False).encode("utf-8"), "uav_mission_analytics.csv", "text/csv")

# ==============================================================================
# MODULE 7: SCENARIO & BASELINE COMPARISON
# ==============================================================================
elif page == T["nav_scenarios"]:
    scenarios = {
        "Empty": (set(), set(), []),
        "Low Density": ({(2, 2), (6, 6)}, set(), []),
        "Medium Density": ({(2, 2), (2, 3), (5, 5), (6, 5), (7, 2)}, {(4, 4)}, []),
        "High Density": ({(1, 2), (2, 2), (3, 2), (5, 5), (5, 6), (6, 6), (7, 4), (8, 4)}, {(4, 7)}, []),
        "Restricted Zones": ({(3, 3)}, {(2, 4), (3, 4), (4, 4), (5, 4), (6, 4)}, []),
        "Dynamic Threats": ({(4, 4)}, {(6, 6)}, [(3, 7), (7, 3)]),
    }
    if not pres_mode:
        selected = st.multiselect("Select Scenarios", list(scenarios.keys()), default=["Empty", "Medium Density", "Restricted Zones"])
        trials = st.slider("Trials per Scenario", 1, 10, 3)
        if st.button("Run DQN & Baseline Benchmark"):
            rows_out, base_out = [], []
            for name in selected:
                obs, res, dyn = scenarios[name]
                rewards, steps_list, succ, b_rewards, b_steps, b_succ = [], [], [], [], [], []
                for _ in range(trials):
                    s_env = UAVEnvironment(10, 10, (0, 0), (9, 9), obs, res, dyn)
                    state = s_env.reset()
                    tot_r, done, info = 0.0, False, ""
                    while not done:
                        act, _, _ = agent.select_action(state, greedy=True)
                        state, r, done, info = s_env.step(act)
                        tot_r += r
                    rewards.append(tot_r)
                    steps_list.append(s_env.steps)
                    succ.append(100.0 if info == "goal_reached" else 0.0)

                    b_env = UAVEnvironment(10, 10, (0, 0), (9, 9), obs, res, dyn)
                    b_res = run_manhattan_baseline(b_env)
                    b_rewards.append(b_res["reward"])
                    b_steps.append(b_res["steps"])
                    b_succ.append(b_res["success"])

                rows_out.append({"Scenario": name, "Method": "DQN (Measured)", "Success (%)": np.mean(succ), "Avg Reward": np.mean(rewards), "Avg Steps": np.mean(steps_list)})
                base_out.append({"Scenario": name, "Method": "Greedy Heuristic Baseline (Measured)", "Success (%)": np.mean(b_succ), "Avg Reward": np.mean(b_rewards), "Avg Steps": np.mean(b_steps)})
            st.session_state.scenario_results = rows_out
            st.session_state.baseline_results = base_out

    combined = st.session_state.scenario_results + st.session_state.baseline_results
    if combined:
        df_c = pd.DataFrame(combined)
        st.dataframe(df_c, use_container_width=True)
        c1, c2 = st.columns(2)
        for col, metric in [(c1, "Success (%)"), (c2, "Avg Reward")]:
            fig = go.Figure()
            for method, grp in df_c.groupby("Method"):
                fig.add_trace(go.Bar(x=grp["Scenario"], y=grp[metric], name=method))
            fig.update_layout(barmode="group", template="plotly_dark", title=f"{metric} Comparison (Same Scale)", height=340)
            col.plotly_chart(fig, use_container_width=True)
        st.download_button("Export Comparison CSV", df_c.to_csv(index=False).encode("utf-8"), "uav_baseline_comparison.csv", "text/csv")
    else:
        st.info("Empty state: Run a benchmark to compare DQN against the deterministic Greedy Heuristic baseline.")
