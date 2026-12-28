import os
import random
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim

# =========================================================
# AERONAV | SIMULATION-ONLY DQN UAV RESEARCH PLATFORM
# =========================================================

st.set_page_config(
    page_title="AeroNav | DQN Control Platform",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded"
)

torch.set_num_threads(1)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#07111f,#0b192b 55%,#07111f);
    color: #e5edf8;
}
[data-testid="stSidebar"] {
    background: #0b1727;
    border-right: 1px solid #1e3a55;
}
h1,h2,h3 {color:#e5f3ff !important;}
p,label {color:#c5d4e5;}
[data-testid="stMetric"] {
    background:#11243a;
    border:1px solid #23445f;
    padding:16px;
    border-radius:12px;
}
.stButton button {
    background:#123a59;
    color:white;
    border:1px solid #2c739b;
    border-radius:8px;
    min-height:42px;
}
.stButton button:hover {
    background:#17618a;
    color:white;
}
div[data-testid="stTabs"] button {
    color:#b8d8ee;
}
</style>
""", unsafe_allow_html=True)

ACTIONS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1)
}

ACTION_NAMES = ["Up", "Down", "Left", "Right"]
MODEL_PATH = "aeronav_dqn_model.pth"

# =========================================================
# TRANSLATIONS
# =========================================================

TEXT = {
    "English": {
        "dashboard": "Executive Dashboard",
        "environment": "Environment Simulator",
        "planner": "DQN Path Planner",
        "tracking": "Live Mission Tracking",
        "training": "DQN Training Center",
        "analytics": "Performance Analytics",
        "scenarios": "Scenario Testing",
        "overview": "Mission Overview",
        "start": "Start Mission",
        "step": "Next Step",
        "reset": "Reset Mission",
        "train": "Train DQN Agent",
        "save": "Save Model",
        "load": "Load Model",
    },
    "Telugu (Roman)": {
        "dashboard": "Executive Dashboard",
        "environment": "Environment Simulator",
        "planner": "DQN Path Planner",
        "tracking": "Live Mission Tracking",
        "training": "DQN Training Center",
        "analytics": "Performance Analytics",
        "scenarios": "Scenario Testing",
        "overview": "Mission Overview",
        "start": "Mission Start",
        "step": "Next Step",
        "reset": "Mission Reset",
        "train": "DQN Training",
        "save": "Model Save",
        "load": "Model Load",
    }
}

# =========================================================
# DQN ENVIRONMENT
# =========================================================

class UAVEnvironment:

    def __init__(
        self,
        rows=10,
        cols=10,
        obstacles=None,
        restricted=None
    ):
        self.rows = rows
        self.cols = cols
        self.start = (0, 0)
        self.goal = (rows - 1, cols - 1)
        self.obstacles = set(obstacles or [])
        self.restricted = set(restricted or [])
        self.reset()

    def reset(self):
        self.position = self.start
        self.visited = {self.start}
        self.explored = set()
        self.route = [self.start]
        self.steps = 0
        self.reward_total = 0
        self.status = "Ready"
        return self.state()

    def state(self):
        r, c = self.position
        gr, gc = self.goal

        sensors = []

        for dr, dc in ACTIONS.values():
            nr, nc = r + dr, c + dc

            blocked = (
                nr < 0 or nr >= self.rows or
                nc < 0 or nc >= self.cols or
                (nr, nc) in self.obstacles
            )

            sensors.append(1.0 if blocked else 0.0)

        return np.array([
            r / max(1, self.rows - 1),
            c / max(1, self.cols - 1),
            (gr-r) / max(1, self.rows-1),
            (gc-c) / max(1, self.cols-1),
            *sensors
        ], dtype=np.float32)

    def step(self, action):
        r, c = self.position
        dr, dc = ACTIONS[action]
        nr, nc = r + dr, c + dc

        self.steps += 1

        if (
            nr < 0 or nr >= self.rows or
            nc < 0 or nc >= self.cols
        ):
            self.status = "Boundary reached"
            return self.state(), -10, True

        next_position = (nr, nc)
        self.explored.add(next_position)

        if next_position in self.obstacles:
            self.status = "Obstacle encountered"
            return self.state(), -20, True

        if next_position in self.visited:
            reward = -3
        else:
            reward = -1

        old_distance = (
            abs(self.goal[0]-r) + abs(self.goal[1]-c)
        )
        new_distance = (
            abs(self.goal[0]-nr) + abs(self.goal[1]-nc)
        )

        if new_distance < old_distance:
            reward += 2

        if next_position in self.restricted:
            reward -= 5

        self.position = next_position
        self.visited.add(next_position)
        self.route.append(next_position)
        self.reward_total += reward

        if self.position == self.goal:
            reward += 100
            self.reward_total += 100
            self.status = "Mission Successful"
            return self.state(), reward, True

        if self.steps >= self.rows * self.cols * 2:
            self.status = "Maximum steps reached"
            return self.state(), reward, True

        self.status = "In Progress"
        return self.state(), reward, False


# =========================================================
# DQN NETWORK AND AGENT
# =========================================================

class QNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(8, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        return self.network(x)


class DQNAgent:

    def __init__(self):
        self.device = torch.device("cpu")

        self.policy = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)

        self.target.load_state_dict(
            self.policy.state_dict()
        )

        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=0.001
        )

        self.memory = deque(maxlen=10000)
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.985
        self.batch_size = 64
        self.trained = False

    def choose_action(self, state, explore=False):
        if explore and random.random() < self.epsilon:
            return random.randrange(4)

        with torch.no_grad():
            x = torch.tensor(state).float().unsqueeze(0)
            return int(self.policy(x).argmax().item())

    def remember(self, *experience):
        self.memory.append(experience)

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(
            self.memory, self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states)).float()
        actions = torch.tensor(actions).long().unsqueeze(1)
        rewards = torch.tensor(rewards).float().unsqueeze(1)
        next_states = torch.tensor(np.array(next_states)).float()
        dones = torch.tensor(dones).float().unsqueeze(1)

        current = self.policy(states).gather(1, actions)

        with torch.no_grad():
            future = self.target(next_states).max(1)[0].unsqueeze(1)
            target = rewards + self.gamma * future * (1-dones)

        loss = nn.functional.mse_loss(current, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.item())

    def train_episode(self, env):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = self.choose_action(state, explore=True)

            next_state, reward, done = env.step(action)

            self.remember(
                state, action, reward, next_state, done
            )

            self.optimize()

            state = next_state
            total_reward += reward

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

        self.target.load_state_dict(
            self.policy.state_dict()
        )

        return total_reward, env.status

    def save(self):
        torch.save({
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "epsilon": self.epsilon,
            "trained": self.trained
        }, MODEL_PATH)

    def load(self):
        if not os.path.exists(MODEL_PATH):
            return False

        data = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )

        self.policy.load_state_dict(data["policy"])
        self.target.load_state_dict(data["target"])
        self.epsilon = data["epsilon"]
        self.trained = data["trained"]

        return True


# =========================================================
# SESSION INITIALIZATION
# =========================================================

def initialize():

    defaults = {
        "language": "English",
        "rows": 10,
        "cols": 10,
        "obstacles": {(2,2), (2,3), (4,5), (5,5), (7,3)},
        "restricted": {(3,4), (6,6)},
        "agent": DQNAgent(),
        "history": [],
        "missions": [],
        "trained": False
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "env" not in st.session_state:
        st.session_state.env = UAVEnvironment(
            st.session_state.rows,
            st.session_state.cols,
            st.session_state.obstacles,
            st.session_state.restricted
        )

    if "mission_done" not in st.session_state:
        st.session_state.mission_done = False


initialize()

agent = st.session_state.agent
env = st.session_state.env
T = TEXT[st.session_state.language]

# =========================================================
# HEADER
# =========================================================

left, right = st.columns([5, 1])

with left:
    st.markdown("""
    <h1>🛸 AERONAV</h1>
    <p>INTELLIGENT UAV NAVIGATION | DEEP REINFORCEMENT LEARNING</p>
    """, unsafe_allow_html=True)

with right:
    language = st.selectbox(
        "Language",
        ["English", "Telugu (Roman)"],
        index=0 if st.session_state.language == "English" else 1
    )

    if language != st.session_state.language:
        st.session_state.language = language
        st.rerun()

st.divider()

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

pages = [
    T["dashboard"],
    T["environment"],
    T["planner"],
    T["tracking"],
    T["training"],
    T["analytics"],
    T["scenarios"]
]

page = st.sidebar.radio(
    "MISSION CONTROL",
    pages
)

st.sidebar.divider()
st.sidebar.metric("Grid Dimensions", f"{env.rows} × {env.cols}")
st.sidebar.metric("Replay Memory", len(agent.memory))
st.sidebar.metric("Exploration Rate", f"{agent.epsilon:.3f}")
st.sidebar.write(
    "Model Status:",
    "Trained" if agent.trained else "Not Trained"
)

# =========================================================
# GRID VISUALIZATION
# =========================================================

def show_grid(environment, title="UAV Mission Map"):

    grid = np.zeros(
        (environment.rows, environment.cols)
    )

    for r, c in environment.explored:
        grid[r,c] = 1

    for r, c in environment.visited:
        grid[r,c] = 2

    for r, c in environment.restricted:
        grid[r,c] = 3

    for r, c in environment.obstacles:
        grid[r,c] = 4

    fig = go.Figure()

    fig.add_trace(go.Heatmap(
        z=grid,
        colorscale=[
            [0.00, "#10243a"],
            [0.25, "#2563eb"],
            [0.50, "#22c55e"],
            [0.75, "#eab308"],
            [1.00, "#ef4444"]
        ],
        zmin=0,
        zmax=4,
        showscale=False,
        xgap=2,
        ygap=2
    ))

    if len(environment.route) > 1:
        fig.add_trace(go.Scatter(
            x=[p[1] for p in environment.route],
            y=[p[0] for p in environment.route],
            mode="lines+markers",
            line=dict(color="#38bdf8", width=3),
            name="UAV Route"
        ))

    fig.add_trace(go.Scatter(
        x=[environment.start[1]],
        y=[environment.start[0]],
        mode="markers",
        marker=dict(color="#22c55e", size=15, symbol="diamond"),
        name="Start"
    ))

    fig.add_trace(go.Scatter(
        x=[environment.goal[1]],
        y=[environment.goal[0]],
        mode="markers",
        marker=dict(color="#f43f5e", size=17, symbol="star"),
        name="Goal"
    ))

    fig.add_trace(go.Scatter(
        x=[environment.position[1]],
        y=[environment.position[0]],
        mode="markers",
        marker=dict(color="white", size=17, symbol="triangle-up"),
        name="UAV Position"
    ))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=520,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(autorange="reversed", dtick=1),
        xaxis=dict(dtick=1),
        margin=dict(l=15,r=15,t=50,b=15)
    )

    st.plotly_chart(fig, use_container_width=True)


def reset_environment():
    st.session_state.env = UAVEnvironment(
        st.session_state.rows,
        st.session_state.cols,
        st.session_state.obstacles,
        st.session_state.restricted
    )
    st.session_state.mission_done = False


# =========================================================
# 1. EXECUTIVE DASHBOARD
# =========================================================

if page == T["dashboard"]:

    st.subheader(T["overview"])

    missions = st.session_state.missions

    total = len(missions)
    successful = sum(
        1 for m in missions if m["success"]
    )
    failed = total-successful

    average = (
        np.mean([m["reward"] for m in missions])
        if missions else 0
    )

    success_rate = (
        successful / total * 100 if total else 0
    )

    a,b,c,d = st.columns(4)

    a.metric("Total Missions", total)
    b.metric("Successful Missions", successful)
    c.metric("Success Rate", f"{success_rate:.1f}%")
    d.metric("Average Reward", f"{average:.2f}")

    st.divider()

    left, right = st.columns([1.5,1])

    with left:
        st.subheader("Research Objective")
        st.write(
            "Develop a simulation-based autonomous UAV path-planning "
            "system using Deep Q-Network and reward-based learning."
        )
        st.info(
            "The DQN agent learns action values through experience "
            "replay and a target network."
        )

    with right:
        st.subheader("System Status")
        st.write("**Environment:** Simulation Ready")
        st.write("**DQN Model:**", "Trained" if agent.trained else "Initialized")
        st.write("**Grid:**", f"{env.rows} × {env.cols}")
        st.write("**Static Obstacles:**", len(env.obstacles))
        st.write("**Restricted Zones:**", len(env.restricted))

    st.subheader("Current Environment")
    show_grid(env)

# =========================================================
# 2. ENVIRONMENT SIMULATOR
# =========================================================

elif page == T["environment"]:

    st.subheader("UAV Environment Simulator")

    st.write(
        "Configure a simulated grid, obstacles and restricted zones."
    )

    a,b = st.columns(2)

    with a:
        rows = st.slider("Grid Rows", 5, 20, env.rows)

    with b:
        cols = st.slider("Grid Columns", 5, 20, env.cols)

    if st.button("Apply Grid Dimensions"):
        st.session_state.rows = rows
        st.session_state.cols = cols

        st.session_state.obstacles = {
            p for p in st.session_state.obstacles
            if p[0] < rows and p[1] < cols
            and p != (0,0) and p != (rows-1,cols-1)
        }

        st.session_state.restricted = {
            p for p in st.session_state.restricted
            if p[0] < rows and p[1] < cols
            and p != (0,0) and p != (rows-1,cols-1)
        }

        reset_environment()
        st.rerun()

    st.divider()

    st.subheader("Obstacle Management")

    r,c = st.columns(2)

    with r:
        obstacle_row = st.number_input(
            "Obstacle Row", 0, env.rows-1, 1
        )
    with c:
        obstacle_col = st.number_input(
            "Obstacle Column", 0, env.cols-1, 1
        )

    x,y = st.columns(2)

    with x:
        if st.button("Add Static Obstacle"):
            point = (int(obstacle_row), int(obstacle_col))

            if point not in (env.start, env.goal):
                st.session_state.obstacles.add(point)
                st.session_state.restricted.discard(point)
                reset_environment()
                st.rerun()

    with y:
        if st.button("Add Restricted Zone"):
            point = (int(obstacle_row), int(obstacle_col))

            if point not in (env.start, env.goal):
                st.session_state.restricted.add(point)
                st.session_state.obstacles.discard(point)
                reset_environment()
                st.rerun()

    if st.session_state.obstacles:
        remove_obstacle = st.selectbox(
            "Select obstacle to remove",
            sorted(st.session_state.obstacles)
        )

        if st.button("Remove Selected Obstacle"):
            st.session_state.obstacles.discard(remove_obstacle)
            reset_environment()
            st.rerun()

    if st.session_state.restricted:
        remove_zone = st.selectbox(
            "Select restricted zone to remove",
            sorted(st.session_state.restricted)
        )

        if st.button("Remove Selected Restricted Zone"):
            st.session_state.restricted.discard(remove_zone)
            reset_environment()
            st.rerun()

    if st.button("Clear All Obstacles and Zones"):
        st.session_state.obstacles = set()
        st.session_state.restricted = set()
        reset_environment()
        st.rerun()

    st.subheader("Environment Preview")
    show_grid(env)

# =========================================================
# 3. DQN PATH PLANNER
# =========================================================

elif page == T["planner"]:

    st.subheader("DQN Path Planner")

    st.write(
        "Generate a route using the trained DQN policy "
        "in the simulated environment."
    )

    if not agent.trained:
        st.warning("Train the DQN agent before generating a route.")

    if st.button("Generate DQN Route", type="primary"):

        if not agent.trained:
            st.warning("Please train the agent first.")
        else:
            reset_environment()
            state = env.state()
            done = False

            while not done:
                action = agent.choose_action(state)
                state, reward, done = env.step(action)

            success = env.position == env.goal

            st.session_state.missions.append({
                "success": success,
                "reward": env.reward_total,
                "steps": env.steps
            })

            st.success(
                "Route reached the goal!"
                if success else
                "Route generation ended without reaching the goal."
            )

    a,b,c = st.columns(3)

    a.metric("Route Steps", env.steps)
    b.metric("Path Distance", max(0, len(env.route)-1))
    c.metric("Mission Status", env.status)

    show_grid(env, "DQN Generated Route")

    st.write("Generated Coordinates")
    st.code(str(env.route))

# =========================================================
# 4. LIVE MISSION TRACKING
# =========================================================

elif page == T["tracking"]:

    st.subheader("Live UAV Mission Tracking")

    st.info(
        "This is a step-by-step software simulation, "
        "not a live connection to a physical UAV."
    )

    a,b = st.columns(2)

    with a:
        if st.button(T["step"]):
            if env.position != env.goal and not st.session_state.mission_done:
                action = agent.choose_action(env.state())
                _, _, done = env.step(action)

                if done:
                    st.session_state.mission_done = True

                    success = env.position == env.goal

                    st.session_state.missions.append({
                        "success": success,
                        "reward": env.reward_total,
                        "steps": env.steps
                    })

                st.rerun()

    with b:
        if st.button(T["reset"]):
            reset_environment()
            st.rerun()

    a,b,c = st.columns(3)

    a.metric("Current Position", str(env.position))
    b.metric("Steps Completed", env.steps)
    c.metric("Current Reward", f"{env.reward_total:.2f}")

    st.write("**Mission Status:**", env.status)

    show_grid(env, "Simulated UAV Position and Route")

# =========================================================
# 5. DQN TRAINING CENTER
# =========================================================

elif page == T["training"]:

    st.subheader("DQN Training Center")

    st.write(
        "Train the DQN agent using simulated episodes "
        "and experience replay."
    )

    episodes = st.slider(
        "Training Episodes",
        min_value=10,
        max_value=300,
        value=100,
        step=10
    )

    if st.button(T["train"], type="primary"):

        progress = st.progress(0)
        status = st.empty()

        training_rewards = []

        for episode in range(episodes):

            train_env = UAVEnvironment(
                env.rows,
                env.cols,
                env.obstacles,
                env.restricted
            )

            reward, result = agent.train_episode(train_env)

            training_rewards.append(reward)

            st.session_state.history.append({
                "Episode": len(st.session_state.history)+1,
                "Reward": reward,
                "Epsilon": agent.epsilon,
                "Result": result
            })

            progress.progress((episode+1)/episodes)
            status.write(
                f"Training episode {episode+1}/{episodes}"
            )

        agent.trained = True
        st.session_state.trained = True

        st.success("DQN training completed.")

        st.line_chart(training_rewards)

    a,b,c = st.columns(3)

    a.metric("Replay Memory", len(agent.memory))
    b.metric("Epsilon", f"{agent.epsilon:.4f}")
    c.metric("Training Records", len(st.session_state.history))

    x,y = st.columns(2)

    with x:
        if st.button(T["save"]):
            agent.save()
            st.success("Model checkpoint saved.")

    with y:
        if st.button(T["load"]):
            if agent.load():
                st.success("Model checkpoint loaded.")
            else:
                st.error("No saved checkpoint found.")

# =========================================================
# 6. PERFORMANCE ANALYTICS
# =========================================================

elif page == T["analytics"]:

    st.subheader("Performance Analytics")

    if st.session_state.history:

        df = pd.DataFrame(st.session_state.history)

        a,b = st.columns(2)

        with a:
            st.subheader("Episode Reward")
            st.line_chart(
                df.set_index("Episode")["Reward"]
            )

        with b:
            st.subheader("Epsilon Decay")
            st.line_chart(
                df.set_index("Episode")["Epsilon"]
            )

        st.subheader("Training Records")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download Training CSV",
            df.to_csv(index=False),
            file_name="aeronav_training_history.csv",
            mime="text/csv"
        )

    else:
        st.info("No training data available. Train the agent first.")

    if st.session_state.missions:
        st.subheader("Mission Performance")
        st.dataframe(
            pd.DataFrame(st.session_state.missions),
            use_container_width=True
        )

# =========================================================
# 7. SCENARIO TESTING
# =========================================================

elif page == T["scenarios"]:

    st.subheader("Scenario Testing")

    st.write(
        "Evaluate the DQN policy in the currently configured "
        "simulation environment."
    )

    st.write("Grid:", f"{env.rows} × {env.cols}")
    st.write("Obstacles:", len(env.obstacles))
    st.write("Restricted zones:", len(env.restricted))

    if st.button("Run Scenario Test"):

        if not agent.trained:
            st.warning("Train the DQN agent first.")
        else:
            test_env = UAVEnvironment(
                env.rows,
                env.cols,
                env.obstacles,
                env.restricted
            )

            state = test_env.state()
            done = False

            while not done:
                action = agent.choose_action(state)
                state, reward, done = test_env.step(action)

            success = test_env.position == test_env.goal

            st.session_state.missions.append({
                "success": success,
                "reward": test_env.reward_total,
                "steps": test_env.steps
            })

            st.write(
                "Scenario Result:",
                "Success" if success else "Not Successful"
            )

            st.metric("Steps", test_env.steps)
            st.metric("Reward", test_env.reward_total)

            show_grid(test_env, "Scenario Test Result")

    if st.button("Reset Current Mission"):
        reset_environment()
        st.rerun()

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AERONAV | DQN Research & Simulation Platform | "
    "Built with Python, PyTorch, Streamlit and Plotly"
)
    
