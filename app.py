import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="UAV Path Planning | DQN",
    page_icon="🚁",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #ffffff;
}

h1, h2, h3, p, label {
    color: #ffffff !important;
}

[data-testid="stSidebar"] {
    background-color: #101c30;
}

.stButton button {
    background-color: #1685e8;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #0968c4;
    color: white;
}

.metric-card {
    background: #14243b;
    border: 1px solid #263c59;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 10px;
}

.status-active {
    color: #22c55e;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# PROJECT TITLE
# ==========================================

st.title("🚁 UAV PATH PLANNING")
st.caption(
    "Intelligent Autonomous Navigation "
    "| Deep Q-Network Reinforcement Learning"
)

st.divider()


# ==========================================
# ENVIRONMENT
# ==========================================

class GridWorld:

    def __init__(self, size=10):

        self.size = size

        self.start = (0, 0)
        self.goal = (9, 9)

        self.obstacles = {
            (2, 2), (2, 3), (2, 4),
            (4, 5), (5, 5), (6, 5),
            (7, 7), (7, 8)
        }

        self.reset()

    def reset(self):

        self.position = self.start
        return self.get_state()

    def get_state(self):

        r, c = self.position

        return np.array([
            r / 9,
            c / 9,
            self.goal[0] / 9,
            self.goal[1] / 9
        ], dtype=np.float32)

    def step(self, action):

        moves = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

        dr, dc = moves[action]

        r, c = self.position

        new_position = (r + dr, c + dc)

        # Boundary check
        if not (
            0 <= new_position[0] < self.size
            and 0 <= new_position[1] < self.size
        ):
            return self.get_state(), -10, False

        # Obstacle collision
        if new_position in self.obstacles:
            return self.get_state(), -50, True

        self.position = new_position

        # Destination reached
        if self.position == self.goal:
            return self.get_state(), 100, True

        return self.get_state(), -1, False


# ==========================================
# DQN NEURAL NETWORK
# ==========================================

class DQN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 4)

        )

    def forward(self, state):

        return self.network(state)


# ==========================================
# DQN AGENT
# ==========================================

class DQNAgent:

    def __init__(self):

        self.model = DQN()
        self.target_model = DQN()

        self.target_model.load_state_dict(
            self.model.state_dict()
        )

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

        self.memory = deque(maxlen=10000)

        self.gamma = 0.99

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.985

        self.batch_size = 32

    def choose_action(self, state, explore=True):

        if explore and random.random() < self.epsilon:
            return random.randrange(4)

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32
        )

        with torch.no_grad():

            q_values = self.model(state_tensor)

        return q_values.argmax().item()

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    def learn(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(
            *batch
        )

        states = torch.tensor(
            np.array(states),
            dtype=torch.float32
        )

        next_states = torch.tensor(
            np.array(next_states),
            dtype=torch.float32
        )

        actions = torch.tensor(
            actions,
            dtype=torch.long
        )

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32
        )

        current_q = self.model(states).gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():

            next_q = self.target_model(
                next_states
            ).max(1).values

            target_q = (
                rewards
                + self.gamma * next_q * (1 - dones)
            )

        loss = nn.SmoothL1Loss()(
            current_q,
            target_q
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

    def update_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    def update_target(self):

        self.target_model.load_state_dict(
            self.model.state_dict()
        )


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_agent(episodes, progress_bar, status):

    env = GridWorld()
    agent = DQNAgent()

    rewards_history = []
    success_history = []

    for episode in range(episodes):

        state = env.reset()

        total_reward = 0
        success = 0

        for step in range(100):

            action = agent.choose_action(state)

            next_state, reward, done = env.step(
                action
            )

            agent.remember(
                state,
                action,
                reward,
                next_state,
                done
            )

            if step % 2 == 0:
                agent.learn()

            state = next_state

            total_reward += reward

            if done:

                if env.position == env.goal:
                    success = 1

                break

        agent.update_epsilon()

        if episode % 5 == 0:
            agent.update_target()

        rewards_history.append(total_reward)

        success_history.append(success)

        progress_bar.progress(
            (episode + 1) / episodes
        )

        status.text(
            f"Training Episode: {episode + 1}/{episodes}"
        )

    return agent, rewards_history, success_history


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Mission Control")

st.sidebar.subheader("DQN Training Settings")

episodes = st.sidebar.slider(
    "Training Episodes",
    min_value=100,
    max_value=1000,
    value=300,
    step=50
)

learning_rate = st.sidebar.selectbox(
    "Learning Rate",
    [0.0001, 0.001, 0.005],
    index=1
)

st.sidebar.subheader("UAV Environment")

st.sidebar.info(
    "Grid Size: 10 x 10\n\n"
    "Movement: 4 Directions\n\n"
    "Algorithm: Deep Q-Network"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "UAV Path Planning using Reinforcement Learning"
)


# ==========================================
# SESSION STATE
# ==========================================

if "agent" not in st.session_state:
    st.session_state.agent = None

if "rewards" not in st.session_state:
    st.session_state.rewards = []

if "successes" not in st.session_state:
    st.session_state.successes = []

if "path" not in st.session_state:
    st.session_state.path = []

if "mission_status" not in st.session_state:
    st.session_state.mission_status = "Pending"


# ==========================================
# TRAINING CONTROLS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:

    train_button = st.button(
        "🧠 TRAIN DQN",
        use_container_width=True
    )

with col2:

    run_button = st.button(
        "🚀 RUN SIMULATION",
        use_container_width=True
    )

with col3:

    reset_button = st.button(
        "🔄 RESET",
        use_container_width=True
    )


# ==========================================
# RESET
# ==========================================

if reset_button:

    st.session_state.agent = None
    st.session_state.rewards = []
    st.session_state.successes = []
    st.session_state.path = []
    st.session_state.mission_status = "Pending"

    st.rerun()


# ==========================================
# TRAIN BUTTON
# ==========================================

if train_button:

    progress = st.progress(0)

    status = st.empty()

    with st.spinner("Training DQN Neural Network..."):

        agent, rewards, successes = train_agent(
            episodes,
            progress,
            status
        )

        # Apply selected learning rate
        for group in agent.optimizer.param_groups:
            group["lr"] = learning_rate

        st.session_state.agent = agent

        st.session_state.rewards = rewards

        st.session_state.successes = successes

        st.session_state.path = []

        st.session_state.mission_status = "Training Completed"

    st.success("DQN Training Completed Successfully!")


# ==========================================
# RUN SIMULATION
# ==========================================

if run_button:

    if st.session_state.agent is None:

        st.warning(
            "Please train the DQN agent first."
        )

    else:

        env = GridWorld()

        state = env.reset()

        path = [env.position]

        for step in range(100):

            action = st.session_state.agent.choose_action(
                state,
                explore=False
            )

            state, reward, done = env.step(action)

            path.append(env.position)

            if done:
                break

        st.session_state.path = path

        if env.position == env.goal:

            st.session_state.mission_status = "Completed"

            st.success(
                "UAV successfully reached the destination!"
            )

        elif reward == -50:

            st.session_state.mission_status = "Collision"

            st.warning(
                "UAV encountered an obstacle. "
                "Try training for more episodes."
            )

        else:

            st.session_state.mission_status = "Incomplete"

            st.warning(
                "Destination not reached. "
                "Try additional training."
            )


# ==========================================
# LIVE DASHBOARD METRICS
# ==========================================

st.divider()

st.subheader("📊 UAV Mission Dashboard")

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:

    st.metric(
        "Training Episodes",
        len(st.session_state.rewards)
    )

with metric2:

    if st.session_state.successes:

        rate = (
            sum(st.session_state.successes)
            / len(st.session_state.successes)
        ) * 100

    else:

        rate = 0

    st.metric(
        "Training Success Rate",
        f"{rate:.1f}%"
    )

with metric3:

    if st.session_state.path:

        distance = len(st.session_state.path) - 1

    else:

        distance = 0

    st.metric(
        "Distance Travelled",
        f"{distance} steps"
    )

with metric4:

    st.metric(
        "Mission Status",
        st.session_state.mission_status
    )


# ==========================================
# UAV PATH VISUALIZATION
# ==========================================

st.divider()

st.subheader("🗺️ UAV Navigation Map")

env = GridWorld()

grid = np.zeros((10, 10))

# Obstacles
for r, c in env.obstacles:
    grid[r, c] = 1

# Learned path
for r, c in st.session_state.path:
    grid[r, c] = 2

# Start and goal
grid[env.start] = 3
grid[env.goal] = 4

fig, ax = plt.subplots(figsize=(8, 7))

fig.patch.set_facecolor("#0b1220")

ax.set_facecolor("#14243b")

cmap = plt.matplotlib.colors.ListedColormap([
    "#172b45",
    "#64748b",
    "#14b8a6",
    "#2563eb",
    "#22c55e"
])

ax.imshow(
    grid,
    cmap=cmap,
    vmin=0,
    vmax=4
)

ax.set_xticks(np.arange(-0.5, 10, 1))
ax.set_yticks(np.arange(-0.5, 10, 1))

ax.grid(
    color="#52647b",
    linewidth=0.8
)

ax.set_xticklabels([])
ax.set_yticklabels([])

ax.tick_params(
    bottom=False,
    left=False
)

ax.set_title(
    "UAV Path Planning Environment",
    color="white",
    fontsize=15,
    pad=15
)

ax.text(
    0, 0, "START",
    ha="center",
    va="center",
    color="white",
    fontsize=7,
    fontweight="bold"
)

ax.text(
    9, 9, "GOAL",
    ha="center",
    va="center",
    color="white",
    fontsize=7,
    fontweight="bold"
)

st.pyplot(fig)

plt.close(fig)


# ==========================================
# TRAINING PERFORMANCE
# ==========================================

st.divider()

st.subheader("📈 DQN Training Performance")

if st.session_state.rewards:

    graph1, graph2 = st.columns(2)

    with graph1:

        st.write("Episode Rewards")

        st.line_chart(
            st.session_state.rewards
        )

    with graph2:

        st.write("Success History")

        st.line_chart(
            np.array(st.session_state.successes)
        )

else:

    st.info(
        "Train the DQN agent to display performance graphs."
    )


# ==========================================
# ALGORITHM INFORMATION
# ==========================================

st.divider()

st.subheader("🧠 Reinforcement Learning Information")

info1, info2 = st.columns(2)

with info1:

    st.markdown("""
    **DQN Algorithm**

    - Deep Neural Network
    - Experience Replay
    - Target Network
    - Epsilon-Greedy Exploration
    - Bellman Equation
    """)

with info2:

    st.markdown("""
    **UAV Environment**

    - Autonomous Navigation Simulation
    - Obstacle Avoidance
    - Start and Destination Points
    - Four Movement Actions
    - Reward-Based Learning
    """)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "UAV Path Planning | Deep Q-Network "
    "| Academic Simulation Project"
)
