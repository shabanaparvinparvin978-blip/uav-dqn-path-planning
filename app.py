import time
import random
from collections import deque
from heapq import heappush, heappop

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from streamlit_autorefresh import st_autorefresh

# ------------------------------------------------------------
# UAV PATH PLANNING — simulation-only research dashboard
# ------------------------------------------------------------
st.set_page_config(page_title="UAV Path Planning", page_icon="🛩️", layout="wide")

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #081321; color: #e8f0fa; }
[data-testid="stSidebar"] { background: #0d1b2c; }
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1500px; }
h1,h2,h3 { color: #eaf3ff; }
.small-note { color:#9fb2c8; font-size:0.88rem; }
.metric-card { background:#10243a; border:1px solid #203c59; border-radius:12px; padding:14px 16px; }
div.stButton > button { border-radius:8px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ----- state helpers -----
def init_state():
    defaults = {
        "grid_n": 12, "start": (0, 0), "goal": (11, 11), "uav": (0, 0),
        "obstacles": set(), "no_fly": set(), "restricted": set(),
        "path": [], "path_method": "", "path_cost": None, "path_status": "Not planned",
        "mission_running": False, "mission_index": 0, "mission_done": False,
        "visited": [], "training_log": [], "scenario_log": [],
        "agent": None, "agent_trained": False, "last_reward": None,
        "selected_cell_type": "Obstacle", "grid_click_mode": "Obstacle",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

def valid_cell(cell, n=None):
    n = n or st.session_state.grid_n
    return 0 <= cell[0] < n and 0 <= cell[1] < n

def blocked_cells():
    return set(st.session_state.obstacles) | set(st.session_state.no_fly) | set(st.session_state.restricted)

def reset_mission():
    st.session_state.uav = st.session_state.start
    st.session_state.mission_index = 0
    st.session_state.visited = [st.session_state.start]
    st.session_state.mission_running = False
    st.session_state.mission_done = False

def set_grid_size(n):
    old_n = st.session_state.grid_n
    st.session_state.grid_n = int(n)
    st.session_state.start = (0, 0)
    st.session_state.goal = (int(n)-1, int(n)-1)
    st.session_state.obstacles = {c for c in st.session_state.obstacles if valid_cell(c, n)}
    st.session_state.no_fly = {c for c in st.session_state.no_fly if valid_cell(c, n)}
    st.session_state.restricted = {c for c in st.session_state.restricted if valid_cell(c, n)}
    st.session_state.path = []
    st.session_state.path_status = "Grid changed — plan a new route"
    reset_mission()

# ----- A* path planning -----
MOVES = [(0,1), (1,0), (0,-1), (-1,0)]
def astar(start, goal, blocked, n):
    if start in blocked or goal in blocked:
        return []
    frontier = []
    heappush(frontier, (0, start))
    came_from = {start: None}
    cost = {start: 0}
    while frontier:
        _, current = heappop(frontier)
        if current == goal:
            break
        for dx, dy in MOVES:
            nxt = (current[0] + dx, current[1] + dy)
            if not valid_cell(nxt, n) or nxt in blocked:
                continue
            new_cost = cost[current] + 1
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt] = new_cost
                priority = new_cost + abs(goal[0]-nxt[0]) + abs(goal[1]-nxt[1])
                heappush(frontier, (priority, nxt))
                came_from[nxt] = current
    if goal not in came_from:
        return []
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = came_from[cur]
    return list(reversed(path))

# ----- compact DQN implementation for grid simulation -----
class QNet(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, 96), nn.ReLU(),
            nn.Linear(96, 96), nn.ReLU(),
            nn.Linear(96, action_size)
        )
    def forward(self, x):
        return self.layers(x)

class DQNAgent:
    def __init__(self, n, lr=0.001, gamma=0.95):
        self.n, self.gamma = n, gamma
        self.state_size, self.action_size = 8, 4
        self.policy = QNet(8, 4)
        self.target = QNet(8, 4)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = deque(maxlen=4000)
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.992
        self.steps = 0

    def state(self, pos, goal, blocked):
        x, y = pos
        gx, gy = goal
        sensors = [
            float((x, y+1) in blocked or y+1 >= self.n),
            float((x+1, y) in blocked or x+1 >= self.n),
            float((x, y-1) in blocked or y-1 < 0),
            float((x-1, y) in blocked or x-1 < 0),
        ]
        return np.array([
            x/max(1,self.n-1), y/max(1,self.n-1),
            (gx-x)/max(1,self.n-1), (gy-y)/max(1,self.n-1),
            *sensors
        ], dtype=np.float32)

    def act(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randrange(4)
        with torch.no_grad():
            return int(self.policy(torch.tensor(state).float().unsqueeze(0)).argmax(1).item())

    def remember(self, item):
        self.memory.append(item)

    def learn(self, batch_size=64):
        if len(self.memory) < batch_size:
            return None
        batch = random.sample(self.memory, batch_size)
        s, a, r, ns, done = zip(*batch)
        s = torch.tensor(np.array(s), dtype=torch.float32)
        ns = torch.tensor(np.array(ns), dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.int64).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32)
        done = torch.tensor(done, dtype=torch.float32)
        q = self.policy(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            target = r + self.gamma * self.target(ns).max(1)[0] * (1-done)
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        if self.steps % 100 == 0:
            self.target.load_state_dict(self.policy.state_dict())
        return float(loss.item())

def train_agent(episodes, n, start, goal, blocked):
    agent = DQNAgent(n)
    rows = []
    action_moves = [(0,1),(1,0),(0,-1),(-1,0)]
    progress = st.progress(0)
    status = st.empty()
    for ep in range(episodes):
        pos = start
        total_reward = 0.0
        for step in range(n*n*3):
            s = agent.state(pos, goal, blocked)
            action = agent.act(s, True)
            dx, dy = action_moves[action]
            nxt = (pos[0]+dx, pos[1]+dy)
            if not valid_cell(nxt, n) or nxt in blocked:
                nxt = pos
                reward = -5.0
            elif nxt == goal:
                reward = 30.0
            else:
                reward = -1.0
            done = nxt == goal or step == n*n*3-1
            ns = agent.state(nxt, goal, blocked)
            agent.remember((s, action, reward, ns, done))
            agent.learn()
            pos = nxt
            total_reward += reward
            if done:
                break
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
        rows.append({"Episode": ep+1, "Reward": total_reward, "Epsilon": agent.epsilon,
                     "Replay Memory": len(agent.memory)})
        progress.progress((ep+1)/episodes)
        status.caption(f"Training episode {ep+1}/{episodes} · reward {total_reward:.1f} · epsilon {agent.epsilon:.3f}")
    return agent, rows

# ----- map rendering -----
def draw_grid(path=None, visited=None, show=True, title="Environment Grid"):
    n = st.session_state.grid_n
    path = set(path or [])
    visited = set(visited or [])
    z = np.zeros((n,n), dtype=int)
    for x,y in st.session_state.obstacles: z[y,x] = 1
    for x,y in st.session_state.no_fly: z[y,x] = 2
    for x,y in st.session_state.restricted: z[y,x] = 3
    for x,y in visited:
        if z[y,x] == 0: z[y,x] = 4
    for x,y in path:
        if z[y,x] == 0 or z[y,x] == 4: z[y,x] = 5
    sx,sy = st.session_state.start
    gx,gy = st.session_state.goal
    ux,uy = st.session_state.uav
    fig = go.Figure()
    colors = [
        [0.00, "#14283c"], [0.16, "#14283c"],
        [0.17, "#65758b"], [0.32, "#65758b"],
        [0.33, "#e05252"], [0.48, "#e05252"],
        [0.49, "#a56de2"], [0.64, "#a56de2"],
        [0.65, "#24a7a1"], [0.80, "#24a7a1"],
        [0.81, "#f0bd4f"], [1.00, "#f0bd4f"]
    ]
    fig.add_trace(go.Heatmap(z=z, x=list(range(n)), y=list(range(n)),
        zmin=0,zmax=5, colorscale=colors, showscale=False,
        xgap=2, ygap=2, hovertemplate="Cell (%{x}, %{y})<extra></extra>"))
    if path:
        ordered = list(path)
        fig.add_trace(go.Scatter(x=[p[0] for p in ordered], y=[p[1] for p in ordered],
            mode="lines", line=dict(color="#55d6ff",width=4), name="Planned path"))
    fig.add_trace(go.Scatter(x=[sx,gx],y=[sy,gy],mode="markers+text",
        marker=dict(size=18,color=["#35d07f","#ffca55"],symbol=["circle","star"]),
        text=["START","DESTINATION"],textposition="top center",name="Mission endpoints"))
    fig.add_trace(go.Scatter(x=[ux],y=[uy],mode="markers+text",
        marker=dict(size=17,color="#ffffff",symbol="diamond",line=dict(color="#168bd2",width=3)),
        text=["UAV"],textposition="bottom center",name="UAV position"))
    fig.update_layout(title=title, height=520, paper_bgcolor="#081321",
        plot_bgcolor="#081321",font_color="#e8f0fa",margin=dict(l=10,r=10,t=45,b=10),
        xaxis=dict(title="X coordinate",dtick=1,range=[-0.5,n-0.5],scaleanchor="y"),
        yaxis=dict(title="Y coordinate",dtick=1,range=[-0.5,n-0.5]))
    if show: st.plotly_chart(fig,use_container_width=True, key=f"grid_{title}_{st.session_state.mission_index}_{len(path)}")
    return fig

def add_cell(cell, kind):
    if not valid_cell(cell): return
    if cell in (st.session_state.start, st.session_state.goal): return
    for key in ("obstacles","no_fly","restricted"):
        st.session_state[key].discard(cell)
    if kind == "Obstacle": st.session_state.obstacles.add(cell)
    elif kind == "No-Fly Zone": st.session_state.no_fly.add(cell)
    elif kind == "Restricted Zone": st.session_state.restricted.add(cell)
    elif kind == "Erase": pass
    st.session_state.path = []
    st.session_state.path_status = "Environment updated — plan a new route"
    reset_mission()

# ----- sidebar -----
with st.sidebar:
    st.markdown("## 🛩️ UAV PATH PLANNING")
    st.caption("DQN-based research simulation")
    page = st.radio("Navigation", [
        "Dashboard","Environment Simulator","DQN Path Planner",
        "Live Mission Tracking","DQN Training Centre",
        "Performance Analytics","Scenario Testing"
    ])
    st.divider()
    st.caption("Simulation controls")
    new_n = st.slider("Grid size", 6, 20, st.session_state.grid_n, 1)
    if new_n != st.session_state.grid_n:
        set_grid_size(new_n)
    st.caption(f"Grid: {st.session_state.grid_n} × {st.session_state.grid_n}")

# ----- header -----
st.title("UAV Path Planning")
st.caption("Intelligent grid-based route planning and DQN training environment · Simulation only")

# ----- dashboard -----
if page == "Dashboard":
    total = len(st.session_state.scenario_log)
    planned = len(st.session_state.path)
    trained = "Trained" if st.session_state.agent_trained else "Not trained"
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Mission Overview", "Ready" if st.session_state.start != st.session_state.goal else "Check endpoints")
    c2.metric("Total Missions", total)
    c3.metric("Current Route Cells", planned)
    c4.metric("DQN Model", trained)
    st.subheader("Current Environment")
    draw_grid(title="Current Environment")
    st.subheader("Mission Configuration")
    a,b,c = st.columns(3)
    a.write(f"**Start:** {st.session_state.start}")
    b.write(f"**Destination:** {st.session_state.goal}")
    c.write(f"**UAV Position:** {st.session_state.uav}")
    d,e,f = st.columns(3)
    d.write(f"**Obstacles:** {len(st.session_state.obstacles)}")
    e.write(f"**No-Fly Zones:** {len(st.session_state.no_fly)}")
    f.write(f"**Restricted Zones:** {len(st.session_state.restricted)}")

# ----- environment simulator -----
elif page == "Environment Simulator":
    st.subheader("Environment Simulator")
    st.write("Select a cell coordinate and choose what to place there. Start and Destination can be moved independently.")
    n = st.session_state.grid_n
    left,right = st.columns([1,2])
    with left:
        mode = st.selectbox("Cell action",["Obstacle","No-Fly Zone","Restricted Zone","Erase"],key="cell_mode")
        x = st.number_input("X coordinate",0,n-1,1,key="cell_x")
        y = st.number_input("Y coordinate",0,n-1,1,key="cell_y")
        if st.button("Apply to selected cell",use_container_width=True):
            add_cell((int(x),int(y)),mode)
            st.success(f"{mode} updated at ({int(x)}, {int(y)}).")
        st.divider()
        sx = st.number_input("Start X",0,n-1,int(st.session_state.start[0]),key="sx")
        sy = st.number_input("Start Y",0,n-1,int(st.session_state.start[1]),key="sy")
        if st.button("Set Start",use_container_width=True):
            st.session_state.start=(int(sx),int(sy)); reset_mission(); st.session_state.path=[]
        gx = st.number_input("Destination X",0,n-1,int(st.session_state.goal[0]),key="gx")
        gy = st.number_input("Destination Y",0,n-1,int(st.session_state.goal[1]),key="gy")
        if st.button("Set Destination",use_container_width=True):
            st.session_state.goal=(int(gx),int(gy)); reset_mission(); st.session_state.path=[]
        st.divider()
        if st.button("Clear all zones and obstacles",use_container_width=True):
            st.session_state.obstacles=set(); st.session_state.no_fly=set(); st.session_state.restricted=set()
            st.session_state.path=[]; reset_mission()
        if st.button("Reset UAV to Start",use_container_width=True):
            reset_mission()
    with right:
        draw_grid(title="Editable Environment")
        st.caption("Legend: grey = obstacle · red = no-fly · purple = restricted · teal = visited · yellow = planned route")
    st.subheader("Environment Summary")
    st.write(f"Start {st.session_state.start} · Destination {st.session_state.goal} · "
             f"Obstacles {len(st.session_state.obstacles)} · No-Fly {len(st.session_state.no_fly)} · "
             f"Restricted {len(st.session_state.restricted)}")

# ----- planner -----
elif page == "DQN Path Planner":
    st.subheader("Path Planner")
    st.info("A* generates an immediate reference route. DQN is trained separately and its policy can be evaluated after training.")
    p1,p2 = st.columns([1,2])
    with p1:
        if st.button("Generate A* Route",type="primary",use_container_width=True):
            route = astar(st.session_state.start,st.session_state.goal,blocked_cells(),st.session_state.grid_n)
            st.session_state.path = route
            st.session_state.path_method = "A*"
            st.session_state.path_cost = max(0,len(route)-1) if route else None
            st.session_state.path_status = "Route found" if route else "No route available"
            reset_mission()
        if st.button("Clear Planned Route",use_container_width=True):
            st.session_state.path=[]; st.session_state.path_cost=None
            st.session_state.path_status="Not planned"; reset_mission()
        st.metric("Planner Status",st.session_state.path_status)
        st.metric("Path Distance",f"{st.session_state.path_cost} grid steps" if st.session_state.path_cost is not None else "—")
        st.metric("Path Cells",len(st.session_state.path) if st.session_state.path else 0)
        st.caption("DQN status: " + ("Trained" if st.session_state.agent_trained else "Not trained yet"))
    with p2:
        draw_grid(st.session_state.path,title="Generated Route")
    if st.session_state.path:
        st.success("A route is ready. Open Live Mission Tracking and press Start Mission.")
    elif st.session_state.path_status == "No route available":
        st.warning("No valid route. Check whether Start, Destination, or connecting cells are blocked.")

# ----- live tracking -----
elif page == "Live Mission Tracking":
    st.subheader("Live Mission Tracking")
    if not st.session_state.path:
        st.warning("First open DQN Path Planner and click Generate A* Route.")
    else:
        a,b,c = st.columns(3)
        if a.button("▶ Start Mission",type="primary",use_container_width=True):
            if st.session_state.mission_index >= len(st.session_state.path)-1:
                reset_mission()
            st.session_state.mission_running=True
            st.session_state.mission_done=False
            st.rerun()
        if b.button("Ⅱ Stop",use_container_width=True):
            st.session_state.mission_running=False
            st.rerun()
        if c.button("↺ Reset",use_container_width=True):
            reset_mission()
            st.rerun()
        if st.session_state.mission_running:
            st_autorefresh(interval=600, key="mission_refresh")
            if st.session_state.mission_index < len(st.session_state.path)-1:
                st.session_state.mission_index += 1
                st.session_state.uav = st.session_state.path[st.session_state.mission_index]
                st.session_state.visited.append(st.session_state.uav)
            if st.session_state.mission_index >= len(st.session_state.path)-1:
                st.session_state.mission_running=False
                st.session_state.mission_done=True
        progress = (st.session_state.mission_index/max(1,len(st.session_state.path)-1))
        st.progress(min(1.0,progress))
        x,y = st.session_state.uav
        st.metric("UAV Position",f"({x}, {y})")
        st.metric("Mission Progress",f"{progress*100:.0f}%")
        draw_grid(st.session_state.path,st.session_state.visited,title="Live Mission View")
        if st.session_state.mission_done:
            st.success("Mission simulation completed successfully.")
        elif st.session_state.mission_running:
            st.info("Mission is running. Press Stop to pause.")
        else:
            st.caption("Mission is paused or ready. Press Start Mission to continue.")

# ----- training centre -----
elif page == "DQN Training Centre":
    st.subheader("DQN Training Centre")
    st.write("Train a small DQN agent on the current grid environment. This is an educational simulation.")
    episodes = st.slider("Training episodes",20,300,100,10)
    st.caption("Replay memory capacity: 4,000 transitions")
    if st.button("Train DQN Agent",type="primary",use_container_width=True):
        if st.session_state.start in blocked_cells() or st.session_state.goal in blocked_cells():
            st.error("Start or Destination is inside a blocked cell. Fix the environment first.")
        else:
            with st.spinner("Training DQN agent..."):
                agent, rows = train_agent(episodes,st.session_state.grid_n,
                    st.session_state.start,st.session_state.goal,blocked_cells())
            st.session_state.agent=agent
            st.session_state.agent_trained=True
            st.session_state.training_log=rows
            st.success("Training completed.")
    if st.session_state.training_log:
        df=pd.DataFrame(st.session_state.training_log)
        st.dataframe(df.tail(10),use_container_width=True,hide_index=True)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=df["Episode"],y=df["Reward"],mode="lines",name="Episode reward"))
        fig.update_layout(title="Training Reward",paper_bgcolor="#081321",plot_bgcolor="#081321",
            font_color="#e8f0fa",height=300)
        st.plotly_chart(fig,use_container_width=True)
        if st.session_state.agent:
            st.write(f"Epsilon: {st.session_state.agent.epsilon:.3f} · Replay memory: {len(st.session_state.agent.memory)}")
    else:
        st.info("No training run yet. You can generate A* routes without training.")

# ----- analytics -----
elif page == "Performance Analytics":
    st.subheader("Performance Analytics")
    if not st.session_state.training_log:
        st.info("No training data yet. Run DQN Training Centre to populate reward and epsilon analytics.")
    else:
        df=pd.DataFrame(st.session_state.training_log)
        x1,x2,x3=st.columns(3)
        x1.metric("Episodes",len(df))
        x2.metric("Best Reward",f"{df['Reward'].max():.1f}")
        x3.metric("Final Epsilon",f"{df['Epsilon'].iloc[-1]:.3f}")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=df["Episode"],y=df["Reward"],mode="lines",name="Reward"))
        fig.update_layout(title="Episode Reward",paper_bgcolor="#081321",plot_bgcolor="#081321",
            font_color="#e8f0fa",height=320)
        st.plotly_chart(fig,use_container_width=True)
        fig2=go.Figure()
        fig2.add_trace(go.Scatter(x=df["Episode"],y=df["Epsilon"],mode="lines",name="Epsilon"))
        fig2.update_layout(title="Exploration Rate",paper_bgcolor="#081321",plot_bgcolor="#081321",
            font_color="#e8f0fa",height=280)
        st.plotly_chart(fig2,use_container_width=True)
        st.dataframe(df,use_container_width=True,hide_index=True)

# ----- scenario testing -----
elif page == "Scenario Testing":
    st.subheader("Scenario Testing")
    st.write("Run a route feasibility test immediately using A*. DQN training is optional for this baseline test.")
    if st.button("Run Scenario Test",type="primary",use_container_width=True):
        route=astar(st.session_state.start,st.session_state.goal,blocked_cells(),st.session_state.grid_n)
        result={"Test":len(st.session_state.scenario_log)+1,
                "Result":"PASS" if route else "NO ROUTE",
                "Path Steps":max(0,len(route)-1) if route else None,
                "Obstacles":len(st.session_state.obstacles),
                "No-Fly Zones":len(st.session_state.no_fly),
                "Restricted Zones":len(st.session_state.restricted)}
        st.session_state.scenario_log.append(result)
        st.session_state.path=route
        st.session_state.path_method="A* Scenario Test"
        st.session_state.path_cost=max(0,len(route)-1) if route else None
        st.session_state.path_status="Route found" if route else "No route available"
        reset_mission()
        if route: st.success(f"Scenario passed — route has {len(route)-1} steps.")
        else: st.error("Scenario failed — no valid route found.")
    if st.session_state.scenario_log:
        st.dataframe(pd.DataFrame(st.session_state.scenario_log),use_container_width=True,hide_index=True)
        draw_grid(st.session_state.path,title="Scenario Test Route")
    else:
        st.caption("No scenario tests have been run yet.")

st.divider()
st.caption("UAV Path Planning · Simulation-only research prototype · A* baseline + educational DQN")

        
        

   
