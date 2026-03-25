import streamlit as st
import numpy as np
import time
from env import ElevatorEnv
from dqn_model import Agent
from baseline import greedy_policy

# Page config
st.set_page_config(page_title="Smart Elevator RL", layout="wide")

st.title("🚪 Smart Multi-Elevator System (RL + Animation)")

# Initialize
env = ElevatorEnv()
state_dim = len(env.get_state())+1
agent = Agent(state_dim, 3)

# Session state
if "trained" not in st.session_state:
    st.session_state.trained = False

if "positions" not in st.session_state:
    st.session_state.positions = env.positions

# -------- TRAIN BUTTON --------
if st.button("🧠 Train AI Model"):
    rewards = []

    for ep in range(500):
        state = env.reset()
        total_reward = 0

        for _ in range(30):
            actions = []

            for i in range(env.elevators):
                extended_state = np.append(state, i)
                action = agent.choose_action(extended_state)
                actions.append(action)

            next_state, reward = env.step(actions)

            for i in range(env.elevators):
                extended_state = np.append(state, i)
                extended_next_state = np.append(next_state, i)

                agent.train(extended_state, actions[i], reward, extended_next_state)

            state = next_state

            total_reward += reward

        rewards.append(total_reward)

    st.line_chart(rewards)
    st.session_state.trained = True
    st.success("✅ Training Complete!")

# -------- UI LAYOUT --------
col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("🎯 Controls")

    # -------- SOURCE → DESTINATION INPUT --------
    st.subheader("🎯 Add Requests")

    source = st.selectbox("Select Source Floor", list(range(env.floors)))
    destination = st.selectbox("Select Destination Floor", list(range(env.floors)))

    # Initialize session storage
    if "requests_dict" not in st.session_state:
        st.session_state.requests_dict = {}

    # Add request button
    MAX_WAITING_PER_FLOOR = 10  # limit per floor

    if st.button("➕ Add Request"):
        if source != destination:
            if source not in st.session_state.requests_dict:
                st.session_state.requests_dict[source] = []

            if len(st.session_state.requests_dict[source]) < MAX_WAITING_PER_FLOOR:
                st.session_state.requests_dict[source].append(destination)
            else:
                st.warning(f"⚠️ Floor {source} queue full (max {MAX_WAITING_PER_FLOOR})")

    # Show current requests
    st.write("Current Requests:")
    st.write(st.session_state.requests_dict)


    run = st.button("🚀 Start Simulation")
    
# -------- ANIMATION --------
with col1:
    st.subheader("🏢 Elevator Simulation")

    canvas = st.empty()

    def draw_building(positions, requests):
        display = ""
        for f in reversed(range(env.floors)):
            row = f"Floor {f} | "

            for i, pos in enumerate(positions):
                if pos == f:
                    if len(env.targets[i]) > 0:
                        row += f"🟦 E{i+1}({env.targets[i]})[{env.load[i]}] "
                    else:
                        row += f"🟩 E{i+1} "
                else:
                    row += "⬜ "

            if f in requests:
                for d in requests[f]:
                    row += f" 🔴 {f}→{d}"

            display += row + "\n"

        canvas.text(display)

# -------- RUN SIMULATION --------
# -------- RUN SIMULATION --------
if run and st.session_state.trained and st.session_state.requests_dict:
    
    # PASS REQUESTS
    env.requests = {k: v.copy() for k, v in st.session_state.requests_dict.items()}
    env.targets = [[] for _ in range(env.elevators)]
    env.load = [0] * env.elevators
    env.positions = [0, env.floors - 1]

    canvas = st.empty()
    target_display = st.empty()
    step_display = st.empty()

    step = 0
    MAX_STEPS = 100  # ✅ safety limit

    while step < MAX_STEPS:
        step += 1

        state = env.get_state()
        prev_requests = {k: v.copy() for k, v in env.requests.items()}
        prev_targets = [t.copy() for t in env.targets]

        for i in range(env.elevators):
            extended_state = np.append(state, i)
            action = agent.choose_action(extended_state)

            next_state, reward = env.step([action] * env.elevators)

            extended_next_state = np.append(next_state, i)

            agent.train(extended_state, action, reward, extended_next_state)

            state = next_state

        draw_building(env.positions, env.requests)
        target_display.write(f"Targets: {env.targets}")
        step_display.write(f"Step: {step}")

        # OPTIONAL (very nice for demo)
        pending = sum(len(v) for v in env.requests.values())
        st.write(f"Pending requests: {pending}")

        # PICKUP
        for i, pos in enumerate(env.positions):
            if pos in prev_requests and pos not in env.requests:
                st.toast(f"📍 Elevator {i+1} picked passenger at floor {pos}")

        # DROP
        for i in range(env.elevators):
            if len(prev_targets[i]) > 0 and len(env.targets[i]) < len(prev_targets[i]):
                st.toast(f"🎯 Elevator {i+1} dropped passenger")

        time.sleep(1)

        # ✅ STOP CONDITION (IMPORTANT)
        if not env.requests and all(len(t) == 0 for t in env.targets):
            st.success("✅ All requests served!")
            break

    # ⚠️ If RL fails
    if step >= MAX_STEPS:
        st.warning("⚠️ Max steps reached (agent not optimal yet)")

    st.session_state.requests_dict = {}
# -------- COMPARISON --------
st.subheader("📊 RL vs Greedy Comparison")

if st.button("⚖️ Compare Algorithms"):
    env.reset()

    rl_score = 0
    greedy_score = 0

    for _ in range(20):
        state = env.get_state()

        rl_actions = [agent.choose_action(state) for _ in range(env.elevators)]
        _, r1 = env.step(rl_actions)
        rl_score += r1

        greedy_actions = greedy_policy(env.positions, env.requests)
        _, r2 = env.step(greedy_actions)
        greedy_score += r2

    st.metric("🤖 RL Score", rl_score)
    st.metric("📏 Greedy Score", greedy_score)

    if rl_score > greedy_score:
        st.success("🚀 RL Wins!")
    else:
        st.warning("⚠️ Greedy Wins!")