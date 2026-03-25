import numpy as np
import random

class ElevatorEnv:
    def __init__(self, floors=8, elevators=2):
        self.floors = floors
        self.elevators = elevators
        self.capacity = 10
        self.load = [0] * self.elevators
        self.reset()

    def reset(self):
        self.positions = [random.randint(0, self.floors-1) for _ in range(self.elevators)]
        self.requests = {}
        self.targets = [[] for _ in range(self.elevators)]
        self.load = [0] * self.elevators
        return self.get_state()

    def get_state(self):
        req = [0]*self.floors
        for k in self.requests:
            req[k] = 1

        tgt = [t[0] if len(t) > 0 else -1 for t in self.targets]

        return np.array(self.positions + req + tgt)
    
    def assign_elevator(self, floor):
        best_elevator = None
        best_score = float('inf')

        for i in range(self.elevators):
            dist = abs(self.positions[i] - floor)
            load_penalty = len(self.targets[i]) * 2   # 👈 key idea

            direction_penalty = 2 if len(self.targets[i]) > 0 else 0
            score = dist + load_penalty + direction_penalty

            if score < best_score:
                best_score = score
                best_elevator = i

        return best_elevator

    def step(self, actions):
        reward = 0

        for i in range(self.elevators):
            # MOVE
            prev_pos = self.positions[i]

            if actions[i] == 0:
                self.positions[i] = min(self.positions[i] + 1, self.floors - 1)
            elif actions[i] == 1:
                self.positions[i] = max(self.positions[i] - 1, 0)

            current = self.positions[i]   # ✅ ADD THIS LINE
            # -------- DIRECTIONAL REWARD (ADD HERE) --------
            if self.requests:
                nearest = min(self.requests.keys(), key=lambda x: abs(x - current))

                if abs(current - nearest) < abs(prev_pos - nearest):
                    reward += 1   # moving towards request
                else:
                    reward -= 0.5  # moving away
            # DROP FIRST
            while len(self.targets[i]) > 0 and self.targets[i][0] == current:
                self.targets[i].pop(0)
                self.load[i] -= 1
                reward += 10

            # THEN PICKUP (independent check)
            if current in self.requests:

                # 🚀 whoever reaches picks — no reassignment

                if self.load[i] >= self.capacity:
                    continue

                space_left = self.capacity - self.load[i]
                picked = self.requests[current][:space_left]

                self.targets[i].extend(picked)
                self.targets[i].sort()
                self.load[i] += len(picked)
                reward += 5 * len(picked)

                # remove picked passengers
                self.requests[current] = self.requests[current][space_left:]

                if len(self.requests[current]) == 0:
                    del self.requests[current]

        reward -= 1  # time penalty
        return self.get_state(), reward