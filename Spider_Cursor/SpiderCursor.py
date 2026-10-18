print("------Method Overloading------")

class Demo:

    def show(self, a=0, b=0):
        print("Sum is:", a + b)


obj = Demo()

obj.show()       
obj.show(10)     
obj.show(10, 20) 
import tkinter as tk
import math
import random

WIDTH, HEIGHT = 900, 600
NUM_LEGS = 8
SEGMENT_LEN = 45

class SpiderAnimation:
    def __init__(self, root):
        self.root = root
        self.root.title("Spider Cursor Animation")
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="#08080c", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.bx, self.by = WIDTH // 2, HEIGHT // 2
        self.target_x, self.target_y = self.bx, self.by

        self.stars = [{"x": random.randint(0, WIDTH), "y": random.randint(0, HEIGHT), "r": random.uniform(0.5, 2.0), "s": random.uniform(0.2, 0.8)} for _ in range(70)]

        self.legs = []
        for i in range(NUM_LEGS):
            base_angle = (i / NUM_LEGS) * 2 * math.pi
            foot_x = self.bx + math.cos(base_angle) * 110
            foot_y = self.by + math.sin(base_angle) * 110
            self.legs.append({
                "angle_offset": base_angle,
                "current_foot": [foot_x, foot_y],
                "target_foot": [foot_x, foot_y],
                "step_progress": 1.0,
                "reach": random.uniform(85, 125)
            })

        self.root.bind("<Motion>", self.on_mouse_move)
        self.animate()

    def on_mouse_move(self, event):
        self.target_x = event.x
        self.target_y = event.y

    def solve_ik_2_joint(self, start, end, l1, l2, flip=False):
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        dist = math.hypot(dx, dy)
        dist = max(1e-4, min(dist, l1 + l2 - 0.01))
        
        base_angle = math.atan2(dy, dx)
        cos_c = (l1**2 + dist**2 - l2**2) / (2 * l1 * dist)
        cos_c = max(-1.0, min(1.0, cos_c))
        angle_c = math.acos(cos_c)

        joint_angle = base_angle + (-angle_c if flip else angle_c)
        jx = start[0] + math.cos(joint_angle) * l1
        jy = start[1] + math.sin(joint_angle) * l1
        return (jx, jy)

    def animate(self):
        self.canvas.delete("all")

        for s in self.stars:
            s["y"] -= s["s"]
            if s["y"] < 0:
                s["y"] = HEIGHT
                s["x"] = random.randint(0, WIDTH)
            self.canvas.create_oval(s["x"]-s["r"], s["y"]-s["r"], s["x"]+s["r"], s["y"]+s["r"], fill="#556677", outline="")

        dx = self.target_x - self.bx
        dy = self.target_y - self.by
        self.bx += dx * 0.08
        self.by += dy * 0.08
        body_facing = math.atan2(dy, dx) if math.hypot(dx, dy) > 2 else 0

        for i, leg in enumerate(self.legs):
            angle = body_facing + leg["angle_offset"]
            ideal_x = self.bx + math.cos(angle) * leg["reach"]
            ideal_y = self.by + math.sin(angle) * leg["reach"]

            dist_to_ideal = math.hypot(ideal_x - leg["current_foot"][0], ideal_y - leg["current_foot"][1])
            if dist_to_ideal > 65 and leg["step_progress"] >= 1.0:
                leg["target_foot"] = [ideal_x + random.uniform(-10, 10), ideal_y + random.uniform(-10, 10)]
                leg["step_progress"] = 0.0

            if leg["step_progress"] < 1.0:
                leg["step_progress"] += 0.15
                prog = min(1.0, leg["step_progress"])
                leg["current_foot"][0] += (leg["target_foot"][0] - leg["current_foot"][0]) * prog
                leg["current_foot"][1] += (leg["target_foot"][1] - leg["current_foot"][1]) * prog

            shoulder_x = self.bx + math.cos(angle) * 12
            shoulder_y = self.by + math.sin(angle) * 12

            knee = self.solve_ik_2_joint((shoulder_x, shoulder_y), leg["current_foot"], SEGMENT_LEN, SEGMENT_LEN, flip=(i % 2 == 0))

            foot = leg["current_foot"]
            self.canvas.create_line(shoulder_x, shoulder_y, knee[0], knee[1], fill="#ffffff", width=2.5, capstyle=tk.ROUND)
            self.canvas.create_line(knee[0], knee[1], foot[0], foot[1], fill="#e0e0e0", width=1.5, capstyle=tk.ROUND)
            
            self.canvas.create_oval(knee[0]-2, knee[1]-2, knee[0]+2, knee[1]+2, fill="#00ffff", outline="")
            self.canvas.create_oval(foot[0]-2, foot[1]-2, foot[0]+2, foot[1]+2, fill="#ffffff", outline="")

        self.canvas.create_oval(self.bx-10, self.by-10, self.bx+10, self.by+10, fill="#ffffff", outline="#00ffff", width=2)
        self.canvas.create_oval(self.bx-4, self.by-4, self.bx+4, self.by+4, fill="#00ffff", outline="")

        self.root.after(16, self.animate)

if __name__ == "__main__":
    root = tk.Tk()
    app = SpiderAnimation(root)
    root.mainloop()