from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import MouseButton

from simulation.engine import Simulation
from visualization.game_renderer import GameRenderer


class InteractiveApp:
    def __init__(self):
        self.sim = Simulation()

        self.dt = 1 / 120
        self.accumulator = 0.0
        self.last_time = perf_counter()

        self.cursor_position = None
        self.thrust_active = False
        self.paused = False

        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.patch.set_facecolor("#f8fafb")

        self.renderer = GameRenderer(self.ax, self.sim)

        self._setup_controls()

        self.fig.text(
            0.5, 0.04,
            "Hold to thrust  ·  Release to glide  ·  "
            "Space to pause  ·  R to reset",
            ha="center",
            fontsize=10,
            color="#526672"
        )

    def _setup_controls(self):
        canvas = self.fig.canvas

        canvas.mpl_connect(
            "button_press_event", self._on_press
        )
        canvas.mpl_connect(
            "button_release_event", self._on_release
        )
        canvas.mpl_connect(
            "motion_notify_event", self._on_move
        )
        canvas.mpl_connect(
            "axes_leave_event", self._on_leave
        )
        canvas.mpl_connect(
            "key_press_event", self._on_key
        )

    def _on_press(self, event):
        if event.inaxes != self.ax:
            return

        if event.button == MouseButton.LEFT:
            self.thrust_active = True
            self.cursor_position = np.array([
                event.xdata,
                event.ydata
            ])

    def _on_release(self, event):
        if event.button == MouseButton.LEFT:
            self.thrust_active = False

    def _on_move(self, event):
        if event.inaxes == self.ax:
            self.cursor_position = np.array([
                event.xdata,
                event.ydata
            ])

    def _on_leave(self, event):
        self.cursor_position = None
        self.thrust_active = False

    def _on_key(self, event):
        if event.key == " ":
            self.paused = not self.paused
            self.last_time = perf_counter()

        elif event.key == "r":
            self._reset()

    def _reset(self):
        self.sim = Simulation()
        self.renderer.sim = self.sim

        self.cursor_position = None
        self.thrust_active = False
        self.paused = False

        self.accumulator = 0.0
        self.last_time = perf_counter()

    def _animate(self, frame):
        current_time = perf_counter()

        elapsed = min(current_time - self.last_time, 0.1)
        self.last_time = current_time

        if not self.paused:
            self.accumulator += elapsed

            while self.accumulator >= self.dt:
                self.sim.step(
                    dt=self.dt,
                    cursor_position=self.cursor_position,
                    thrust_active=self.thrust_active
                )

                self.accumulator -= self.dt

        self.renderer.update(
            self.cursor_position,
            self.thrust_active,
            self.paused
        )

    def run(self):
        self.animation = FuncAnimation(
            self.fig,
            self._animate,
            interval=16,
            blit=False,
            cache_frame_data=False
        )

        plt.show()


if __name__ == "__main__":
    app = InteractiveApp()
    app.run()