import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon


class GameRenderer:
    def __init__(self, ax, simulation):
        self.ax = ax
        self.sim = simulation

        self.force_scale = 0.01
        self.velocity_scale = 0.5

        self._setup_canvas()
        self._create_environment()
        self._create_markers()

    def _setup_canvas(self):
        self.ax.set_xlim(0, 10)
        self.ax.set_ylim(0, 10)
        self.ax.set_aspect("equal")
        self.ax.set_facecolor("#38758d")

        self.ax.set_xticks([])
        self.ax.set_yticks([])

        for spine in self.ax.spines.values():
            spine.set_visible(False)
            spine.set_color("#d9534f")
            spine.set_linewidth(3)
            spine.set_zorder(10)

        self.ax.set_title(
            "SealBF",
            fontsize=22,
            fontweight="bold",
            color="#263b49",
            pad=15
        )
        
    def _create_environment(self):
        self.iceberg = Polygon(
            self.sim.iceberg.vertices,
            closed=True,
            facecolor="#dceef5",
            edgecolor="none",
            zorder=1
        )

        self.ax.add_patch(self.iceberg)

        self.obstacles = []

        for obstacle in self.sim.obstacles:
            hole = Circle(
                obstacle.center,
                radius=obstacle.radius,
                facecolor="#38758d",
                edgecolor="none",
                zorder=2
            )

            self.ax.add_patch(hole)
            self.obstacles.append(hole)

    def _create_markers(self):
        position = self.sim.seal.position
        radius = self.sim.seal.radius

        self.seal = Circle(
            position,
            radius=0.7 * radius,
            facecolor="#82939e",
            edgecolor="#526672",
            linewidth=1.5,
            zorder=4
        )

        self.collision_boundary = Circle(
            position,
            radius=radius,
            facecolor="none",
            edgecolor="#526672",
            linewidth=1.2,
            linestyle="--",
            alpha=0.7,
            zorder=3
        )

        self.ax.add_patch(self.seal)
        self.ax.add_patch(self.collision_boundary)

        self.force_arrow = self._create_arrow("#484848")
        self.velocity_arrow = self._create_arrow("#2584d8")

        self.cursor, = self.ax.plot(
            [], [],
            marker="+",
            markersize=12,
            markeredgewidth=2,
            color="#484848",
            linestyle="none",
            zorder=6
        )

        self.time_text = self.ax.text(
            0.02, 0.98,
            "",
            transform=self.ax.transAxes,
            fontsize=10,
            color="white",
            va="top"
        )

        self.status_text = self.ax.text(
            0.98, 0.98,
            "",
            transform=self.ax.transAxes,
            fontsize=10,
            color="white",
            ha="right",
            va="top"
        )

    def _create_arrow(self, color):
        arrow = FancyArrowPatch(
            (0, 0),
            (0, 0),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=2.5,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=5
        )

        self.ax.add_patch(arrow)

        return arrow

    def _update_arrow(self, arrow, origin, vector, scale):
        if np.linalg.norm(vector) < 1e-8:
            arrow.set_visible(False)
            return

        arrow.set_visible(True)
        arrow.set_positions(origin, origin + scale * vector)

    def update(self, cursor_position, thrust_active, paused):
        position = self.sim.seal.position
        velocity = self.sim.seal.velocity

        self.seal.center = position
        self.collision_boundary.center = position
        
        # Highlight collisions
        in_collision = self.sim.in_collision

        for spine in self.ax.spines.values():
            spine.set_visible(in_collision)

        self._update_arrow(
            self.force_arrow,
            position,
            self.sim.nominal_force,
            self.force_scale
        )

        self._update_arrow(
            self.velocity_arrow,
            position,
            velocity,
            self.velocity_scale
        )

        if thrust_active and cursor_position is not None:
            self.cursor.set_data(
                [cursor_position[0]],
                [cursor_position[1]]
            )
        else:
            self.cursor.set_data([], [])

        self.time_text.set_text(
            f"Time: {self.sim.time:.2f} s"
        )

        self.status_text.set_text(
            "Paused" if paused else ""
        )