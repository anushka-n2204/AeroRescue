"""
Bayesian Search and Rescue (SAR) Probability Grid.
Tracks Probability of Containment (POC) and updates cell likelihoods
using Bayes' rule as the drone scans the terrain or discovers clues.
"""

from typing import List, Tuple, Dict, Any, Optional
import math
import numpy as np
from navigation_planning.path_planner import GeoUtils


class BayesianSearchGrid:
    """
    Grid-based Bayesian probability model for missing person localization.
    Dynamically adjusts priority heatmaps based on negative search results (cleared areas)
    and positive clue detections (clothing, thermal signals, campfires).
    """

    def __init__(
        self,
        center_lat: float,
        center_lon: float,
        grid_width_m: float = 500.0,
        grid_height_m: float = 500.0,
        cell_size_m: float = 10.0,
        default_pod: float = 0.85
    ):
        self.ref_lat = center_lat
        self.ref_lon = center_lon
        self.grid_width_m = grid_width_m
        self.grid_height_m = grid_height_m
        self.cell_size_m = cell_size_m
        self.default_pod = default_pod

        self.nx = int(grid_width_m / cell_size_m)
        self.ny = int(grid_height_m / cell_size_m)

        # Initialize uniform Probability of Containment (POC)
        total_cells = self.nx * self.ny
        self.grid = np.full((self.ny, self.nx), 1.0 / float(total_cells), dtype=np.float64)

        # Origin is top-left in meters relative to reference point
        self.min_x = -grid_width_m / 2.0
        self.max_x = grid_width_m / 2.0
        self.min_y = -grid_height_m / 2.0
        self.max_y = grid_height_m / 2.0

    def _xy_to_grid(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Maps local meters (x, y) to matrix indices (row, col)."""
        col = int((x - self.min_x) / self.cell_size_m)
        row = int((self.max_y - y) / self.cell_size_m)

        if 0 <= col < self.nx and 0 <= row < self.ny:
            return row, col
        return None

    def _grid_to_xy(self, row: int, col: int) -> Tuple[float, float]:
        """Maps matrix indices (row, col) to local meters (x, y) at cell center."""
        x = self.min_x + (col + 0.5) * self.cell_size_m
        y = self.max_y - (row + 0.5) * self.cell_size_m
        return x, y

    def update_negative_observation(
        self,
        drone_lat: float,
        drone_lon: float,
        sensor_radius_m: float = 25.0,
        pod: Optional[float] = None
    ) -> None:
        """
        Bayesian update when drone sweeps an area and NO target is observed.
        Probability in covered cells decreases; probability outside slightly increases.
        """
        effective_pod = pod if pod is not None else self.default_pod
        cx, cy = GeoUtils.latlon_to_xy(drone_lat, drone_lon, self.ref_lat, self.ref_lon)

        r_cells = int(math.ceil(sensor_radius_m / self.cell_size_m))
        center_idx = self._xy_to_grid(cx, cy)
        if not center_idx:
            return

        c_row, c_col = center_idx
        row_min = max(0, c_row - r_cells)
        row_max = min(self.ny, c_row + r_cells + 1)
        col_min = max(0, c_col - r_cells)
        col_max = min(self.nx, c_col + r_cells + 1)

        # Decay probability for scanned cells proportional to distance from center
        for r in range(row_min, row_max):
            for c in range(col_min, col_max):
                cell_x, cell_y = self._grid_to_xy(r, c)
                dist = math.hypot(cell_x - cx, cell_y - cy)
                if dist <= sensor_radius_m:
                    # Degradation factor with distance from center FOV
                    local_pod = effective_pod * (1.0 - (dist / sensor_radius_m) * 0.25)
                    self.grid[r, c] *= (1.0 - local_pod)

        # Normalize grid so sum(P) == 1.0
        total_p = np.sum(self.grid)
        if total_p > 0:
            self.grid /= total_p

    def update_clue_observation(
        self,
        clue_lat: float,
        clue_lon: float,
        clue_weight: float = 5.0,
        spread_radius_m: float = 60.0
    ) -> None:
        """
        Updates probability grid when a positive clue is discovered (e.g. dropped bottle, thermal blip).
        Injects a 2D Gaussian probability distribution centered at the clue.
        """
        cx, cy = GeoUtils.latlon_to_xy(clue_lat, clue_lon, self.ref_lat, self.ref_lon)
        sigma = spread_radius_m / 2.5

        for r in range(self.ny):
            for c in range(self.nx):
                cell_x, cell_y = self._grid_to_xy(r, c)
                dist_sq = (cell_x - cx) ** 2 + (cell_y - cy) ** 2
                gaussian_boost = clue_weight * math.exp(-dist_sq / (2.0 * sigma * sigma))
                self.grid[r, c] += gaussian_boost

        # Re-normalize
        total_p = np.sum(self.grid)
        if total_p > 0:
            self.grid /= total_p

    def get_highest_probability_target(self) -> Dict[str, Any]:
        """Finds the coordinates of the highest likelihood cell for prioritized next-leg dispatch."""
        idx = np.unravel_index(np.argmax(self.grid), self.grid.shape)
        r, c = int(idx[0]), int(idx[1])
        x, y = self._grid_to_xy(r, c)
        lat, lon = GeoUtils.xy_to_latlon(x, y, self.ref_lat, self.ref_lon)

        return {
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "probability": float(self.grid[r, c]),
            "grid_row": r,
            "grid_col": c
        }

    def export_heatmap_points(self, step: int = 2) -> List[List[float]]:
        """
        Exports a subsampled matrix formatted for Leaflet heatmap rendering:
        List of [lat, lon, normalized_intensity].
        """
        max_val = np.max(self.grid)
        if max_val <= 0:
            return []

        points = []
        for r in range(0, self.ny, step):
            for c in range(0, self.nx, step):
                intensity = float(self.grid[r, c] / max_val)
                if intensity > 0.05:
                    x, y = self._grid_to_xy(r, c)
                    lat, lon = GeoUtils.xy_to_latlon(x, y, self.ref_lat, self.ref_lon)
                    points.append([round(lat, 6), round(lon, 6), round(intensity, 3)])

        return points
