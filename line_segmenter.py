"""
line_segmenter.py - Kolam Line and Curve Detection Module

Research Background:
Classical Computer Vision Approaches:
1. Edge Detection:
   - Canny Edge Detector (1986) - optimal edge detection with hysteresis
   - Sobel, Prewitt operators for gradient-based edge detection
2. Line Detection:
   - Hough Line Transform - detects straight lines in edge images
   - Progressive Probabilistic Hough Transform for line segments
3. Contour Analysis:
   - Douglas-Peucker algorithm for curve approximation
   - Chain codes for curve representation (Freeman, 1961)
4. Morphological Operations:
   - Skeletonization (medial axis transform) for line thinning
   - Mathematical morphology for shape analysis (Serra, 1982)

Modern Deep Learning Approaches:
1. Semantic Segmentation:
   - UNet (Ronneberger et al., 2015) - encoder-decoder for pixel-wise classification
   - DeepLab series - dilated convolutions for multi-scale context
   - Mask R-CNN for instance segmentation
2. Line Detection Networks:
   - LCNN (Zhou et al., 2019) - end-to-end line detection
   - AFM (Xue et al., 2020) - attraction field maps for line detection
3. Curve Detection:
   - DeepSnakes (Peng et al., 2020) - contour evolution networks
   - CasCAD (Peng et al., 2021) - cascaded curve detection

Kolam-Specific Challenges:
- Lines are smooth curves, not straight segments (per research paper rules)
- Lines connect dots following specific patterns
- Must preserve topological relationships for reconstruction
- One-stroke property: lines form continuous paths
- Symmetry constraints from traditional Kolam rules

Based on research paper findings:
- Drawing lines consist of straight segments and arcs
- Arcs drawn surrounding the points (Rule 4)
- Straight lines along dual grid inclined at 45° (Rule 3)
- Smooth drawing lines - no right angle bends (Rule 5)
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional, Union
from scipy import ndimage
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from skimage import morphology, measure
from sklearn.cluster import DBSCAN
import math


class KolamLineSegmenter:
    """
    Segments and analyzes lines/curves in Kolam patterns.

    Implements both classical CV methods and deep learning preparation.
    Focuses on preserving topological structure for pattern reconstruction.
    """

    def __init__(self, dot_positions: List[Tuple[int, int, float]] = None):
        self.dot_positions = dot_positions or []
        self.detected_lines = []
        self.line_segments = []
        self.curve_paths = []
        self.connectivity_graph = {}

    def canny_edge_detection(
        self,
        binary_image: np.ndarray,
        low_threshold: int = 50,
        high_threshold: int = 150,
    ) -> np.ndarray:
        """
        Apply Canny edge detection optimized for Kolam patterns.

        Canny edge detection (1986) provides:
        - Good localization (edges close to true edges)
        - Single response (no multiple edge pixels)
        - Noise suppression through Gaussian smoothing

        Parameters tuned for thin, smooth Kolam lines.
        """
        # Apply Gaussian blur first for noise reduction
        blurred = cv2.GaussianBlur(binary_image, (5, 5), 1.4)

        # Apply Canny edge detection
        edges = cv2.Canny(blurred, low_threshold, high_threshold)

        return edges

    def morphological_skeletonization(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Extract skeleton (medial axis) of binary shapes.

        Skeletonization reduces thick lines to 1-pixel width while preserving
        topology. Essential for accurate line tracing in Kolam patterns.

        Based on morphological thinning (Lam et al., 1992).
        """
        # Invert image (skeleton works on foreground objects)
        inverted = cv2.bitwise_not(binary_image)

        # Apply morphological skeletonization
        skeleton = morphology.skeletonize(inverted > 0)

        # Convert back to uint8
        skeleton = (skeleton * 255).astype(np.uint8)

        return skeleton

    def extract_line_contours(self, binary_image: np.ndarray) -> List[np.ndarray]:
        """
        Extract line contours using classical contour detection.

        Uses hierarchical contour extraction to separate individual line segments.
        Filters contours based on Kolam-specific criteria.
        """
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter contours based on Kolam line characteristics
        filtered_contours = []

        for contour in contours:
            # Calculate contour properties
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            # Filter small noise contours
            if area < 50 or perimeter < 20:
                continue

            # Calculate aspect ratio using bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0

            # Kolam lines tend to be elongated (high aspect ratio)
            if aspect_ratio > 2.0:
                filtered_contours.append(contour)

        return filtered_contours

    def hough_line_detection(self, edge_image: np.ndarray) -> List[Tuple[float, float]]:
        """
        Detect straight line segments using Hough Transform.

        While Kolam lines are curved, they often contain straight segments
        (per research paper: straight lines along dual grid at 45°).
        """
        # Standard Hough Line Transform
        lines = cv2.HoughLines(edge_image, 1, np.pi / 180, threshold=100)

        line_params = []
        if lines is not None:
            for line in lines:
                rho, theta = line[0]
                line_params.append((rho, theta))

        # Also detect line segments
        line_segments = cv2.HoughLinesP(
            edge_image, 1, np.pi / 180, threshold=50, minLineLength=30, maxLineGap=10
        )

        segments = []
        if line_segments is not None:
            for line in line_segments:
                x1, y1, x2, y2 = line[0]
                segments.append(((x1, y1), (x2, y2)))

        return line_params, segments

    def trace_connected_curves(
        self, skeleton_image: np.ndarray
    ) -> List[List[Tuple[int, int]]]:
        """
        Trace continuous curves from skeletonized image.

        Essential for Kolam analysis as patterns often have one-stroke property.
        Uses 8-connectivity to follow pixel paths.
        """
        # Find all foreground pixels
        y_coords, x_coords = np.where(skeleton_image > 0)
        skeleton_pixels = set(zip(x_coords, y_coords))

        curves = []
        visited = set()

        # Define 8-connectivity neighbors
        neighbors = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]

        for start_pixel in skeleton_pixels:
            if start_pixel in visited:
                continue

            # Trace curve from this starting point
            curve = self._trace_curve_from_point(
                start_pixel, skeleton_pixels, visited, neighbors
            )

            if len(curve) > 5:  # Minimum curve length
                curves.append(curve)

        return curves

    def _trace_curve_from_point(
        self,
        start_point: Tuple[int, int],
        skeleton_pixels: set,
        visited: set,
        neighbors: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """
        Trace a single curve starting from given point using DFS.
        """
        curve = []
        stack = [start_point]

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            curve.append(current)

            # Find unvisited neighbors
            x, y = current
            for dx, dy in neighbors:
                neighbor = (x + dx, y + dy)
                if neighbor in skeleton_pixels and neighbor not in visited:
                    stack.append(neighbor)

        return curve

    def smooth_curves_with_splines(
        self, curves: List[List[Tuple[int, int]]], smoothing_factor: float = 0.1
    ) -> List[np.ndarray]:
        """
        Smooth detected curves using B-splines.

        Kolam lines should be smooth (research paper Rule 5).
        Spline fitting removes digitization artifacts while preserving shape.
        """
        smoothed_curves = []

        for curve in curves:
            if len(curve) < 4:  # Need minimum points for spline fitting
                continue

            # Convert curve to numpy array
            curve_array = np.array(curve)
            x, y = curve_array[:, 0], curve_array[:, 1]

            try:
                # Fit parametric spline
                tck, u = splprep([x, y], s=smoothing_factor * len(curve), per=False)

                # Evaluate spline at higher resolution
                u_new = np.linspace(0, 1, len(curve) * 2)
                x_smooth, y_smooth = splev(u_new, tck)

                # Combine into single array
                smooth_curve = np.column_stack([x_smooth, y_smooth])
                smoothed_curves.append(smooth_curve)

            except Exception as e:
                # If spline fitting fails, use original curve
                smoothed_curves.append(curve_array.astype(float))

        return smoothed_curves

    def analyze_curve_connections(
        self,
        curves: List[np.ndarray],
        dot_positions: List[Tuple[int, int, float]],
        connection_threshold: float = 15.0,
    ) -> Dict:
        """
        Analyze how curves connect to dots and each other.

        Critical for Kolam reconstruction - need to understand connectivity graph.
        Based on research paper: dots are enclosed by drawing lines.
        """
        if not dot_positions:
            dot_positions = self.dot_positions

        connections = {
            "dot_connections": [],  # Which curves connect to which dots
            "curve_endpoints": [],  # Endpoints of each curve
            "intersections": [],  # Where curves intersect
            "connectivity_graph": {},  # Graph representation
        }

        # Extract curve endpoints
        for i, curve in enumerate(curves):
            if len(curve) >= 2:
                start_point = tuple(curve[0])
                end_point = tuple(curve[-1])
                connections["curve_endpoints"].append(
                    {"curve_id": i, "start": start_point, "end": end_point}
                )

        # Find connections between curves and dots
        dot_tree = cKDTree([(x, y) for x, y, _ in dot_positions])

        for i, curve in enumerate(curves):
            curve_dot_connections = []

            # Check curve endpoints for dot connections
            for point in [curve[0], curve[-1]]:
                distances, indices = dot_tree.query(point, k=1)
                if distances < connection_threshold:
                    dot_idx = indices
                    curve_dot_connections.append(
                        {
                            "curve_id": i,
                            "dot_id": dot_idx,
                            "distance": distances,
                            "connection_point": tuple(point),
                        }
                    )

            connections["dot_connections"].extend(curve_dot_connections)

        # Find curve-curve intersections
        connections["intersections"] = self._find_curve_intersections(curves)

        # Build connectivity graph
        connections["connectivity_graph"] = self._build_connectivity_graph(
            curves, connections["dot_connections"], connections["intersections"]
        )

        return connections

    def _find_curve_intersections(self, curves: List[np.ndarray]) -> List[Dict]:
        """Find intersection points between curves."""
        intersections = []

        for i in range(len(curves)):
            for j in range(i + 1, len(curves)):
                # Find intersections between curve i and curve j
                curve_intersections = self._intersect_two_curves(curves[i], curves[j])

                for intersection in curve_intersections:
                    intersections.append(
                        {
                            "curve_1": i,
                            "curve_2": j,
                            "point": intersection,
                            "type": "crossing",  # Could be extended to detect crossing vs touching
                        }
                    )

        return intersections

    def _intersect_two_curves(
        self, curve1: np.ndarray, curve2: np.ndarray, proximity_threshold: float = 5.0
    ) -> List[Tuple[float, float]]:
        """
        Find intersection points between two curves.

        Uses proximity-based detection - finds points on different curves
        that are very close to each other.
        """
        intersections = []

        # Build KD-tree for curve2 for efficient nearest neighbor search
        tree2 = cKDTree(curve2)

        for point1 in curve1:
            distances, indices = tree2.query(point1, k=1)

            if distances < proximity_threshold:
                # Found a close point - this is likely an intersection
                point2 = curve2[indices]
                intersection_point = (point1 + point2) / 2  # Average position
                intersections.append(tuple(intersection_point))

        return intersections

    def _build_connectivity_graph(
        self,
        curves: List[np.ndarray],
        dot_connections: List[Dict],
        intersections: List[Dict],
    ) -> Dict:
        """
        Build graph representation of curve connectivity.

        Nodes: dots and intersection points
        Edges: curve segments between nodes
        """
        graph = {
            "nodes": {},  # node_id -> properties
            "edges": {},  # edge_id -> properties
            "adjacency": {},  # node_id -> list of connected nodes
        }

        node_counter = 0

        # Add dots as nodes
        for i, (x, y, r) in enumerate(self.dot_positions):
            node_id = f"dot_{i}"
            graph["nodes"][node_id] = {
                "type": "dot",
                "position": (x, y),
                "radius": r,
                "dot_index": i,
            }
            graph["adjacency"][node_id] = []

        # Add intersection points as nodes
        for i, intersection in enumerate(intersections):
            node_id = f"intersection_{i}"
            graph["nodes"][node_id] = {
                "type": "intersection",
                "position": intersection["point"],
                "curves": [intersection["curve_1"], intersection["curve_2"]],
            }
            graph["adjacency"][node_id] = []

        # Add edges (curve segments)
        for i, curve in enumerate(curves):
            edge_id = f"curve_{i}"

            # Find which nodes this curve connects
            connected_nodes = []

            # Check dot connections
            for connection in dot_connections:
                if connection["curve_id"] == i:
                    dot_node = f"dot_{connection['dot_id']}"
                    connected_nodes.append(dot_node)

            # Check intersection connections
            for intersection in intersections:
                if i in [intersection["curve_1"], intersection["curve_2"]]:
                    intersection_node = (
                        f"intersection_{intersections.index(intersection)}"
                    )
                    connected_nodes.append(intersection_node)

            # Add edge to graph
            if len(connected_nodes) >= 2:
                graph["edges"][edge_id] = {
                    "curve_data": curve,
                    "connects": connected_nodes[:2],  # Take first two connections
                    "length": self._calculate_curve_length(curve),
                }

                # Update adjacency lists
                node1, node2 = connected_nodes[:2]
                if node2 not in graph["adjacency"][node1]:
                    graph["adjacency"][node1].append(node2)
                if node1 not in graph["adjacency"][node2]:
                    graph["adjacency"][node2].append(node1)

        return graph

    def _calculate_curve_length(self, curve: np.ndarray) -> float:
        """Calculate the length of a curve."""
        if len(curve) < 2:
            return 0.0

        distances = np.sqrt(np.sum(np.diff(curve, axis=0) ** 2, axis=1))
        return float(np.sum(distances))

    def segment_lines(
        self,
        binary_image: np.ndarray,
        method: str = "skeleton_trace",
        visualize: bool = False,
    ) -> Tuple[List[np.ndarray], Dict]:
        """
        Main line segmentation method.

        Args:
            binary_image: Preprocessed binary image
            method: 'canny', 'skeleton_trace', 'contour', or 'hybrid'
            visualize: Whether to show segmentation results

        Returns:
            Tuple of (detected_curves, connectivity_analysis)
        """
        if method == "canny":
            # Canny edge detection + line tracing
            edges = self.canny_edge_detection(binary_image)
            raw_curves = self.trace_connected_curves(edges)

        elif method == "skeleton_trace":
            # Morphological skeletonization + curve tracing
            skeleton = self.morphological_skeletonization(binary_image)
            raw_curves = self.trace_connected_curves(skeleton)

        elif method == "contour":
            # Contour-based line extraction
            contours = self.extract_line_contours(binary_image)
            raw_curves = [contour.reshape(-1, 2) for contour in contours]

        else:  # hybrid approach
            # Combine multiple methods for robust detection
            skeleton = self.morphological_skeletonization(binary_image)
            skeleton_curves = self.trace_connected_curves(skeleton)

            edges = self.canny_edge_detection(binary_image)
            edge_curves = self.trace_connected_curves(edges)

            # Merge results (simplified - could be more sophisticated)
            raw_curves = skeleton_curves + edge_curves

        # Smooth curves using splines
        smoothed_curves = self.smooth_curves_with_splines(raw_curves)

        # Analyze connectivity
        connectivity_analysis = self.analyze_curve_connections(
            smoothed_curves, self.dot_positions
        )

        # Store results
        self.detected_lines = smoothed_curves
        self.connectivity_graph = connectivity_analysis["connectivity_graph"]

        if visualize:
            self._visualize_line_segmentation(
                binary_image, smoothed_curves, connectivity_analysis
            )

        return smoothed_curves, connectivity_analysis

    def _visualize_line_segmentation(
        self,
        original_image: np.ndarray,
        curves: List[np.ndarray],
        connectivity_analysis: Dict,
    ):
        """Visualize line segmentation results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Original image
        axes[0, 0].imshow(original_image, cmap="gray")
        axes[0, 0].set_title("Original Binary Image")
        axes[0, 0].axis("off")

        # Detected curves
        axes[0, 1].imshow(original_image, cmap="gray", alpha=0.5)
        colors = plt.cm.tab10(np.linspace(0, 1, len(curves)))

        for i, curve in enumerate(curves):
            if len(curve) > 1:
                axes[0, 1].plot(
                    curve[:, 0],
                    curve[:, 1],
                    color=colors[i % len(colors)],
                    linewidth=2,
                    alpha=0.8,
                )

        axes[0, 1].set_title(f"Detected Curves ({len(curves)} found)")
        axes[0, 1].axis("off")

        # Connectivity graph visualization
        axes[1, 0].imshow(original_image, cmap="gray", alpha=0.3)

        # Plot dots
        if self.dot_positions:
            dot_x = [x for x, y, r in self.dot_positions]
            dot_y = [y for x, y, r in self.dot_positions]
            axes[1, 0].scatter(
                dot_x,
                dot_y,
                c="red",
                s=100,
                marker="o",
                alpha=0.8,
                edgecolors="black",
                linewidth=2,
            )

        # Plot curve endpoints
        for endpoint_info in connectivity_analysis.get("curve_endpoints", []):
            start = endpoint_info["start"]
            end = endpoint_info["end"]
            axes[1, 0].plot([start[0]], [start[1]], "go", markersize=8, alpha=0.7)
            axes[1, 0].plot([end[0]], [end[1]], "bo", markersize=8, alpha=0.7)

        # Plot intersections
        for intersection in connectivity_analysis.get("intersections", []):
            point = intersection["point"]
            axes[1, 0].plot([point[0]], [point[1]], "mo", markersize=10, alpha=0.8)

        axes[1, 0].set_title("Connectivity Analysis")
        axes[1, 0].axis("off")

        # Statistics and analysis
        axes[1, 1].axis("off")

        # Prepare statistics text
        stats_text = "Line Segmentation Statistics:\n\n"
        stats_text += f"Total Curves Detected: {len(curves)}\n"
        stats_text += f"Total Dots: {len(self.dot_positions)}\n"
        stats_text += f"Dot Connections: {len(connectivity_analysis.get('dot_connections', []))}\n"
        stats_text += f"Curve Intersections: {len(connectivity_analysis.get('intersections', []))}\n\n"

        # Curve length statistics
        if curves:
            lengths = [self._calculate_curve_length(curve) for curve in curves]
            stats_text += f"Curve Lengths:\n"
            stats_text += f"  Mean: {np.mean(lengths):.1f} px\n"
            stats_text += f"  Std: {np.std(lengths):.1f} px\n"
            stats_text += f"  Min: {np.min(lengths):.1f} px\n"
            stats_text += f"  Max: {np.max(lengths):.1f} px\n\n"

        # Connectivity statistics
        graph = connectivity_analysis.get("connectivity_graph", {})
        if graph.get("nodes"):
            node_degrees = []
            for node_id, neighbors in graph.get("adjacency", {}).items():
                node_degrees.append(len(neighbors))

            if node_degrees:
                stats_text += f"Graph Connectivity:\n"
                stats_text += f"  Total Nodes: {len(graph['nodes'])}\n"
                stats_text += f"  Total Edges: {len(graph.get('edges', {}))}\n"
                stats_text += f"  Avg Node Degree: {np.mean(node_degrees):.2f}\n"
                stats_text += f"  Max Node Degree: {np.max(node_degrees)}\n"

        axes[1, 1].text(
            0.05,
            0.95,
            stats_text,
            transform=axes[1, 1].transAxes,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.8),
        )

        plt.tight_layout()
        plt.show()

    def extract_one_stroke_paths(self, connectivity_graph: Dict) -> List[List[str]]:
        """
        Extract one-stroke paths from connectivity graph.

        Based on research paper finding that some Kolam patterns can be drawn
        in one stroke. Uses graph traversal to find Eulerian or Hamiltonian paths.
        """
        if not connectivity_graph or not connectivity_graph.get("adjacency"):
            return []

        adjacency = connectivity_graph["adjacency"]

        # Find nodes with odd degree (Eulerian path requirement)
        odd_degree_nodes = []
        for node_id, neighbors in adjacency.items():
            if len(neighbors) % 2 == 1:
                odd_degree_nodes.append(node_id)

        one_stroke_paths = []

        # If 0 or 2 nodes have odd degree, Eulerian path exists
        if len(odd_degree_nodes) == 0:
            # Eulerian cycle - start from any node
            start_node = next(iter(adjacency.keys()))
            path = self._find_eulerian_path(adjacency.copy(), start_node)
            if path:
                one_stroke_paths.append(path)

        elif len(odd_degree_nodes) == 2:
            # Eulerian path - must start from odd degree node
            start_node = odd_degree_nodes[0]
            path = self._find_eulerian_path(adjacency.copy(), start_node)
            if path:
                one_stroke_paths.append(path)

        # If no Eulerian path, try to find longest simple paths
        if not one_stroke_paths:
            for start_node in adjacency.keys():
                path = self._find_longest_simple_path(
                    adjacency, start_node, set(), [start_node]
                )
                if len(path) > 2:  # Minimum meaningful path length
                    one_stroke_paths.append(path)

        return one_stroke_paths

    def _find_eulerian_path(self, adjacency: Dict, start_node: str) -> List[str]:
        """
        Find Eulerian path using Hierholzer's algorithm.
        """
        if not adjacency or start_node not in adjacency:
            return []

        # Create edge set for tracking used edges
        edges_used = set()
        path = []
        stack = [start_node]

        while stack:
            current = stack[-1]

            # Find an unused edge from current node
            found_edge = False
            for neighbor in adjacency.get(current, []):
                edge_key = tuple(sorted([current, neighbor]))

                if edge_key not in edges_used:
                    # Use this edge
                    edges_used.add(edge_key)
                    stack.append(neighbor)
                    found_edge = True
                    break

            if not found_edge:
                # No unused edges from current node - add to path
                path.append(stack.pop())

        return path[::-1]  # Reverse to get correct order

    def _find_longest_simple_path(
        self, adjacency: Dict, current: str, visited: set, path: List[str]
    ) -> List[str]:
        """
        Find longest simple path using DFS (for non-Eulerian graphs).
        """
        longest_path = path.copy()

        for neighbor in adjacency.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                new_path = path + [neighbor]
                candidate_path = self._find_longest_simple_path(
                    adjacency, neighbor, visited, new_path
                )

                if len(candidate_path) > len(longest_path):
                    longest_path = candidate_path

                visited.remove(neighbor)

        return longest_path

    def vectorize_curves(
        self, curves: List[np.ndarray], simplification_tolerance: float = 2.0
    ) -> List[List[Tuple[int, int]]]:
        """
        Vectorize curves to reduce point count while preserving shape.

        Uses Douglas-Peucker algorithm for curve simplification.
        Essential for efficient storage and pattern matching.
        """
        vectorized_curves = []

        for curve in curves:
            if len(curve) < 3:
                vectorized_curves.append(curve.astype(int).tolist())
                continue

            # Apply Douglas-Peucker simplification
            simplified = self._douglas_peucker(curve, simplification_tolerance)

            # Convert to integer coordinates
            simplified_int = [(int(x), int(y)) for x, y in simplified]
            vectorized_curves.append(simplified_int)

        return vectorized_curves

    def _douglas_peucker(
        self, curve: np.ndarray, tolerance: float
    ) -> List[Tuple[float, float]]:
        """
        Implement Douglas-Peucker curve simplification algorithm.
        """
        if len(curve) <= 2:
            return [tuple(curve[0]), tuple(curve[-1])]

        # Find the point with maximum distance from line between endpoints
        start, end = curve[0], curve[-1]
        max_distance = 0
        max_index = 0

        for i in range(1, len(curve) - 1):
            distance = self._point_to_line_distance(curve[i], start, end)
            if distance > max_distance:
                max_distance = distance
                max_index = i

        # If max distance is greater than tolerance, recursively simplify
        if max_distance > tolerance:
            # Recursively simplify both parts
            left_simplified = self._douglas_peucker(curve[: max_index + 1], tolerance)
            right_simplified = self._douglas_peucker(curve[max_index:], tolerance)

            # Combine results (remove duplicate middle point)
            return left_simplified[:-1] + right_simplified
        else:
            # All points are close enough to the line - return endpoints only
            return [tuple(start), tuple(end)]

    def _point_to_line_distance(
        self, point: np.ndarray, line_start: np.ndarray, line_end: np.ndarray
    ) -> float:
        """
        Calculate perpendicular distance from point to line segment.
        """
        # Vector from line_start to line_end
        line_vec = line_end - line_start

        # Vector from line_start to point
        point_vec = point - line_start

        # Project point_vec onto line_vec
        line_len_squared = np.dot(line_vec, line_vec)

        if line_len_squared == 0:
            # Degenerate line (start == end)
            return np.linalg.norm(point - line_start)

        # Parameter t for projection
        t = np.dot(point_vec, line_vec) / line_len_squared

        # Clamp t to [0, 1] to stay on line segment
        t = max(0, min(1, t))

        # Find closest point on line segment
        closest_point = line_start + t * line_vec

        # Return distance
        return np.linalg.norm(point - closest_point)


    def _convert_for_json(self, obj):
        """Convert numpy types to JSON-serializable types"""
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_for_json(item) for item in obj]
        else:
            return obj

    def export_line_data(self, filename: str, format: str = "json"):
        """
        Export detected line data for use in other modules.
        """
        import json

        if not self.detected_lines:
            print("No lines detected to export")
            return

        # Prepare export data
        export_data = {
            "curves": [],
            "connectivity_graph": self._convert_for_json(self.connectivity_graph),
            "one_stroke_paths": self._convert_for_json(self.extract_one_stroke_paths(self.connectivity_graph)),
            "vectorized_curves": self._convert_for_json(self.vectorize_curves(self.detected_lines)),
        }

        # Convert numpy arrays to lists for JSON serialization
        for i, curve in enumerate(self.detected_lines):
            export_data["curves"].append(
                {
                    "id": i,
                    "points": curve.tolist(),
                    "length": self._calculate_curve_length(curve),
                }
            )

        if format.lower() == "json":
            with open(filename, "w") as f:
                json.dump(export_data, f, indent=2)
        elif format.lower() == "svg":
            self._export_as_svg(filename, export_data)

        print(f"Line data exported to {filename}")

    def _export_as_svg(self, filename: str, data: Dict):
        """Export curves as SVG for vector graphics applications."""
        # Simple SVG export - could be enhanced
        with open(filename, "w") as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<svg xmlns="http://www.w3.org/2000/svg" ')
            f.write('width="800" height="600" viewBox="0 0 800 600">\n')

            for curve_data in data["curves"]:
                points = curve_data["points"]
                if len(points) > 1:
                    path_d = f"M {points[0][0]},{points[0][1]} "
                    for point in points[1:]:
                        path_d += f"L {point[0]},{point[1]} "

                    f.write(
                        f'<path d="{path_d}" fill="none" stroke="black" stroke-width="2"/>\n'
                    )

            f.write("</svg>\n")


# Example usage and testing
if __name__ == "__main__":
    """
    Test the line segmentation module.
    """
    import sys
    import tempfile
    import os

    sys.path.append(".")

    # Try to import other modules, but don't fail if they're not available
    try:
        from preprocessing import KolamPreprocessor
        from dot_detector import KolamDotDetector

        modules_available = True
    except ImportError:
        print("Warning: Some modules not available, running standalone test")
        modules_available = False

    def create_test_kolam_with_lines():
        """Create a test Kolam with both dots and connecting lines."""
        img = np.ones((400, 400), dtype=np.uint8) * 255

        # Add dots (3x3 grid)
        dot_positions = []
        for i in range(3):
            for j in range(3):
                x, y = 100 + j * 100, 100 + i * 100
                cv2.circle(img, (x, y), 10, (0, 0, 0), -1)
                dot_positions.append((x, y, 10.0))

        # Add connecting curves (simulate smooth Kolam lines)
        # Horizontal connections
        for i in range(3):
            for j in range(2):
                start = (100 + j * 100, 100 + i * 100)
                end = (100 + (j + 1) * 100, 100 + i * 100)
                # Create curved line instead of straight
                mid = ((start[0] + end[0]) // 2, start[1] - 20)
                pts = np.array([start, mid, end], np.int32)
                cv2.polylines(img, [pts], False, (0, 0, 0), 3)

        # Vertical connections
        for i in range(2):
            for j in range(3):
                start = (100 + j * 100, 100 + i * 100)
                end = (100 + j * 100, 100 + (i + 1) * 100)
                # Create curved line
                mid = (start[0] + 20, (start[1] + end[1]) // 2)
                pts = np.array([start, mid, end], np.int32)
                cv2.polylines(img, [pts], False, (0, 0, 0), 3)

        # Add one diagonal for complexity
        start = (100, 100)
        end = (300, 300)
        cv2.line(img, start, end, (0, 0, 0), 3)

        return img, dot_positions

    # Create test image
    test_img, dot_positions = create_test_kolam_with_lines()

    # Initialize line segmenter with dot positions
    segmenter = KolamLineSegmenter(dot_positions=dot_positions)

    print("Testing Kolam Line Segmenter...")

    # Test different segmentation methods
    methods = ["skeleton_trace", "canny", "contour", "hybrid"]

    for method in methods:
        print(f"\n--- Testing {method.upper()} method ---")

        try:
            curves, connectivity = segmenter.segment_lines(
                test_img, method=method, visualize=True
            )

            print(f"Detected curves: {len(curves)}")
            connectivity_graph = connectivity.get("connectivity_graph", {})
            print(f"Connectivity nodes: {len(connectivity_graph.get('nodes', {}))}")
            print(f"Connectivity edges: {len(connectivity_graph.get('edges', {}))}")

            # Test one-stroke path detection
            one_stroke_paths = segmenter.extract_one_stroke_paths(connectivity_graph)
            print(f"One-stroke paths found: {len(one_stroke_paths)}")

            if one_stroke_paths:
                longest_path = max(one_stroke_paths, key=len)
                print(f"Longest one-stroke path length: {len(longest_path)}")

        except Exception as e:
            print(f"Error testing {method}: {e}")
            import traceback

            traceback.print_exc()

    # Test vectorization
    print("\n--- Testing Curve Vectorization ---")
    try:
        if segmenter.detected_lines:
            vectorized = segmenter.vectorize_curves(segmenter.detected_lines)

            print("Original vs Vectorized point counts:")
            for i, (original, vector) in enumerate(
                zip(segmenter.detected_lines, vectorized)
            ):
                print(f"  Curve {i}: {len(original)} → {len(vector)} points")
        else:
            print("No curves detected for vectorization test")
    except Exception as e:
        print(f"Vectorization test failed: {e}")

    # Test export functionality
    print("\n--- Testing Export Functionality ---")
    try:
        segmenter.export_line_data("test_lines.json", "json")
        segmenter.export_line_data("test_lines.svg", "svg")
        print("Export tests completed")

        # Clean up test files
        for filename in ["test_lines.json", "test_lines.svg"]:
            if os.path.exists(filename):
                os.remove(filename)

    except Exception as e:
        print(f"Export test failed: {e}")

    print("\nLine segmentation testing completed!")
