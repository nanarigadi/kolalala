"""
pattern_grammar.py - Kolam Pattern Grammar Extraction Module

Research Background:
Based on "Fundamental Study on Design System of Kolam Pattern" findings:

1. Structural Elements:
   - Regular dot grids as foundational structure (1-5-1, 1-7-1, 3×3, 5×5, etc.)
   - Binary decision at intersections: crossing (1) vs uncrossing (0)
   - Hexadecimal representation of pattern units
   - 16 fundamental constituent units combining into patterns

2. Mathematical Properties:
   - One-stroke patterns are rare but structurally significant (0.366% in 1-5-1, 0.017% in 1-7-1)
   - Symmetry types: 1-axial, 2-axial, 180° rotational, 90° rotational
   - Pattern generation through systematic rule application
   - Linear diagram representation for structural analysis

3. Design Rules (from research):
   - Loop drawing lines, never trace same route (Rule 1)
   - All points must be enclosed by drawing lines (Rule 2)
   - Straight lines along 45° dual grid (Rule 3)
   - Arcs drawn surrounding points (Rule 4)
   - Smooth drawing lines, no right angles (Rule 5)

4. Pattern Classification:
   - Tree structure patterns → one-stroke
   - Patterns with closed paths → multi-stroke
   - Regularity score based on grid conformity
   - Symmetrical patterns preferred for auspicious motifs

Modern Pattern Recognition Approaches:
1. Graph Theory:
   - Topology preservation (Euler characteristic)
   - Graph isomorphism for pattern matching
   - Minimum spanning trees for structural analysis

2. Symmetry Detection:
   - Group theory applications (D4, D8 symmetry groups)
   - Fourier analysis for rotational symmetry
   - Autocorrelation for translational symmetry

3. Formal Grammars:
   - Context-free grammars for pattern generation
   - L-systems for recursive pattern growth
   - Shape grammars for geometric rule systems

4. Machine Learning:
   - Graph Neural Networks for structural learning
   - Variational Autoencoders for pattern generation
   - Transformer architectures for sequence modeling
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Set, Optional, Union
from collections import defaultdict, Counter
from scipy.spatial.distance import cdist
from scipy import ndimage
import itertools
import math
import json
import cv2
import time


class KolamPatternGrammar:
    """
    Extracts and represents the underlying grammar rules of Kolam patterns.

    Based on research findings, treats dot grid as graph structure and
    analyzes topological and geometric properties for rule extraction.
    """

    def __init__(
        self,
        dot_positions: List[Tuple[int, int, float]] = None,
        curves: List[np.ndarray] = None,
        connectivity_graph: Dict = None,
    ):
        """
        Initialize grammar analyzer with pattern components.

        Args:
            dot_positions: List of (x, y, radius) dot coordinates
            curves: List of curve arrays from line segmentation
            connectivity_graph: Graph representation from line segmenter
        """
        self.dot_positions = dot_positions or []
        self.curves = curves or []
        self.connectivity_graph = connectivity_graph or {}

        # Pattern analysis results
        self.grid_structure = {}
        self.symmetry_analysis = {}
        self.intersection_patterns = {}
        self.structural_units = {}
        self.grammar_rules = {}

        # Graph representation
        self.pattern_graph = None
        self.dual_graph = None

    def analyze_grid_structure(self) -> Dict:
        """
        Analyze the underlying grid structure following research methodology.

        Identifies grid type (square, rhombic, irregular) and dimensions.
        Critical for pattern classification and rule extraction.
        """
        if not self.dot_positions:
            return {"error": "No dot positions available"}

        positions = np.array([(x, y) for x, y, _ in self.dot_positions])

        # Build neighbor graph for dots
        from scipy.spatial import cKDTree

        tree = cKDTree(positions)

        # Analyze inter-dot distances to find grid spacing
        all_distances = []
        neighbor_angles = []

        for i, pos in enumerate(positions):
            # Find 6 nearest neighbors (sufficient for most grid types)
            distances, indices = tree.query(pos, k=min(7, len(positions)))

            # Skip self (distance 0)
            valid_distances = distances[1:]
            valid_indices = indices[1:]

            all_distances.extend(valid_distances)

            # Calculate angles between neighbors for grid type detection
            for j in valid_indices:
                if j != i:
                    neighbor_pos = positions[j]
                    vector = neighbor_pos - pos
                    angle = math.degrees(math.atan2(vector[1], vector[0]))
                    # Normalize to [0, 360)
                    if angle < 0:
                        angle += 360
                    neighbor_angles.append(angle)

        # Cluster distances to find dominant spacings
        distances_array = np.array(all_distances)
        hist, bins = np.histogram(distances_array, bins=20)

        # Find primary grid spacing
        dominant_bin_idx = np.argmax(hist)
        primary_spacing = (bins[dominant_bin_idx] + bins[dominant_bin_idx + 1]) / 2

        # Classify grid type based on angle distribution
        grid_type = self._classify_grid_from_angles(neighbor_angles)

        # Estimate grid dimensions
        x_coords, y_coords = positions[:, 0], positions[:, 1]
        x_range = np.max(x_coords) - np.min(x_coords)
        y_range = np.max(y_coords) - np.min(y_coords)

        cols = int(x_range / primary_spacing) + 1 if primary_spacing > 0 else 1
        rows = int(y_range / primary_spacing) + 1 if primary_spacing > 0 else 1

        # Calculate regularity metrics
        spacing_std = np.std(distances_array)
        regularity_score = (
            1.0 / (1.0 + spacing_std / primary_spacing) if primary_spacing > 0 else 0
        )

        self.grid_structure = {
            "grid_type": grid_type,
            "primary_spacing": primary_spacing,
            "estimated_dimensions": (rows, cols),
            "total_dots": len(self.dot_positions),
            "spacing_variance": spacing_std,
            "regularity_score": regularity_score,
            "angle_distribution": self._analyze_angle_distribution(neighbor_angles),
        }

        return self.grid_structure

    def _classify_grid_from_angles(self, angles: List[float]) -> str:
        """Classify grid type based on dominant angles between neighbors."""
        if not angles:
            return "unknown"

        # Normalize angles and create histogram
        angles_normalized = [a % 180 for a in angles]  # 180-degree symmetry
        hist, bins = np.histogram(angles_normalized, bins=18, range=(0, 180))

        # Find prominent angle peaks
        peak_threshold = np.max(hist) * 0.2
        peak_angles = []

        for i in range(len(hist)):
            if hist[i] > peak_threshold:
                angle = (bins[i] + bins[i + 1]) / 2
                peak_angles.append(angle)

        # Classify based on angle patterns
        if self._angles_near(peak_angles, [0, 90]) or self._angles_near(
            peak_angles, [90]
        ):
            if self._angles_near(peak_angles, [45, 135]):
                return "square_diagonal"
            else:
                return "square"
        elif self._angles_near(peak_angles, [60, 120]):
            return "hexagonal"
        elif self._angles_near(peak_angles, [0, 60, 120]):
            return "triangular"
        else:
            # Check for rhombic pattern (research paper 1-5-1, 1-7-1)
            if len(peak_angles) >= 2:
                return "rhombic"
            return "irregular"

    def _angles_near(
        self, angles: List[float], targets: List[float], tolerance: float = 15.0
    ) -> bool:
        """Check if any angles are near target angles within tolerance."""
        for target in targets:
            if any(
                abs(angle - target) < tolerance or abs(angle - target - 180) < tolerance
                for angle in angles
            ):
                return True
        return False

    def _analyze_angle_distribution(self, angles: List[float]) -> Dict:
        """Detailed analysis of angle distribution for grid classification."""
        if not angles:
            return {}

        angles_normalized = [a % 180 for a in angles]
        hist, bins = np.histogram(angles_normalized, bins=36, range=(0, 180))

        # Find peaks
        peaks = []
        peak_threshold = np.max(hist) * 0.2  # 20% of maximum frequency

        for i in range(1, len(hist) - 1):
            if (
                hist[i] > hist[i - 1]
                and hist[i] > hist[i + 1]
                and hist[i] > peak_threshold
            ):
                peak_angle = (bins[i] + bins[i + 1]) / 2
                peaks.append(peak_angle)

        return {
            "peak_angles": peaks,
            "angle_entropy": self._calculate_entropy(hist),
            "dominant_angle": peaks[0] if peaks else None,
            "angle_count": len(angles),
            "histogram": hist.tolist(),
            "bins": bins.tolist(),
        }

    def _calculate_entropy(self, histogram: np.ndarray) -> float:
        """Calculate entropy of angle distribution."""
        # Normalize histogram to probabilities
        probs = histogram / np.sum(histogram)
        probs = probs[probs > 0]  # Remove zero probabilities

        if len(probs) == 0:
            return 0.0

        return -np.sum(probs * np.log2(probs))

    def extract_intersection_patterns(self) -> Dict:
        """
        Extract intersection patterns following research methodology.

        Based on paper: patterns determined by crossing (1) vs uncrossing (0)
        at intersections of inclined grid. Converts to hexadecimal units.
        """
        if not self.connectivity_graph or not self.grid_structure:
            return {"error": "Insufficient data for intersection analysis"}

        # Create dual grid based on dot positions
        dual_grid = self._create_dual_grid()

        # Analyze intersection types at each dual grid point
        intersections = {}
        binary_pattern = []

        for grid_point in dual_grid:
            intersection_type = self._classify_intersection_at_point(grid_point)
            intersections[grid_point] = intersection_type

            # Convert to binary: crossing = 1, uncrossing = 0
            binary_pattern.append(1 if intersection_type == "crossing" else 0)

        # Group into hexadecimal units (4 bits each)
        hex_units = []
        for i in range(0, len(binary_pattern), 4):
            four_bits = binary_pattern[i : i + 4]
            if len(four_bits) == 4:
                hex_value = sum(bit * (2 ** (3 - j)) for j, bit in enumerate(four_bits))
                hex_units.append(hex_value)

        # Convert to hexadecimal string representation
        hex_pattern = "".join(f"{unit:X}" for unit in hex_units)

        self.intersection_patterns = {
            "intersections": intersections,
            "binary_pattern": binary_pattern,
            "hex_units": hex_units,
            "hex_pattern": hex_pattern,
            "pattern_complexity": len(set(hex_units)),
            "unit_frequency": dict(Counter(hex_units)),
        }

        return self.intersection_patterns

    def _create_dual_grid(self) -> List[Tuple[float, float]]:
        """
        Create dual grid inclined at 45° as per research paper Rule 3.
        """
        if not self.dot_positions:
            return []

        # Get dot positions
        positions = np.array([(x, y) for x, y, _ in self.dot_positions])

        # Find bounding box
        min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
        min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])

        # Estimate grid spacing
        spacing = self.grid_structure.get("primary_spacing", 50)

        # Create dual grid points between dots
        dual_points = []

        # Grid spacing for dual grid (typically half the dot spacing)
        dual_spacing = spacing / 2

        # Create regular grid of dual points
        x_range = np.arange(min_x - spacing, max_x + spacing, dual_spacing)
        y_range = np.arange(min_y - spacing, max_y + spacing, dual_spacing)

        for x in x_range:
            for y in y_range:
                # Check if this point is between dots (not on dots)
                min_dist_to_dot = min(
                    math.sqrt((x - dx) ** 2 + (y - dy) ** 2)
                    for dx, dy, _ in self.dot_positions
                )

                if min_dist_to_dot > spacing * 0.3:  # Not too close to dots
                    dual_points.append((x, y))

        return dual_points

    def _classify_intersection_at_point(self, point: Tuple[float, float]) -> str:
        """
        Classify intersection type at dual grid point.

        Determines if curves crossing through this point represent
        'crossing' (lines pass through) or 'uncrossing' (curves around).
        """
        x, y = point

        # Check how many curves pass near this point
        curves_nearby = []
        threshold = self.grid_structure.get("primary_spacing", 50) * 0.3

        for i, curve in enumerate(self.curves):
            if len(curve) > 1:
                # Check if curve passes close to this point
                for curve_point in curve:
                    dist = math.sqrt(
                        (curve_point[0] - x) ** 2 + (curve_point[1] - y) ** 2
                    )
                    if dist < threshold:
                        curves_nearby.append(i)
                        break

        # Classification based on curve behavior
        if len(curves_nearby) >= 2:
            # Multiple curves intersect - determine if crossing or uncrossing
            return self._analyze_curve_intersection_type(point, curves_nearby)
        elif len(curves_nearby) == 1:
            return "single_curve"
        else:
            return "no_intersection"

    def _analyze_curve_intersection_type(
        self, point: Tuple[float, float], curve_indices: List[int]
    ) -> str:
        """
        Analyze whether curves cross or go around each other at intersection.

        Based on local curve direction and topology.
        """
        x, y = point

        # Get local directions of curves at intersection
        directions = []

        for curve_idx in curve_indices:
            curve = self.curves[curve_idx]

            # Find closest point on curve to intersection
            distances = [math.sqrt((px - x) ** 2 + (py - y) ** 2) for px, py in curve]
            closest_idx = np.argmin(distances)

            # Get local direction at closest point
            if 0 < closest_idx < len(curve) - 1:
                # Use surrounding points for direction
                prev_point = curve[closest_idx - 1]
                next_point = curve[closest_idx + 1]
                direction = np.array(next_point) - np.array(prev_point)
                direction = direction / np.linalg.norm(direction)  # Normalize
                directions.append(direction)

        if len(directions) >= 2:
            # Calculate angle between curve directions
            angle = math.degrees(
                math.acos(np.clip(np.dot(directions[0], directions[1]), -1, 1))
            )

            # If directions are nearly perpendicular, likely a crossing
            if 60 < angle < 120:
                return "crossing"
            else:
                return "uncrossing"

        return "uncertain"

    def analyze_symmetry_properties(self) -> Dict:
        """
        Analyze symmetry properties following research classification.

        Detects: 1-axial, 2-axial, 180° rotational, 90° rotational symmetries.
        Critical for identifying patterns suitable as auspicious motifs.
        """
        if not self.dot_positions:
            return {"error": "No pattern data available"}

        # Convert pattern to binary image for symmetry analysis
        pattern_image = self._render_pattern_to_image()

        symmetries = {
            "vertical_reflection": self._test_vertical_symmetry(pattern_image),
            "horizontal_reflection": self._test_horizontal_symmetry(pattern_image),
            "rotation_90": self._test_rotation_symmetry(pattern_image, 90),
            "rotation_180": self._test_rotation_symmetry(pattern_image, 180),
            "diagonal_reflection": self._test_diagonal_symmetry(pattern_image),
        }

        # Classify symmetry type following research categories
        symmetry_type = self._classify_symmetry_type(symmetries)

        self.symmetry_analysis = {
            "symmetries": symmetries,
            "symmetry_type": symmetry_type,
            "symmetry_score": self._calculate_symmetry_score(symmetries),
            "is_auspicious": symmetry_type
            in ["2_axial_180_rotational", "90_rotational", "1_axial"],
        }

        return self.symmetry_analysis

    def _render_pattern_to_image(self, size: int = 256) -> np.ndarray:
        """Render current pattern to binary image for symmetry analysis."""
        image = np.zeros((size, size), dtype=np.uint8)

        # Get pattern bounds
        if self.dot_positions:
            positions = np.array([(x, y) for x, y, _ in self.dot_positions])
            min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
            min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])
        else:
            return image

        # Scale factor to fit pattern in image
        if max_x > min_x and max_y > min_y:
            scale_x = (size - 20) / (max_x - min_x)
            scale_y = (size - 20) / (max_y - min_y)
            scale = min(scale_x, scale_y)
        else:
            scale = 1.0

        # Draw dots
        for x, y, r in self.dot_positions:
            img_x = int((x - min_x) * scale + 10)
            img_y = int((y - min_y) * scale + 10)
            img_r = max(2, int(r * scale))

            if 0 <= img_x < size and 0 <= img_y < size:
                cv2.circle(image, (img_x, img_y), img_r, 255, -1)

        # Draw curves
        for curve in self.curves:
            if len(curve) > 1:
                # Scale curve points
                scaled_curve = []
                for x, y in curve:
                    img_x = int((x - min_x) * scale + 10)
                    img_y = int((y - min_y) * scale + 10)
                    if 0 <= img_x < size and 0 <= img_y < size:
                        scaled_curve.append((img_x, img_y))

                if len(scaled_curve) > 1:
                    pts = np.array(scaled_curve, np.int32)
                    cv2.polylines(image, [pts], False, 255, 2)

        return image

    def _test_vertical_symmetry(
        self, image: np.ndarray, tolerance: float = 0.95
    ) -> bool:
        """Test for vertical reflection symmetry."""
        flipped = np.fliplr(image)
        similarity = np.sum(image == flipped) / image.size
        return similarity >= tolerance

    def _test_horizontal_symmetry(
        self, image: np.ndarray, tolerance: float = 0.95
    ) -> bool:
        """Test for horizontal reflection symmetry."""
        flipped = np.flipud(image)
        similarity = np.sum(image == flipped) / image.size
        return similarity >= tolerance

    def _test_rotation_symmetry(
        self, image: np.ndarray, angle: int, tolerance: float = 0.95
    ) -> bool:
        """Test for rotational symmetry at specified angle."""
        if angle == 90:
            rotated = np.rot90(image)
        elif angle == 180:
            rotated = np.rot90(image, 2)
        elif angle == 270:
            rotated = np.rot90(image, 3)
        else:
            # Use scipy for arbitrary angles
            rotated = ndimage.rotate(image, angle, reshape=False)

        similarity = np.sum(image == rotated) / image.size
        return similarity >= tolerance

    def _test_diagonal_symmetry(
        self, image: np.ndarray, tolerance: float = 0.95
    ) -> bool:
        """Test for diagonal reflection symmetry."""
        transposed = np.transpose(image)
        similarity = np.sum(image == transposed) / image.size
        return similarity >= tolerance

    def _classify_symmetry_type(self, symmetries: Dict) -> str:
        """Classify symmetry type following research categories."""
        v_sym = symmetries["vertical_reflection"]
        h_sym = symmetries["horizontal_reflection"]
        rot_90 = symmetries["rotation_90"]
        rot_180 = symmetries["rotation_180"]
        diag_sym = symmetries["diagonal_reflection"]

        if rot_90:
            return "90_rotational"
        elif v_sym and h_sym and rot_180:
            return "2_axial_180_rotational"
        elif rot_180:
            return "180_rotational"
        elif v_sym or h_sym or diag_sym:
            return "1_axial"
        else:
            return "asymmetric"

    def _calculate_symmetry_score(self, symmetries: Dict) -> float:
        """Calculate overall symmetry score (0-1)."""
        total_symmetries = sum(1 for sym in symmetries.values() if sym)
        max_symmetries = len(symmetries)
        return total_symmetries / max_symmetries

    def extract_structural_units(self) -> Dict:
        """
        Extract structural units following research methodology.

        Identifies recurring patterns and motifs that can be combined
        to generate larger Kolam patterns.
        """
        if not self.intersection_patterns:
            self.extract_intersection_patterns()

        # Extract 4-bit units (hexadecimal units from research)
        hex_units = self.intersection_patterns.get("hex_units", [])
        unit_patterns = {}

        # Analyze frequency of each hexadecimal unit (0-F)
        for i in range(16):
            unit_patterns[f"{i:X}"] = {
                "frequency": hex_units.count(i),
                "binary": f"{i:04b}",
                "crossing_pattern": [(i >> j) & 1 for j in range(3, -1, -1)],
            }

        # Find recurring motifs in hex pattern
        hex_pattern = self.intersection_patterns.get("hex_pattern", "")
        motifs = self._find_recurring_motifs(hex_pattern)

        # Analyze structural relationships
        structural_analysis = {
            "total_units": len(hex_units),
            "unique_units": len(set(hex_units)),
            "unit_diversity": len(set(hex_units)) / max(1, len(hex_units)),
            "most_common_unit": max(
                unit_patterns, key=lambda k: unit_patterns[k]["frequency"]
            )
            if unit_patterns
            else None,
            "recurring_motifs": motifs,
        }

        self.structural_units = {
            "unit_patterns": unit_patterns,
            "structural_analysis": structural_analysis,
            "hex_representation": hex_pattern,
        }

        return self.structural_units

    def _find_recurring_motifs(
        self, pattern: str, min_length: int = 2, min_frequency: int = 2
    ) -> Dict:
        """Find recurring subsequences in hexadecimal pattern."""
        motifs = {}

        for length in range(min_length, min(len(pattern) // 2 + 1, 6)):
            for start in range(len(pattern) - length + 1):
                motif = pattern[start : start + length]

                if motif in motifs:
                    motifs[motif]["frequency"] += 1
                    motifs[motif]["positions"].append(start)
                else:
                    motifs[motif] = {
                        "length": length,
                        "frequency": 1,
                        "positions": [start],
                    }

        # Filter by minimum frequency
        filtered_motifs = {
            motif: data
            for motif, data in motifs.items()
            if data["frequency"] >= min_frequency
        }

        return filtered_motifs

    def generate_grammar_rules(self) -> Dict:
        """
        Generate grammar rules for pattern reconstruction.

        Creates formal rules that can be used to generate new Kolam patterns
        following the same structural principles.
        """
        rules = {
            "grid_rules": self._extract_grid_rules(),
            "connection_rules": self._extract_connection_rules(),
            "symmetry_rules": self._extract_symmetry_rules(),
            "intersection_rules": self._extract_intersection_rules(),
            "aesthetic_rules": self._extract_aesthetic_rules(),
        }

        self.grammar_rules = rules
        return rules

    def _extract_grid_rules(self) -> Dict:
        """Extract rules about grid structure and dot placement."""
        grid_info = self.grid_structure

        return {
            "grid_type": grid_info.get("grid_type", "unknown"),
            "preferred_dimensions": grid_info.get("estimated_dimensions", (3, 3)),
            "spacing_ratio": 1.0,  # Normalized spacing
            "regularity_threshold": grid_info.get("regularity_score", 0.8),
            "generation_rule": f"Create {grid_info.get('grid_type', 'square')} grid with {grid_info.get('total_dots', 9)} dots",
        }

    def _extract_connection_rules(self) -> Dict:
        """Extract rules about how lines connect dots."""
        if not self.connectivity_graph:
            return {"error": "No connectivity data available"}

        # Analyze connection patterns
        adjacency = self.connectivity_graph.get("adjacency", {})

        # Calculate connection statistics
        connection_degrees = [len(neighbors) for neighbors in adjacency.values()]

        rules = {
            "max_connections_per_dot": max(connection_degrees)
            if connection_degrees
            else 0,
            "avg_connections_per_dot": np.mean(connection_degrees)
            if connection_degrees
            else 0,
            "connection_distribution": dict(Counter(connection_degrees)),
            "preferred_connection_angles": self._analyze_connection_angles(),
            "smoothness_constraint": True,  # Based on research Rule 5
        }

        return rules

    def _analyze_connection_angles(self) -> List[float]:
        """Analyze preferred angles for connections between dots."""
        if not self.dot_positions or len(self.dot_positions) < 2:
            return []

        angles = []
        positions = [(x, y) for x, y, _ in self.dot_positions]

        # Build adjacency from connectivity graph
        adjacency = self.connectivity_graph.get("adjacency", {})

        for node_id, neighbors in adjacency.items():
            if node_id.startswith("dot_"):
                try:
                    dot_idx = int(node_id.split("_")[1])
                    if dot_idx < len(positions):
                        pos = positions[dot_idx]

                        for neighbor_id in neighbors:
                            if neighbor_id.startswith("dot_"):
                                neighbor_idx = int(neighbor_id.split("_")[1])
                                if neighbor_idx < len(positions):
                                    neighbor_pos = positions[neighbor_idx]

                                    # Calculate angle
                                    dx = neighbor_pos[0] - pos[0]
                                    dy = neighbor_pos[1] - pos[1]
                                    angle = math.degrees(math.atan2(dy, dx))

                                    # Normalize to [0, 180) for symmetry
                                    if angle < 0:
                                        angle += 180

                                    angles.append(angle)
                except (IndexError, ValueError):
                    continue

        # Find dominant angles
        if angles:
            hist, bins = np.histogram(angles, bins=18, range=(0, 180))
            peak_threshold = np.max(hist) * 0.3

            dominant_angles = []
            for i in range(len(hist)):
                if hist[i] > peak_threshold:
                    angle = (bins[i] + bins[i + 1]) / 2
                    dominant_angles.append(angle)

            return dominant_angles

        return []

    def _extract_symmetry_rules(self) -> Dict:
        """Extract rules about symmetry preferences."""
        symmetry_info = self.symmetry_analysis

        rules = {
            "preferred_symmetries": [
                sym_type
                for sym_type, present in symmetry_info.get("symmetries", {}).items()
                if present
            ],
            "symmetry_type": symmetry_info.get("symmetry_type", "asymmetric"),
            "is_auspicious": symmetry_info.get("is_auspicious", False),
            "symmetry_score": symmetry_info.get("symmetry_score", 0.0),
            "symmetry_constraint": "Maintain symmetry during generation"
            if symmetry_info.get("symmetry_score", 0) > 0.7
            else None,
        }

        return rules

    def _extract_intersection_rules(self) -> Dict:
        """Extract rules about intersection patterns."""
        intersection_info = self.intersection_patterns

        if not intersection_info:
            return {"error": "No intersection data available"}

        unit_frequency = intersection_info.get("unit_frequency", {})
        hex_pattern = intersection_info.get("hex_pattern", "")

        # Calculate dominant units
        dominant_units = []
        if unit_frequency:
            max_freq = max(unit_frequency.values())
            dominant_units = [
                unit for unit, freq in unit_frequency.items() if freq >= max_freq * 0.5
            ]

        # Calculate crossing probability
        crossing_probability = self._calculate_crossing_probability()

        # Extract unit transition rules
        unit_transition_rules = self._extract_unit_transitions()

        rules = {
            "hex_pattern": hex_pattern,
            "dominant_units": dominant_units,
            "pattern_complexity": intersection_info.get("pattern_complexity", 0),
            "crossing_probability": crossing_probability,
            "unit_transition_rules": unit_transition_rules,
            "total_intersections": len(intersection_info.get("intersections", {})),
            "binary_sequence_length": len(intersection_info.get("binary_pattern", [])),
            "hex_unit_count": len(intersection_info.get("hex_units", [])),
            "unit_frequency_distribution": unit_frequency,
            "most_frequent_unit": max(unit_frequency, key=unit_frequency.get)
            if unit_frequency
            else None,
            "pattern_entropy": self._calculate_pattern_entropy(unit_frequency),
        }

        return rules

    def _calculate_crossing_probability(self) -> float:
        """Calculate the probability of crossings vs uncrossings in the pattern."""
        binary_pattern = self.intersection_patterns.get("binary_pattern", [])

        if not binary_pattern:
            return 0.0

        crossings = sum(binary_pattern)
        total = len(binary_pattern)

        return crossings / total if total > 0 else 0.0

    def _extract_unit_transitions(self) -> Dict:
        """Extract transition rules between hexadecimal units."""
        hex_units = self.intersection_patterns.get("hex_units", [])

        if len(hex_units) < 2:
            return {"error": "Insufficient units for transition analysis"}

        # Build transition matrix
        transitions = defaultdict(lambda: defaultdict(int))

        for i in range(len(hex_units) - 1):
            current_unit = hex_units[i]
            next_unit = hex_units[i + 1]
            transitions[current_unit][next_unit] += 1

        # Convert to probabilities
        transition_probabilities = {}
        for from_unit, to_dict in transitions.items():
            total_transitions = sum(to_dict.values())
            transition_probabilities[from_unit] = {
                to_unit: count / total_transitions for to_unit, count in to_dict.items()
            }

        # Find most likely transitions
        most_likely_transitions = {}
        for from_unit, probs in transition_probabilities.items():
            if probs:
                most_likely_to = max(probs, key=probs.get)
                most_likely_transitions[from_unit] = {
                    "to_unit": most_likely_to,
                    "probability": probs[most_likely_to],
                }

        return {
            "transition_matrix": dict(transitions),
            "transition_probabilities": transition_probabilities,
            "most_likely_transitions": most_likely_transitions,
            "unique_transitions": len(transitions),
        }

    def _calculate_pattern_entropy(self, unit_frequency: Dict) -> float:
        """Calculate entropy of the unit frequency distribution."""
        if not unit_frequency:
            return 0.0

        total = sum(unit_frequency.values())
        if total == 0:
            return 0.0

        # Calculate probabilities
        probs = [freq / total for freq in unit_frequency.values()]
        probs = [p for p in probs if p > 0]  # Remove zero probabilities

        if len(probs) == 0:
            return 0.0

        return -sum(p * math.log2(p) for p in probs)

    def _extract_aesthetic_rules(self) -> Dict:
        """
        Extract aesthetic rules based on research findings.

        Implements the 5 fundamental rules from research:
        1. Loop drawing lines, never trace same route
        2. All points must be enclosed by drawing lines
        3. Straight lines along 45° dual grid
        4. Arcs drawn surrounding points
        5. Smooth drawing lines, no right angles
        """
        aesthetic_rules = {
            "rule_1_loop_no_retrace": self._check_no_retrace_property(),
            "rule_2_all_points_enclosed": self._check_point_enclosure(),
            "rule_3_45_degree_lines": self._check_45_degree_constraint(),
            "rule_4_arcs_around_points": self._check_arc_constraint(),
            "rule_5_smooth_curves": self._check_smoothness_constraint(),
            "one_stroke_pattern": self._check_one_stroke_property(),
            "aesthetic_score": 0.0,
        }

        # Calculate overall aesthetic score
        rule_scores = []
        for rule_key, rule_value in aesthetic_rules.items():
            if rule_key.startswith("rule_") and isinstance(rule_value, dict):
                rule_scores.append(rule_value.get("score", 0.0))

        aesthetic_rules["aesthetic_score"] = (
            np.mean(rule_scores) if rule_scores else 0.0
        )

        return aesthetic_rules

    def _check_no_retrace_property(self) -> Dict:
        """Check if pattern follows Rule 1: no line retracing."""
        if not self.curves:
            return {"satisfied": False, "score": 0.0, "reason": "No curves available"}

        # Build graph from curves
        graph = nx.Graph()

        # Add edges from curves
        for curve in self.curves:
            if len(curve) > 1:
                for i in range(len(curve) - 1):
                    p1 = tuple(curve[i])
                    p2 = tuple(curve[i + 1])

                    # Check if edge already exists (potential retrace)
                    if graph.has_edge(p1, p2):
                        return {
                            "satisfied": False,
                            "score": 0.0,
                            "reason": "Found retraced edge",
                        }

                    graph.add_edge(p1, p2)

        return {"satisfied": True, "score": 1.0, "reason": "No edge retracing detected"}

    def _check_point_enclosure(self) -> Dict:
        """Check if pattern follows Rule 2: all points enclosed."""
        if not self.dot_positions or not self.curves:
            return {"satisfied": False, "score": 0.0, "reason": "Insufficient data"}

        enclosed_count = 0
        total_dots = len(self.dot_positions)

        for x, y, r in self.dot_positions:
            is_enclosed = self._is_point_enclosed((x, y), r)
            if is_enclosed:
                enclosed_count += 1

        enclosure_ratio = enclosed_count / total_dots if total_dots > 0 else 0.0

        return {
            "satisfied": enclosure_ratio >= 0.9,  # 90% threshold
            "score": enclosure_ratio,
            "enclosed_dots": enclosed_count,
            "total_dots": total_dots,
            "reason": f"Enclosed {enclosed_count}/{total_dots} dots",
        }

    def _is_point_enclosed(self, point: Tuple[float, float], radius: float) -> bool:
        """Check if a point is enclosed by the pattern curves."""
        x, y = point

        # Check if curves form a closed loop around the point
        # Simple implementation: check if point is within convex hull of nearby curve points
        nearby_points = []
        threshold = radius * 3  # Search radius

        for curve in self.curves:
            for cx, cy in curve:
                dist = math.sqrt((cx - x) ** 2 + (cy - y) ** 2)
                if dist <= threshold:
                    nearby_points.append((cx, cy))

        if len(nearby_points) < 3:
            return False

        # Use convex hull to approximate enclosure
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(nearby_points)

            # Check if point is inside convex hull (simplified check)
            hull_points = [nearby_points[i] for i in hull.vertices]
            return self._point_in_polygon((x, y), hull_points)
        except:
            return False

    def _point_in_polygon(
        self, point: Tuple[float, float], polygon: List[Tuple[float, float]]
    ) -> bool:
        """Check if point is inside polygon using ray casting algorithm."""
        x, y = point
        n = len(polygon)
        inside = False

        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    def _check_45_degree_constraint(self) -> Dict:
        """Check if pattern follows Rule 3: lines along 45° dual grid."""
        if not self.curves:
            return {"satisfied": False, "score": 0.0, "reason": "No curves available"}

        valid_angles = [0, 45, 90, 135, 180]  # Allowed angles in degrees
        tolerance = 15.0  # Degree tolerance

        total_segments = 0
        valid_segments = 0

        for curve in self.curves:
            if len(curve) > 1:
                for i in range(len(curve) - 1):
                    p1 = curve[i]
                    p2 = curve[i + 1]

                    # Calculate angle
                    dx = p2[0] - p1[0]
                    dy = p2[1] - p1[1]
                    angle = math.degrees(math.atan2(dy, dx))

                    # Normalize to [0, 180)
                    if angle < 0:
                        angle += 180

                    # Check if angle is close to valid angles
                    is_valid = any(
                        abs(angle - valid_angle) <= tolerance
                        for valid_angle in valid_angles
                    )

                    total_segments += 1
                    if is_valid:
                        valid_segments += 1

        compliance_ratio = (
            valid_segments / total_segments if total_segments > 0 else 0.0
        )

        return {
            "satisfied": compliance_ratio >= 0.8,  # 80% threshold
            "score": compliance_ratio,
            "valid_segments": valid_segments,
            "total_segments": total_segments,
            "reason": f"{valid_segments}/{total_segments} segments follow 45° constraint",
        }

    def _check_arc_constraint(self) -> Dict:
        """Check if pattern follows Rule 4: arcs around points."""
        if not self.dot_positions or not self.curves:
            return {"satisfied": False, "score": 0.0, "reason": "Insufficient data"}

        dots_with_arcs = 0
        total_dots = len(self.dot_positions)

        for x, y, r in self.dot_positions:
            has_surrounding_arc = self._has_surrounding_arc((x, y), r)
            if has_surrounding_arc:
                dots_with_arcs += 1

        arc_ratio = dots_with_arcs / total_dots if total_dots > 0 else 0.0

        return {
            "satisfied": arc_ratio >= 0.7,  # 70% threshold
            "score": arc_ratio,
            "dots_with_arcs": dots_with_arcs,
            "total_dots": total_dots,
            "reason": f"{dots_with_arcs}/{total_dots} dots have surrounding arcs",
        }

    def _has_surrounding_arc(
        self, dot_center: Tuple[float, float], dot_radius: float
    ) -> bool:
        """Check if a dot has curves forming arcs around it."""
        x, y = dot_center
        search_radius = dot_radius * 2.5  # Search within this radius

        surrounding_points = []

        for curve in self.curves:
            for cx, cy in curve:
                dist = math.sqrt((cx - x) ** 2 + (cy - y) ** 2)
                if (
                    dot_radius * 1.2 <= dist <= search_radius
                ):  # Around the dot, not on it
                    angle = math.atan2(cy - y, cx - x)
                    surrounding_points.append(angle)

        if len(surrounding_points) < 4:  # Need minimum points for arc detection
            return False

        # Check if points cover significant angular range (indicating arc)
        surrounding_points.sort()
        angular_coverage = 0

        for i in range(len(surrounding_points)):
            next_i = (i + 1) % len(surrounding_points)
            angle_diff = surrounding_points[next_i] - surrounding_points[i]
            if angle_diff < 0:
                angle_diff += 2 * math.pi
            angular_coverage += min(angle_diff, math.pi / 3)  # Cap individual segments

        # Consider it an arc if it covers at least 180 degrees
        return angular_coverage >= math.pi

    def _check_smoothness_constraint(self) -> Dict:
        """Check if pattern follows Rule 5: smooth curves, no right angles."""
        if not self.curves:
            return {"satisfied": False, "score": 0.0, "reason": "No curves available"}

        total_angles = 0
        smooth_angles = 0
        right_angle_threshold = 15.0  # Degrees tolerance around 90°

        for curve in self.curves:
            if len(curve) >= 3:
                for i in range(1, len(curve) - 1):
                    p1 = curve[i - 1]
                    p2 = curve[i]
                    p3 = curve[i + 1]

                    # Calculate angle between segments
                    v1 = (p1[0] - p2[0], p1[1] - p2[1])
                    v2 = (p3[0] - p2[0], p3[1] - p2[1])

                    # Calculate angle between vectors
                    dot_product = v1[0] * v2[0] + v1[1] * v2[1]
                    mag1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
                    mag2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

                    if mag1 > 0 and mag2 > 0:
                        cos_angle = dot_product / (mag1 * mag2)
                        cos_angle = max(-1, min(1, cos_angle))  # Clamp to valid range
                        angle = math.degrees(math.acos(cos_angle))

                        total_angles += 1

                        # Check if angle is NOT a right angle (smooth)
                        if not (
                            90 - right_angle_threshold
                            <= angle
                            <= 90 + right_angle_threshold
                        ):
                            smooth_angles += 1

        smoothness_ratio = smooth_angles / total_angles if total_angles > 0 else 0.0

        return {
            "satisfied": smoothness_ratio >= 0.85,  # 85% threshold
            "score": smoothness_ratio,
            "smooth_angles": smooth_angles,
            "total_angles": total_angles,
            "reason": f"{smooth_angles}/{total_angles} angles are smooth (non-right-angle)",
        }

    def _check_one_stroke_property(self) -> Dict:
        """
        Check if pattern is drawable in one stroke (Eulerian path).

        Based on research: one-stroke patterns are rare but structurally significant.
        """
        if not self.connectivity_graph:
            return {"satisfied": False, "score": 0.0, "reason": "No connectivity graph"}

        # Build networkx graph from connectivity
        G = nx.Graph()
        adjacency = self.connectivity_graph.get("adjacency", {})

        for node, neighbors in adjacency.items():
            for neighbor in neighbors:
                G.add_edge(node, neighbor)

        if len(G.nodes) == 0:
            return {"satisfied": False, "score": 0.0, "reason": "Empty graph"}

        # Check for Eulerian path existence
        # Eulerian path exists if graph is connected and has 0 or 2 odd-degree vertices
        if not nx.is_connected(G):
            return {
                "satisfied": False,
                "score": 0.0,
                "reason": "Graph is not connected",
                "connected_components": nx.number_connected_components(G),
            }

        # Count vertices with odd degree
        odd_degree_vertices = [node for node in G.nodes if G.degree[node] % 2 == 1]
        odd_count = len(odd_degree_vertices)

        # Eulerian path conditions
        if odd_count == 0:
            # Eulerian circuit (closed path)
            path_type = "eulerian_circuit"
            is_one_stroke = True
        elif odd_count == 2:
            # Eulerian path (open path)
            path_type = "eulerian_path"
            is_one_stroke = True
        else:
            # No Eulerian path
            path_type = "non_eulerian"
            is_one_stroke = False

        return {
            "satisfied": is_one_stroke,
            "score": 1.0 if is_one_stroke else 0.0,
            "path_type": path_type,
            "odd_degree_vertices": odd_count,
            "total_vertices": len(G.nodes),
            "total_edges": len(G.edges),
            "reason": f"Graph has {odd_count} odd-degree vertices ({'one-stroke' if is_one_stroke else 'multi-stroke'})",
        }

    def save_grammar_analysis(self, filepath: str) -> bool:
        """Save complete grammar analysis to JSON file."""
        try:
            analysis_data = {
                "grid_structure": self.grid_structure,
                "symmetry_analysis": self.symmetry_analysis,
                "intersection_patterns": self.intersection_patterns,
                "structural_units": self.structural_units,
                "grammar_rules": self.grammar_rules,
                "metadata": {
                    "total_dots": len(self.dot_positions),
                    "total_curves": len(self.curves),
                    "analysis_timestamp": time.time(),
                },
            }

            with open(filepath, "w") as f:
                json.dump(analysis_data, f, indent=2, default=str)

            return True
        except Exception as e:
            print(f"Error saving grammar analysis: {e}")
            return False

    def load_grammar_analysis(self, filepath: str) -> bool:
        """Load grammar analysis from JSON file."""
        try:
            with open(filepath, "r") as f:
                analysis_data = json.load(f)

            self.grid_structure = analysis_data.get("grid_structure", {})
            self.symmetry_analysis = analysis_data.get("symmetry_analysis", {})
            self.intersection_patterns = analysis_data.get("intersection_patterns", {})
            self.structural_units = analysis_data.get("structural_units", {})
            self.grammar_rules = analysis_data.get("grammar_rules", {})

            return True
        except Exception as e:
            print(f"Error loading grammar analysis: {e}")
            return False

    def get_pattern_summary(self) -> Dict:
        """Get a comprehensive summary of the pattern analysis."""
        return {
            "pattern_type": self.symmetry_analysis.get("symmetry_type", "unknown"),
            "grid_info": {
                "type": self.grid_structure.get("grid_type", "unknown"),
                "dimensions": self.grid_structure.get("estimated_dimensions", (0, 0)),
                "regularity": self.grid_structure.get("regularity_score", 0.0),
            },
            "complexity_metrics": {
                "total_dots": len(self.dot_positions),
                "total_curves": len(self.curves),
                "pattern_complexity": self.intersection_patterns.get(
                    "pattern_complexity", 0
                ),
                "unit_diversity": self.structural_units.get(
                    "structural_analysis", {}
                ).get("unit_diversity", 0.0),
            },
            "aesthetic_compliance": {
                "symmetry_score": self.symmetry_analysis.get("symmetry_score", 0.0),
                "is_auspicious": self.symmetry_analysis.get("is_auspicious", False),
                "aesthetic_score": self.grammar_rules.get("aesthetic_rules", {}).get(
                    "aesthetic_score", 0.0
                ),
                "one_stroke": self.grammar_rules.get("aesthetic_rules", {})
                .get("one_stroke_pattern", {})
                .get("satisfied", False),
            },
            "generation_readiness": all(
                [self.grid_structure, self.intersection_patterns, self.grammar_rules]
            ),
        }
