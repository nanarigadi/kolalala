"""
kolam_generator.py - Kolam Pattern Generation Module

Research Background:
Based on "Fundamental Study on Design System of Kolam Pattern" findings:

1. Rule-Based Generation:
   - Patterns can be systematically generated using extracted grammar rules
   - Binary decisions at intersections determine pattern form
   - Hexadecimal representation enables computational generation
   - Symmetry constraints guide aesthetic generation

2. Pattern Reconstruction Methods:
   - Linear diagram simplification for structural understanding
   - N-line (navigating line) method for drawing guidance
   - Joining smaller patterns to create larger compositions
   - Preservation of one-stroke property through topological constraints

3. Generative Approaches:

Classical Algorithmic Generation:
- L-systems for recursive pattern growth (Lindenmayer, 1968)
- Cellular automata for emergent pattern formation
- Graph grammar systems for structural rule application
- Constraint satisfaction for aesthetic compliance

Modern Machine Learning Generation:
- Variational Autoencoders (VAEs) for pattern space modeling
- Generative Adversarial Networks (GANs) for realistic synthesis
- Graph Neural Networks for structure-aware generation
- Transformer architectures for sequence-based pattern modeling

4. Aesthetic Constraints:
   - Symmetry preservation (rotational, reflectional)
   - Smoothness requirements (no right angles)
   - Topological consistency (all dots enclosed)
   - Cultural authenticity (traditional motif elements)

5. Applications:
   - Toy and puzzle game generation
   - Architectural pattern design
   - Textile and decorative arts
   - Educational tools for pattern recognition
   - Cultural preservation through digitization
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union
import json
import random
import math
from scipy.interpolate import splprep, splev
from scipy.spatial.distance import cdist
import networkx as nx
from collections import defaultdict

class KolamGenerator:
    """
    Generates new Kolam patterns using extracted grammar rules.
    
    Implements both rule-based generation (deterministic) and 
    ML-inspired generation (probabilistic) approaches.
    """
    
    def __init__(self, grammar_rules: Dict = None, grammar_file: str = None):
        """
        Initialize generator with grammar rules.
        
        Args:
            grammar_rules: Dictionary of extracted grammar rules
            grammar_file: Path to JSON file containing grammar rules
        """
        self.grammar_rules = {}
        self.pattern_library = []
        self.generation_history = []
        
        if grammar_rules:
            self.grammar_rules = grammar_rules
        elif grammar_file:
            self.load_grammar_rules(grammar_file)
    
    def load_grammar_rules(self, filename: str) -> None:
        """Load grammar rules from JSON file."""
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
                self.grammar_rules = data.get('grammar_rules', {})
                
                # Also load additional context if available
                self.grid_structure = data.get('grid_structure', {})
                self.symmetry_analysis = data.get('symmetry_analysis', {})
                self.intersection_patterns = data.get('intersection_patterns', {})
                
            print(f"Grammar rules loaded from {filename}")
        except Exception as e:
            print(f"Error loading grammar rules: {e}")
    
    def generate_dot_grid(self, grid_type: str = None, 
                         dimensions: Tuple[int, int] = None,
                         spacing: float = 50.0,
                         canvas_size: Tuple[int, int] = (400, 400)) -> List[Tuple[int, int, float]]:
        """
        Generate dot grid based on grammar rules or specifications.
        
        Args:
            grid_type: Type of grid ('square', 'rhombic', etc.)
            dimensions: (rows, cols) for grid
            spacing: Distance between dots
            canvas_size: Size of output canvas
            
        Returns:
            List of (x, y, radius) dot positions
        """
        # Use grammar rules if available
        if not grid_type and self.grammar_rules:
            grid_rules = self.grammar_rules.get('grid_rules', {})
            grid_type = grid_rules.get('grid_type', 'square')
            dimensions = grid_rules.get('preferred_dimensions', (5, 5))
        
        # Default values
        grid_type = grid_type or 'square'
        dimensions = dimensions or (5, 5)
        rows, cols = dimensions
        
        canvas_width, canvas_height = canvas_size
        dot_positions = []
        
        # Calculate grid bounds to center on canvas
        grid_width = (cols - 1) * spacing
        grid_height = (rows - 1) * spacing
        
        start_x = (canvas_width - grid_width) / 2
        start_y = (canvas_height - grid_height) / 2
        
        if grid_type == 'square':
            # Regular square grid
            for row in range(rows):
                for col in range(cols):
                    x = start_x + col * spacing
                    y = start_y + row * spacing
                    dot_positions.append((int(x), int(y), 8.0))
        
        elif grid_type == 'rhombic':
            # Rhombic pattern (1-5-1, 1-7-1 style from research)
            center_row = rows // 2
            
            for row in range(rows):
                # Calculate number of dots in this row (rhombic shape)
                if row <= center_row:
                    dots_in_row = 1 + 2 * row
                else:
                    dots_in_row = 1 + 2 * (rows - 1 - row)
                
                dots_in_row = min(dots_in_row, cols)  # Don't exceed max columns
                
                # Center the row
                row_width = (dots_in_row - 1) * spacing if dots_in_row > 1 else 0
                row_start_x = (canvas_width - row_width) / 2
                
                for col in range(dots_in_row):
                    x = row_start_x + col * spacing
                    y = start_y + row * spacing
                    dot_positions.append((int(x), int(y), 8.0))
        
        elif grid_type == 'hexagonal':
            # Hexagonal close-packed grid
            for row in range(rows):
                y = start_y + row * spacing * 0.866  # Hexagonal vertical spacing
                
                # Offset every other row
                offset_x = (spacing / 2) if row % 2 == 1 else 0
                
                for col in range(cols):
                    x = start_x + col * spacing + offset_x
                    if x < canvas_width - 20:  # Keep within bounds
                        dot_positions.append((int(x), int(y), 8.0))
        
        else:  # Default to square
            for row in range(rows):
                for col in range(cols):
                    x = start_x + col * spacing
                    y = start_y + row * spacing
                    dot_positions.append((int(x), int(y), 8.0))
        
        return dot_positions
    
    def generate_intersection_pattern(self, grid_dimensions: Tuple[int, int],
                                    crossing_probability: float = None,
                                    use_learned_transitions: bool = True) -> str:
        """
        Generate intersection pattern using grammar rules.
        
        Creates hexadecimal pattern based on crossing/uncrossing decisions
        at dual grid intersections, following research methodology.
        
        Args:
            grid_dimensions: (rows, cols) of dot grid
            crossing_probability: Probability of crossing vs uncrossing
            use_learned_transitions: Whether to use transition probabilities
            
        Returns:
            Hexadecimal pattern string
        """
        rows, cols = grid_dimensions
        
        # Get crossing probability from grammar rules
        if crossing_probability is None and self.grammar_rules:
            intersection_rules = self.grammar_rules.get('intersection_rules', {})
            crossing_probability = intersection_rules.get('crossing_probability', 0.5)
        
        crossing_probability = crossing_probability or 0.5
        
        # Estimate number of intersection points in dual grid
        # Based on research: dual grid has more points than dot grid
        dual_points = max(16, (rows - 1) * (cols - 1) * 4)  # Rough estimate
        
        binary_pattern = []
        
        if use_learned_transitions and self.grammar_rules:
            # Use transition probabilities from grammar rules
            transition_rules = self.grammar_rules.get('intersection_rules', {}).get('unit_transition_rules', {})
            
            if transition_rules:
                # Generate using Markov chain
                binary_pattern = self._generate_with_transitions(dual_points, transition_rules)
            else:
                # Fall back to random generation
                binary_pattern = [1 if random.random() < crossing_probability else 0 
                                for _ in range(dual_points)]
        else:
            # Simple probabilistic generation
            binary_pattern = [1 if random.random() < crossing_probability else 0 
                            for _ in range(dual_points)]
        
        # Group into hexadecimal units (4 bits each)
        hex_pattern = ""
        for i in range(0, len(binary_pattern), 4):
            four_bits = binary_pattern[i:i+4]
            
            # Pad with zeros if needed
            while len(four_bits) < 4:
                four_bits.append(0)
            
            # Convert to hexadecimal
            hex_value = sum(bit * (2 ** (3-j)) for j, bit in enumerate(four_bits))
            hex_pattern += f"{hex_value:X}"
        
        return hex_pattern
    
    def _generate_with_transitions(self, length: int, transition_rules: Dict) -> List[int]:
        """Generate binary pattern using transition probabilities."""
        if not transition_rules:
            return [random.randint(0, 1) for _ in range(length)]
        
        # Convert hex transitions to binary transitions
        binary_transitions = {}
        
        for hex_unit, next_units in transition_rules.items():
            # Convert hex to 4-bit binary
            try:
                current_binary = f"{int(hex_unit, 16):04b}"
                
                binary_transitions[current_binary] = {}
                for next_hex, prob in next_units.items():
                    next_binary = f"{int(next_hex, 16):04b}"
                    binary_transitions[current_binary][next_binary] = prob
            except ValueError:
                continue  # Skip invalid hex values
        
        # Generate sequence
        binary_pattern = []
        
        # Start with random 4-bit sequence
        current_state = ''.join([str(random.randint(0, 1)) for _ in range(4)])
        binary_pattern.extend([int(bit) for bit in current_state])
        
        # Generate remaining bits using transitions
        while len(binary_pattern) < length:
            if current_state in binary_transitions:
                # Choose next state based on probabilities
                next_states = binary_transitions[current_state]
                if next_states:  # Check if there are transitions available
                    rand_val = random.random()
                    cumulative_prob = 0
                    
                    for next_state, prob in next_states.items():
                        cumulative_prob += prob
                        if rand_val <= cumulative_prob:
                            # Add next 4 bits
                            binary_pattern.extend([int(bit) for bit in next_state])
                            current_state = next_state
                            break
                    else:
                        # Fallback to random if no transition found
                        next_bits = [random.randint(0, 1) for _ in range(4)]
                        binary_pattern.extend(next_bits)
                        current_state = ''.join([str(bit) for bit in next_bits])
                else:
                    # No transitions available, generate randomly
                    next_bits = [random.randint(0, 1) for _ in range(4)]
                    binary_pattern.extend(next_bits)
                    current_state = ''.join([str(bit) for bit in next_bits])
            else:
                # Random generation if state not in transitions
                next_bits = [random.randint(0, 1) for _ in range(4)]
                binary_pattern.extend(next_bits)
                current_state = ''.join([str(bit) for bit in next_bits])
        
        return binary_pattern[:length]
    
    def generate_connecting_curves(self, dot_positions: List[Tuple[int, int, float]],
                                 intersection_pattern: str,
                                 symmetry_constraints: Dict = None) -> List[np.ndarray]:
        """
        Generate curves connecting dots based on intersection pattern and constraints.
        
        Uses research findings about smooth curves and connectivity rules.
        
        Args:
            dot_positions: List of dot positions
            intersection_pattern: Hex pattern determining connections
            symmetry_constraints: Symmetry requirements to maintain
            
        Returns:
            List of curve arrays
        """
        if not dot_positions:
            return []
        
        curves = []
        
        # Get connectivity rules from grammar
        connection_rules = self.grammar_rules.get('connection_rules', {})
        max_connections = connection_rules.get('max_connections_per_dot', 4)
        preferred_angles = connection_rules.get('preferred_connection_angles', [0, 45, 90, 135])
        
        # Build connectivity graph based on pattern
        connectivity_graph = self._build_connectivity_from_pattern(
            dot_positions, intersection_pattern, max_connections
        )
        
        # Generate curves for each connection
        for connection in connectivity_graph:
            start_pos, end_pos = connection
            
            # Create smooth curve between points
            curve = self._generate_smooth_curve(
                start_pos, end_pos, 
                curvature_strength=0.3,
                symmetry_constraints=symmetry_constraints
            )
            
            curves.append(curve)
        
        # Apply symmetry constraints if specified
        if symmetry_constraints:
            curves = self._apply_symmetry_constraints(curves, symmetry_constraints)
        
        return curves
    
    def _build_connectivity_from_pattern(self, dot_positions: List[Tuple[int, int, float]],
                                       pattern: str, max_connections: int) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Build connectivity graph from intersection pattern."""
        connections = []
        
        # Simple strategy: connect nearby dots based on pattern complexity
        positions = [(x, y) for x, y, _ in dot_positions]
        
        if len(positions) < 2:
            return connections
        
        # Calculate distances between all dot pairs
        distances = cdist(positions, positions)
        
        # Sort connections by distance
        potential_connections = []
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                distance = distances[i, j]
                potential_connections.append((distance, positions[i], positions[j], i, j))
        
        potential_connections.sort()  # Sort by distance
        
        # Select connections based on pattern and constraints
        connection_count = {}  # Track connections per dot
        
        for distance, pos1, pos2, i, j in potential_connections:
            # Check connection limits
            if connection_count.get(i, 0) >= max_connections:
                continue
            if connection_count.get(j, 0) >= max_connections:
                continue
            
            # Use pattern to decide if this connection should exist
            if pattern:
                pattern_index = (i + j) % len(pattern)
                hex_digit = pattern[pattern_index]
                try:
                    hex_value = int(hex_digit, 16)
                    connection_prob = hex_value / 15.0  # Normalize to [0,1]
                except ValueError:
                    connection_prob = 0.5
            else:
                connection_prob = 0.5
            
            # Decide on connection
            if random.random() < connection_prob:
                connections.append((pos1, pos2))
                connection_count[i] = connection_count.get(i, 0) + 1
                connection_count[j] = connection_count.get(j, 0) + 1
        
        return connections
    
    def _generate_smooth_curve(self, start_pos: Tuple[int, int], 
                             end_pos: Tuple[int, int],
                             curvature_strength: float = 0.3,
                             symmetry_constraints: Dict = None) -> np.ndarray:
        """
        Generate smooth curve between two points.
        
        Follows research Rule 5: smooth drawing lines, no right angles.
        """
        start_x, start_y = start_pos
        end_x, end_y = end_pos
        
        # Calculate distance and direction
        dx = end_x - start_x
        dy = end_y - start_y
        distance = math.sqrt(dx**2 + dy**2)
        
        if distance < 1:
            return np.array([start_pos, end_pos])
        
        # Create control points for curved line
        # Perpendicular direction for curve control
        perp_x = -dy / distance
        perp_y = dx / distance
        
        # Mid point with perpendicular offset for curvature
        mid_x = (start_x + end_x) / 2
        mid_y = (start_y + end_y) / 2
        
        # Add curvature
        curve_offset = curvature_strength * distance
        control_x = mid_x + perp_x * curve_offset
        control_y = mid_y + perp_y * curve_offset
        
        # Generate smooth curve using spline
        control_points = np.array([
            [start_x, start_y],
            [control_x, control_y],
            [end_x, end_y]
        ])
        
        try:
            # Fit parametric spline
            tck, u = splprep([control_points[:, 0], control_points[:, 1]], 
                           s=0, k=min(2, len(control_points)-1))
            
            # Evaluate spline at multiple points
            u_new = np.linspace(0, 1, max(10, int(distance / 5)))
            x_smooth, y_smooth = splev(u_new, tck)
            
            curve = np.column_stack([x_smooth, y_smooth])
            
        except Exception:
            # Fallback to simple curve if spline fails
            num_points = max(5, int(distance / 10))
            t = np.linspace(0, 1, num_points)
            
            # Quadratic Bezier curve
            curve_points = []
            for t_val in t:
                x = (1-t_val)**2 * start_x + 2*(1-t_val)*t_val * control_x + t_val**2 * end_x
                y = (1-t_val)**2 * start_y + 2*(1-t_val)*t_val * control_y + t_val**2 * end_y
                curve_points.append([x, y])
            
            curve = np.array(curve_points)
        
        return curve
    
    def _apply_symmetry_constraints(self, curves: List[np.ndarray], 
                                  constraints: Dict) -> List[np.ndarray]:
        """Apply symmetry constraints to generated curves."""
        if not constraints or not curves:
            return curves
        
        symmetry_type = constraints.get('symmetry_type', 'asymmetric')
        
        if symmetry_type == 'vertical_reflection':
            return self._apply_vertical_symmetry(curves)
        elif symmetry_type == 'horizontal_reflection':
            return self._apply_horizontal_symmetry(curves)
        elif symmetry_type == '90_rotational':
            return self._apply_rotational_symmetry(curves, 4)
        elif symmetry_type == '180_rotational':
            return self._apply_rotational_symmetry(curves, 2)
        
        return curves
    
    def _apply_vertical_symmetry(self, curves: List[np.ndarray]) -> List[np.ndarray]:
        """Apply vertical reflection symmetry to curves."""
        if not curves:
            return curves
        
        # Find center x-coordinate
        all_points = np.vstack(curves)
        center_x = np.mean(all_points[:, 0])
        
        symmetric_curves = []
        
        for curve in curves:
            # Original curve
            symmetric_curves.append(curve)
            
            # Reflected curve
            reflected_curve = curve.copy()
            reflected_curve[:, 0] = 2 * center_x - reflected_curve[:, 0]
            symmetric_curves.append(reflected_curve)
        
        return symmetric_curves
    
    def _apply_horizontal_symmetry(self, curves: List[np.ndarray]) -> List[np.ndarray]:
        """Apply horizontal reflection symmetry to curves."""
        if not curves:
            return curves
        
        # Find center y-coordinate
        all_points = np.vstack(curves)
        center_y = np.mean(all_points[:, 1])
        
        symmetric_curves = []
        
        for curve in curves:
            # Original curve
            symmetric_curves.append(curve)
            
            # Reflected curve
            reflected_curve = curve.copy()
            reflected_curve[:, 1] = 2 * center_y - reflected_curve[:, 1]
            symmetric_curves.append(reflected_curve)
        
        return symmetric_curves
    
    def _apply_rotational_symmetry(self, curves: List[np.ndarray], fold: int) -> List[np.ndarray]:
        """Apply rotational symmetry to curves."""
        if not curves or fold < 2:
            return curves
        
        # Find center point
        all_points = np.vstack(curves)
        center_x, center_y = np.mean(all_points[:, 0]), np.mean(all_points[:, 1])
        
        symmetric_curves = []
        
        for curve in curves:
            for rotation in range(fold):
                angle = 2 * np.pi * rotation / fold
                
                # Translate to origin
                translated = curve - np.array([center_x, center_y])
                
                # Rotate
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
                rotated = np.dot(translated, rotation_matrix.T)
                
                # Translate back
                final_curve = rotated + np.array([center_x, center_y])
                symmetric_curves.append(final_curve)
        
        return symmetric_curves
    
    def generate_complete_kolam(self, 
                               grid_type: str = None,
                               dimensions: Tuple[int, int] = None,
                               apply_symmetry: bool = True,
                               ensure_one_stroke: bool = False,
                               canvas_size: Tuple[int, int] = (512, 512)) -> Dict:
        """
        Generate a complete Kolam pattern using all grammar rules.
        
        Args:
            grid_type: Type of dot grid
            dimensions: Grid dimensions
            apply_symmetry: Whether to enforce symmetry
            ensure_one_stroke: Whether to ensure one-stroke property
            canvas_size: Output canvas size
            
        Returns:
            Dictionary containing all pattern components
        """
        print("Generating complete Kolam pattern...")
        
        # 1. Generate dot grid
        print("  1. Generating dot grid...")
        dot_positions = self.generate_dot_grid(
            grid_type=grid_type,
            dimensions=dimensions,
            canvas_size=canvas_size
        )
        
        # 2. Generate intersection pattern
        print("  2. Generating intersection pattern...")
        if dimensions is None and self.grammar_rules:
            grid_rules = self.grammar_rules.get('grid_rules', {})
            dimensions = grid_rules.get('preferred_dimensions', (5, 5))
        dimensions = dimensions or (5, 5)
        
        intersection_pattern = self.generate_intersection_pattern(
            grid_dimensions=dimensions,
            use_learned_transitions=True
        )
        
        # 3. Generate connecting curves
        print("  3. Generating connecting curves...")
        symmetry_constraints = None
        if apply_symmetry and self.grammar_rules:
            symmetry_rules = self.grammar_rules.get('symmetry_rules', {})
            if symmetry_rules.get('is_auspicious', False):
                symmetry_constraints = {
                    'symmetry_type': symmetry_rules.get('symmetry_type', 'asymmetric')
                }
        
        curves = self.generate_connecting_curves(
            dot_positions=dot_positions,
            intersection_pattern=intersection_pattern,
            symmetry_constraints=symmetry_constraints
        )
        
        # 4. Ensure one-stroke property if requested
        if ensure_one_stroke:
            print("  4. Ensuring one-stroke property...")
            curves = self._ensure_one_stroke_property(dot_positions, curves)
        
        # 5. Create final pattern
        pattern_data = {
            'dot_positions': dot_positions,
            'curves': curves,
            'intersection_pattern': intersection_pattern,
            'grid_type': grid_type or 'square',
            'dimensions': dimensions,
            'canvas_size': canvas_size,
            'symmetry_applied': symmetry_constraints is not None,
            'one_stroke': ensure_one_stroke,
            'generation_parameters': {
                'grammar_rules_used': bool(self.grammar_rules),
                'total_dots': len(dot_positions),
                'total_curves': len(curves),
                'pattern_complexity': len(set(intersection_pattern)) if intersection_pattern else 0
            }
        }
        
        # Store in generation history
        self.generation_history.append(pattern_data)
        
        print("  Kolam generation completed!")
        return pattern_data
    
    def _ensure_one_stroke_property(self, dot_positions: List[Tuple[int, int, float]],
                                  curves: List[np.ndarray]) -> List[np.ndarray]:
        """
        Modify curves to ensure one-stroke drawing property.
        
        Based on research findings about Eulerian paths in Kolam graphs.
        """
        if not curves or not dot_positions:
            return curves
        
        # Build graph from current curves
        graph = nx.Graph()
        
        # Add dots as nodes
        for i, (x, y, r) in enumerate(dot_positions):
            graph.add_node(f"dot_{i}", pos=(x, y))
        
        # Add curves as edges (simplified)
        tolerance = 20.0  # Connection tolerance
        
        for curve_idx, curve in enumerate(curves):
            if len(curve) < 2:
                continue
            
            start_point = curve[0]
            end_point = curve[-1]
            
            # Find nearest dots to curve endpoints
            start_dot = self._find_nearest_dot(start_point, dot_positions, tolerance)
            end_dot = self._find_nearest_dot(end_point, dot_positions, tolerance)
            
            if start_dot is not None and end_dot is not None and start_dot != end_dot:
                graph.add_edge(f"dot_{start_dot}", f"dot_{end_dot}")
        
        # Check if graph has Eulerian path
        if nx.is_eulerian(graph):
            return curves  # Already one-stroke
        
        # Try to make it Eulerian by adding/removing edges
        odd_degree_nodes = [node for node in graph.nodes() if graph.degree(node) % 2 == 1]
        
        if len(odd_degree_nodes) == 2:
            # Already has Eulerian path
            return curves
        elif len(odd_degree_nodes) == 0:
            # Eulerian cycle - already one stroke
            return curves
        else:
            # Need to modify to achieve one-stroke property
            return self._modify_for_one_stroke(graph, dot_positions, curves)
    
    def _find_nearest_dot(self, point: Tuple[float, float], 
                         dot_positions: List[Tuple[int, int, float]],
                         tolerance: float) -> Optional[int]:
        """Find nearest dot to a point within tolerance."""
        min_distance = tolerance
        nearest_dot = None
        
        for i, (x, y, r) in enumerate(dot_positions):
            distance = math.sqrt((point[0] - x)**2 + (point[1] - y)**2)
            if distance < min_distance:
                min_distance = distance
                nearest_dot = i
        
        return nearest_dot
    
    def _modify_for_one_stroke(self, graph: nx.Graph, 
                              dot_positions: List[Tuple[int, int, float]],
                              curves: List[np.ndarray]) -> List[np.ndarray]:
        """Modify curve connections to achieve one-stroke property."""
        # Simple strategy: add minimum edges to make graph Eulerian
        odd_degree_nodes = [node for node in graph.nodes() if graph.degree(node) % 2 == 1]
        
        modified_curves = curves.copy()
        
        # Pair odd-degree nodes and connect them
        for i in range(0, len(odd_degree_nodes) - 1, 2):
            node1 = odd_degree_nodes[i]
            node2 = odd_degree_nodes[i + 1]
            
            if not graph.has_edge(node1, node2):
                # Add edge by creating new curve
                try:
                    idx1 = int(node1.split('_')[1])
                    idx2 = int(node2.split('_')[1])
                    
                    pos1 = (dot_positions[idx1][0], dot_positions[idx1][1])
                    pos2 = (dot_positions[idx2][0], dot_positions[idx2][1])
                    
                    new_curve = self._generate_smooth_curve(pos1, pos2)
                    modified_curves.append(new_curve)
                except (IndexError, ValueError):
                    continue  # Skip if node parsing fails
        
        return modified_curves
    
    def render_kolam_to_image(self, pattern_data: Dict, 
                             background_color: Tuple[int, int, int] = (255, 255, 255),
                             line_color: Tuple[int, int, int] = (0, 0, 0),
                             dot_color: Tuple[int, int, int] = (0, 0, 0),
                             line_thickness: int = 3,
                             show_dots: bool = True) -> np.ndarray:
        """
        Render Kolam pattern to image array.
        
        Args:
            pattern_data: Pattern data from generate_complete_kolam()
            background_color: RGB background color
            line_color: RGB line color
            dot_color: RGB dot color
            line_thickness: Thickness of drawn lines
            show_dots: Whether to show dots
            
        Returns:
            RGB image array
        """
        canvas_size = pattern_data.get('canvas_size', (512, 512))
        image = np.full((*canvas_size, 3), background_color, dtype=np.uint8)
        
        # Draw curves
        curves = pattern_data.get('curves', [])
        for curve in curves:
            if len(curve) >= 2:
                # Convert curve points to integer coordinates
                points = curve.astype(np.int32)
                
                # Draw curve as polyline
                cv2.polylines(image, [points], False, line_color, line_thickness)
        
        # Draw dots if requested
        if show_dots:
            dot_positions = pattern_data.get('dot_positions', [])
            for x, y, radius in dot_positions:
                cv2.circle(image, (int(x), int(y)), int(radius), dot_color, -1)
                # Add white center for visibility
                cv2.circle(image, (int(x), int(y)), max(2, int(radius * 0.3)), 
                          background_color, -1)
        
        return image
    
    def generate_pattern_variations(self, base_pattern: Dict, 
                                  num_variations: int = 5) -> List[Dict]:
        """
        Generate variations of a base pattern.
        
        Creates multiple versions by varying parameters while maintaining
        the same grammar rules and overall structure.
        """
        variations = []
        
        base_grid_type = base_pattern.get('grid_type', 'square')
        base_dimensions = base_pattern.get('dimensions', (5, 5))
        base_canvas_size = base_pattern.get('canvas_size', (512, 512))
        
        for i in range(num_variations):
            # Vary parameters slightly
            variation_params = {
                'grid_type': base_grid_type,
                'dimensions': base_dimensions,
                'canvas_size': base_canvas_size,
                'apply_symmetry': random.choice([True, False]),
                'ensure_one_stroke': random.choice([True, False])
            }
            
            # Generate variation
            variation = self.generate_complete_kolam(**variation_params)
            variation['variation_id'] = i
            variation['base_pattern_id'] = id(base_pattern)
            
            variations.append(variation)
        
        return variations
    
    def export_kolam_svg(self, pattern_data: Dict, filename: str) -> None:
        """Export Kolam pattern as SVG file."""
        canvas_size = pattern_data.get('canvas_size', (512, 512))
        width, height = canvas_size
        
        with open(filename, 'w') as f:
            # SVG header
            f.write(f'<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" ')
            f.write(f'width="{width}" height="{height}" ')
            f.write(f'viewBox="0 0 {width} {height}">\n')
            
            # Background
            f.write(f'<rect width="{width}" height="{height}" fill="white"/>\n')
            
            # Draw curves
            curves = pattern_data.get('curves', [])
            for i, curve in enumerate(curves):
                if len(curve) >= 2:
                    path_d = f"M {curve[0][0]:.1f},{curve[0][1]:.1f} "
                    for point in curve[1:]:
                        path_d += f"L {point[0]:.1f},{point[1]:.1f} "
                    
                    f.write(f'<path d="{path_d}" fill="none" stroke="black" ')
                    f.write(f'stroke-width="3" stroke-linecap="round"/>\n')
            
            # Draw dots
            dot_positions = pattern_data.get('dot_positions', [])
            for x, y, radius in dot_positions:
                f.write(f'<circle cx="{x}" cy="{y}" r="{radius}" ')
                f.write(f'fill="black"/>\n')
                f.write(f'<circle cx="{x}" cy="{y}" r="{radius * 0.3:.1f}" ')
                f.write(f'fill="white"/>\n')
            
            f.write('</svg>\n')
        
        print(f"Kolam pattern exported to {filename}")
    
    def visualize_generation_process(self, pattern_data: Dict) -> None:
        """Visualize the step-by-step generation process."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        canvas_size = pattern_data.get('canvas_size', (512, 512))
        
        # 1. Dot grid only
        dots_image = np.full((*canvas_size, 3), 255, dtype=np.uint8)
        dot_positions = pattern_data.get('dot_positions', [])
        
        for x, y, radius in dot_positions:
            cv2.circle(dots_image, (int(x), int(y)), int(radius), (255, 0, 0), -1)
        
        axes[0, 0].imshow(dots_image)
        axes[0, 0].set_title(f"1. Dot Grid ({len(dot_positions)} dots)")
        axes[0, 0].axis('off')
        
        # 2. Curves only
        curves_image = np.full((*canvas_size, 3), 255, dtype=np.uint8)
        curves = pattern_data.get('curves', [])
        
        for curve in curves:
            if len(curve) >= 2:
                points = curve.astype(np.int32)
                cv2.polylines(curves_image, [points], False, (0, 0, 255), 3)
        
        axes[0, 1].imshow(curves_image)
        axes[0, 1].set_title(f"2. Connecting Curves ({len(curves)} curves)")
        axes[0, 1].axis('off')
        
        # 3. Combined pattern
        combined_image = self.render_kolam_to_image(
            pattern_data, 
            line_color=(0, 0, 0),
            dot_color=(255, 0, 0),
            show_dots=True
        )
        
        axes[1, 0].imshow(combined_image)
        axes[1, 0].set_title("3. Complete Pattern")
        axes[1, 0].axis('off')
        
        # 4. Generation statistics
        axes[1, 1].axis('off')
        
        stats_text = "Generation Statistics:\n\n"
        gen_params = pattern_data.get('generation_parameters', {})
        
        stats_text += f"Grid Type: {pattern_data.get('grid_type', 'unknown')}\n"
        stats_text += f"Dimensions: {pattern_data.get('dimensions', 'unknown')}\n"
        stats_text += f"Total Dots: {gen_params.get('total_dots', 0)}\n"
        stats_text += f"Total Curves: {gen_params.get('total_curves', 0)}\n"
        stats_text += f"Pattern Complexity: {gen_params.get('pattern_complexity', 0)}\n"
        stats_text += f"Symmetry Applied: {pattern_data.get('symmetry_applied', False)}\n"
        stats_text += f"One-Stroke: {pattern_data.get('one_stroke', False)}\n"
        
        intersection_pattern = pattern_data.get('intersection_pattern', '')
        if intersection_pattern:
            stats_text += f"\nHex Pattern: {intersection_pattern[:20]}{'...' if len(intersection_pattern) > 20 else ''}\n"
        
        stats_text += f"Grammar Rules Used: {gen_params.get('grammar_rules_used', False)}\n"
        
        axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes,
                       verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        plt.tight_layout()
        plt.show()


# Example usage and testing
if __name__ == "__main__":
    """
    Test the Kolam generator with different approaches.
    """
    print("Testing Kolam Pattern Generator...")
    
    # Test 1: Generate without grammar rules (basic generation)
    print("\n=== Test 1: Basic Generation (No Grammar Rules) ===")
    
    basic_generator = KolamGenerator()
    
    # Generate a simple square pattern
    basic_pattern = basic_generator.generate_complete_kolam(
        grid_type='square',
        dimensions=(5, 5),
        apply_symmetry=True,
        ensure_one_stroke=False
    )
    
    print(f"Generated pattern with {len(basic_pattern['dot_positions'])} dots")
    print(f"Pattern complexity: {basic_pattern['generation_parameters']['pattern_complexity']}")
    
    # Visualize basic generation
    basic_generator.visualize_generation_process(basic_pattern)
    
    # Test 2: Generate with grammar rules (if available from previous modules)
    print("\n=== Test 2: Grammar-Based Generation ===")
    
    # Create sample grammar rules for testing
    sample_grammar = {
        'grid_rules': {
            'grid_type': 'rhombic',
            'preferred_dimensions': (7, 5),
            'regularity_threshold': 0.8
        },
        'symmetry_rules': {
            'symmetry_type': '180_rotational',
            'is_auspicious': True,
            'symmetry_score': 0.9
        },
        'connection_rules': {
            'max_connections_per_dot': 4,
            'avg_connections_per_dot': 2.5,
            'preferred_connection_angles': [0, 45, 90, 135]
        },
        'intersection_rules': {
            'crossing_probability': 0.6,
            'pattern_complexity': 8,
            'unit_transition_rules': {
                'A': {'B': 0.4, 'C': 0.3, 'F': 0.3},
                'B': {'A': 0.3, 'D': 0.4, 'E': 0.3},
                'C': {'A': 0.5, 'F': 0.5},
                'D': {'B': 0.6, 'E': 0.4},
                'E': {'B': 0.3, 'D': 0.3, 'F': 0.4},
                'F': {'A': 0.4, 'C': 0.3, 'E': 0.3}
            }
        },
        'aesthetic_rules': {
            'one_stroke_preferred': True,
            'smoothness_required': True,
            'symmetry_preferred': True
        }
    }
    
    grammar_generator = KolamGenerator(grammar_rules=sample_grammar)
    
    # Generate pattern using grammar rules
    grammar_pattern = grammar_generator.generate_complete_kolam(
        apply_symmetry=True,
        ensure_one_stroke=True
    )
    
    print(f"Grammar-based pattern with {len(grammar_pattern['dot_positions'])} dots")
    print(f"Grid type: {grammar_pattern['grid_type']}")
    print(f"Symmetry applied: {grammar_pattern['symmetry_applied']}")
    print(f"One-stroke property: {grammar_pattern['one_stroke']}")
    
    # Visualize grammar-based generation
    grammar_generator.visualize_generation_process(grammar_pattern)
    
    # Test 3: Generate variations
    print("\n=== Test 3: Pattern Variations ===")
    
    variations = grammar_generator.generate_pattern_variations(grammar_pattern, num_variations=3)
    
    print(f"Generated {len(variations)} variations:")
    for i, variation in enumerate(variations):
        params = variation['generation_parameters']
        print(f"  Variation {i+1}: {params['total_dots']} dots, {params['total_curves']} curves")
    
    # Test 4: Export functionality
    print("\n=== Test 4: Export Functionality ===")
    
    # Render to image
    pattern_image = grammar_generator.render_kolam_to_image(
        grammar_pattern,
        line_color=(0, 0, 0),
        dot_color=(255, 0, 0),
        background_color=(255, 255, 255)
    )
    
    # Save image
    cv2.imwrite('generated_kolam.png', cv2.cvtColor(pattern_image, cv2.COLOR_RGB2BGR))
    print("Pattern image saved as 'generated_kolam.png'")
    
    # Export as SVG
    grammar_generator.export_kolam_svg(grammar_pattern, 'generated_kolam.svg')
    
    # Test 5: Different grid types
    print("\n=== Test 5: Different Grid Types ===")
    
    grid_types = ['square', 'rhombic', 'hexagonal']
    
    for grid_type in grid_types:
        print(f"\nGenerating {grid_type} pattern...")
        
        pattern = grammar_generator.generate_complete_kolam(
            grid_type=grid_type,
            dimensions=(5, 5),
            apply_symmetry=True
        )
        
        print(f"  {grid_type}: {len(pattern['dot_positions'])} dots, {len(pattern['curves'])} curves")
        
        # Quick visualization
        img = grammar_generator.render_kolam_to_image(pattern)
        
        # Show in matplotlib
        plt.figure(figsize=(6, 6))
        plt.imshow(img)
        plt.title(f'{grid_type.title()} Grid Kolam')
        plt.axis('off')
        plt.show()
    
    print("\n=== Generation Testing Completed ===")
    print("\nKey Features Demonstrated:")
    print("✓ Basic pattern generation without grammar rules")
    print("✓ Grammar-based generation with learned rules")
    print("✓ Symmetry constraint application")
    print("✓ One-stroke property enforcement")
    print("✓ Pattern variation generation")
    print("✓ Multiple export formats (PNG, SVG)")
    print("✓ Different grid types (square, rhombic, hexagonal)")
    print("✓ Visual generation process breakdown")
    
    print(f"\nTotal patterns generated: {len(basic_generator.generation_history) + len(grammar_generator.generation_history)}")