"""
dot_detector.py - Kolam Dot (Pulli) Detection Module

Research Background:
Classical Computer Vision Approaches:
1. Hough Circle Transform (Duda & Hart, 1972) - detects circular shapes in images
2. Blob Detection (Lindeberg, 1998) - finds regions that differ in brightness/color
3. Template Matching (Brunelli, 2009) - cross-correlation for known shapes
4. Contour Analysis (Suzuki & Abe, 1985) - boundary detection and shape analysis

Modern Deep Learning Approaches:
1. Object Detection: YOLO, R-CNN for dot localization (Redmon et al., 2016)
2. Keypoint Detection: Similar to pose estimation but for pattern anchors
3. Semantic Segmentation: UNet, DeepLab for pixel-wise dot classification
4. Point Cloud Analysis: Treating dots as 2D point sets (Qi et al., 2017)

Kolam-Specific Challenges:
- Dots are structural anchors in regular grid patterns (as per research paper)
- Must maintain geometric relationships for pattern reconstruction
- Varying sizes due to perspective and artistic variation
- Sometimes partially occluded by connecting lines

Grid Structure Analysis:
Based on the research paper, Kolam dots follow regular grid patterns:
- Square grids: 3×3, 5×5, etc.
- Rhombic arrangements: 1-5-1, 1-7-1 patterns
- Grid spacing determines overall pattern complexity
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict, Union
from sklearn.cluster import DBSCAN, KMeans
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
import math
import logging
import json
import warnings
from pathlib import Path


class DotDetectionResult:
    """Class to encapsulate dot detection results with confidence scores"""

    def __init__(
        self,
        x: int,
        y: int,
        radius: float,
        confidence: float = 1.0,
        method: str = "unknown",
        properties: Optional[Dict] = None,
    ):
        self.x = x
        self.y = y
        self.radius = radius
        self.confidence = confidence
        self.method = method
        self.properties = properties or {}

    def to_tuple(self) -> Tuple[int, int, float]:
        """Convert to simple tuple format for backward compatibility"""
        return (self.x, self.y, self.radius)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "confidence": self.confidence,
            "method": self.method,
            "properties": self.properties,
        }


class KolamDotDetector:
    """
    Detects dots (pullis) in Kolam patterns using multiple computer vision approaches.

    Implements both classical CV methods and prepares for deep learning integration.
    Focus on maintaining grid structure relationships as per research findings.
    """

    def __init__(
        self,
        min_dot_size: int = 5,
        max_dot_size: int = 30,
        enable_template_matching: bool = True,
    ):
        # Validate input parameters
        if min_dot_size <= 0 or max_dot_size <= 0 or min_dot_size >= max_dot_size:
            raise ValueError(
                "Invalid dot size parameters: min_dot_size must be positive and less than max_dot_size"
            )

        self.min_dot_size = min_dot_size
        self.max_dot_size = max_dot_size
        self.enable_template_matching = enable_template_matching

        # Initialize detection results storage
        self.detected_dots = []  # List of DotDetectionResult objects
        self.grid_structure = None

        # Create templates for template matching
        self.dot_templates = (
            self._create_dot_templates() if enable_template_matching else []
        )

        # Set up logging
        self.logger = logging.getLogger(__name__)

    def _create_dot_templates(self) -> List[np.ndarray]:
        """Create dot templates of various sizes for template matching"""
        templates = []

        # Create circular templates of different sizes
        for radius in range(self.min_dot_size // 2, self.max_dot_size // 2 + 1, 2):
            template_size = radius * 4  # Template should be larger than the dot
            template = np.ones((template_size, template_size), dtype=np.uint8) * 255

            center = template_size // 2
            cv2.circle(template, (center, center), radius, (0, 0, 0), -1)
            templates.append(template)

        return templates

    def _validate_input_image(self, image: np.ndarray) -> bool:
        """Validate input image for processing"""
        if image is None or image.size == 0:
            self.logger.error("Empty or None image provided")
            return False

        if len(image.shape) not in [2, 3]:
            self.logger.error(f"Invalid image dimensions: {image.shape}")
            return False

        if image.dtype != np.uint8:
            self.logger.warning(f"Image dtype {image.dtype} converted to uint8")

        return True

    def hough_circle_detection(
        self, binary_image: np.ndarray, accumulator_threshold: int = 20
    ) -> List[DotDetectionResult]:
        """
        Detect dots using Hough Circle Transform with confidence scoring.

        Based on Hough Transform for circle detection (Ballard, 1981).
        Effective for well-defined circular dots with consistent size.

        Args:
            binary_image: Preprocessed binary image
            accumulator_threshold: Minimum votes for circle detection

        Returns:
            List of DotDetectionResult objects
        """
        if not self._validate_input_image(binary_image):
            return []

        # Apply Gaussian blur to reduce noise in circular detection
        blurred = cv2.GaussianBlur(binary_image, (5, 5), 1.5)

        # Hough Circle parameters tuned for Kolam dot characteristics
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,  # Inverse ratio of accumulator resolution
            minDist=max(self.min_dot_size * 2, 10),  # Minimum distance between centers
            param1=50,  # Upper threshold for edge detection
            param2=accumulator_threshold,  # Accumulator threshold
            minRadius=max(self.min_dot_size // 2, 1),
            maxRadius=min(self.max_dot_size // 2, 100),
        )

        dots = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for x, y, r in circles:
                # Calculate confidence based on accumulator votes and circle quality
                confidence = min(
                    1.0, accumulator_threshold / 50.0
                )  # Normalize based on threshold

                # Additional validation - check if the detected circle actually looks like a dot
                if self._validate_detected_dot(binary_image, x, y, r):
                    dot_result = DotDetectionResult(
                        x=x,
                        y=y,
                        radius=float(r),
                        confidence=confidence,
                        method="hough",
                        properties={"accumulator_threshold": accumulator_threshold},
                    )
                    dots.append(dot_result)

        return dots

    def blob_detection(self, binary_image: np.ndarray) -> List[DotDetectionResult]:
        """
        Detect dots using blob detection with multiple filters and confidence scoring.

        Based on Difference of Gaussians (DoG) and other blob detection methods.
        More robust to size variation than Hough circles.
        """
        if not self._validate_input_image(binary_image):
            return []

        # Set up SimpleBlobDetector with parameters optimized for Kolam dots
        params = cv2.SimpleBlobDetector_Params()

        # Filter by Area (size of dots)
        params.filterByArea = True
        min_area = math.pi * max((self.min_dot_size // 2) ** 2, 1)
        max_area = math.pi * (self.max_dot_size // 2) ** 2
        params.minArea = min_area
        params.maxArea = max_area

        # Filter by Circularity (how circular the blob is)
        params.filterByCircularity = True
        params.minCircularity = 0.7  # Fairly circular for traditional dots

        # Filter by Convexity (how convex the blob is)
        params.filterByConvexity = True
        params.minConvexity = 0.8

        # Filter by Inertia (how elongated the blob is)
        params.filterByInertia = True
        params.minInertiaRatio = 0.5

        # Create detector and find blobs
        detector = cv2.SimpleBlobDetector_create(params)
        keypoints = detector.detect(binary_image)

        dots = []
        for kp in keypoints:
            x, y = kp.pt
            size = kp.size
            radius = size / 2

            # Calculate confidence based on blob response and circularity
            confidence = min(1.0, kp.response / 10.0)  # Normalize response

            # Additional validation
            if self._validate_detected_dot(binary_image, int(x), int(y), radius):
                dot_result = DotDetectionResult(
                    x=int(x),
                    y=int(y),
                    radius=radius,
                    confidence=confidence,
                    method="blob",
                    properties={"response": kp.response, "original_size": size},
                )
                dots.append(dot_result)

        return dots

    def contour_based_detection(
        self, binary_image: np.ndarray
    ) -> List[DotDetectionResult]:
        """
        Detect dots by analyzing contours for circular shapes with confidence scoring.

        Based on contour analysis and shape descriptors.
        Useful for detecting dots that may not be perfect circles.
        """
        if not self._validate_input_image(binary_image):
            return []

        # Invert binary image for contour detection
        inverted = cv2.bitwise_not(binary_image)

        # Find contours
        contours, _ = cv2.findContours(
            inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        dots = []
        min_area = math.pi * max((self.min_dot_size // 2) ** 2, 1)
        max_area = math.pi * (self.max_dot_size // 2) ** 2

        for contour in contours:
            # Calculate contour area and perimeter
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if area < min_area or area > max_area:
                continue

            # Calculate circularity: 4π*area/perimeter²
            if perimeter > 0:
                circularity = 4 * math.pi * area / (perimeter * perimeter)

                # Accept reasonably circular shapes
                if circularity > 0.7:
                    # Calculate centroid
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])

                        # Estimate radius from area
                        radius = math.sqrt(area / math.pi)

                        # Calculate confidence based on circularity and area consistency
                        area_consistency = min(1.0, area / (math.pi * radius**2))
                        confidence = (circularity + area_consistency) / 2.0

                        if self._validate_detected_dot(binary_image, cx, cy, radius):
                            dot_result = DotDetectionResult(
                                x=cx,
                                y=cy,
                                radius=radius,
                                confidence=confidence,
                                method="contour",
                                properties={
                                    "circularity": circularity,
                                    "area": area,
                                    "perimeter": perimeter,
                                },
                            )
                            dots.append(dot_result)

        return dots

    def template_matching_detection(
        self, binary_image: np.ndarray, threshold: float = 0.8
    ) -> List[DotDetectionResult]:
        """
        Detect dots using template matching with multiple templates.

        Implements the template matching approach mentioned in research background.
        Uses cross-correlation to find dots matching predefined templates.
        """
        if not self.enable_template_matching or not self.dot_templates:
            return []

        if not self._validate_input_image(binary_image):
            return []

        dots = []

        for template_idx, template in enumerate(self.dot_templates):
            # Perform template matching
            result = cv2.matchTemplate(binary_image, template, cv2.TM_CCOEFF_NORMED)

            # Find matches above threshold
            locations = np.where(result >= threshold)

            for pt in zip(*locations[::-1]):  # Switch x,y coordinates
                x, y = pt
                # Adjust coordinates to center of template
                center_x = x + template.shape[1] // 2
                center_y = y + template.shape[0] // 2

                # Estimate radius from template size
                radius = (template.shape[0] + template.shape[1]) / 8  # Rough estimate

                # Get match confidence
                confidence = result[y, x]

                if self._validate_detected_dot(
                    binary_image, center_x, center_y, radius
                ):
                    dot_result = DotDetectionResult(
                        x=center_x,
                        y=center_y,
                        radius=radius,
                        confidence=confidence,
                        method="template",
                        properties={
                            "template_idx": template_idx,
                            "match_value": confidence,
                        },
                    )
                    dots.append(dot_result)

        return dots

    def _validate_detected_dot(
        self, image: np.ndarray, x: int, y: int, radius: float
    ) -> bool:
        """Validate that a detected dot is reasonable"""
        h, w = image.shape[:2]

        # Check if dot is within image bounds
        if x - radius < 0 or x + radius >= w or y - radius < 0 or y + radius >= h:
            return False

        # Check if radius is within expected range
        if radius < self.min_dot_size / 2 or radius > self.max_dot_size / 2:
            return False

        return True

    def ensemble_dot_detection(
        self,
        binary_image: np.ndarray,
        method_weights: Optional[Dict[str, float]] = None,
    ) -> List[DotDetectionResult]:
        """
        Combine multiple detection methods for robust dot detection with adaptive execution.

        Ensemble approach improves reliability by combining:
        1. Hough circles (good for perfect circles)
        2. Blob detection (robust to size variation)
        3. Contour analysis (handles imperfect shapes)
        4. Template matching (handles specific dot patterns)

        Uses clustering to merge similar detections and adaptive method selection.
        """
        if not self._validate_input_image(binary_image):
            return []

        # Default method weights
        if method_weights is None:
            method_weights = {
                "hough": 1.0,
                "blob": 1.2,  # Slightly favor blob detection
                "contour": 0.9,
                "template": 0.8 if self.enable_template_matching else 0.0,
            }

        # Run detection methods
        all_dots = []
        method_performances = {}

        # Hough circles
        try:
            hough_dots = self.hough_circle_detection(binary_image)
            all_dots.extend(hough_dots)
            method_performances["hough"] = len(hough_dots)
        except Exception as e:
            self.logger.warning(f"Hough detection failed: {e}")
            method_performances["hough"] = 0

        # Blob detection
        try:
            blob_dots = self.blob_detection(binary_image)
            all_dots.extend(blob_dots)
            method_performances["blob"] = len(blob_dots)
        except Exception as e:
            self.logger.warning(f"Blob detection failed: {e}")
            method_performances["blob"] = 0

        # Contour analysis
        try:
            contour_dots = self.contour_based_detection(binary_image)
            all_dots.extend(contour_dots)
            method_performances["contour"] = len(contour_dots)
        except Exception as e:
            self.logger.warning(f"Contour detection failed: {e}")
            method_performances["contour"] = 0

        # Template matching (if enabled)
        if self.enable_template_matching:
            try:
                template_dots = self.template_matching_detection(binary_image)
                all_dots.extend(template_dots)
                method_performances["template"] = len(template_dots)
            except Exception as e:
                self.logger.warning(f"Template matching failed: {e}")
                method_performances["template"] = 0

        if not all_dots:
            return []

        # Merge similar detections using clustering
        merged_dots = self._merge_similar_detections(all_dots, method_weights)

        return merged_dots

    def _merge_similar_detections(
        self, dots: List[DotDetectionResult], method_weights: Dict[str, float]
    ) -> List[DotDetectionResult]:
        """Merge similar detections using clustering with confidence weighting"""
        if not dots:
            return []

        # Convert to numpy array for clustering
        positions = np.array([[dot.x, dot.y] for dot in dots])

        # Use DBSCAN clustering to group nearby detections
        min_distance = max(self.min_dot_size, 5)
        clustering = DBSCAN(eps=min_distance, min_samples=1).fit(positions)

        merged_dots = []
        for cluster_id in set(clustering.labels_):
            if cluster_id == -1:  # Skip noise points
                continue

            cluster_mask = clustering.labels_ == cluster_id
            cluster_dots = [dots[i] for i in np.where(cluster_mask)[0]]

            if len(cluster_dots) == 1:
                # Single detection - keep as is
                merged_dots.append(cluster_dots[0])
            else:
                # Multiple detections - merge them
                merged_dot = self._merge_dot_cluster(cluster_dots, method_weights)
                if merged_dot:
                    merged_dots.append(merged_dot)

        return merged_dots

    def _merge_dot_cluster(
        self, cluster_dots: List[DotDetectionResult], method_weights: Dict[str, float]
    ) -> Optional[DotDetectionResult]:
        """Merge a cluster of similar dot detections"""
        if not cluster_dots:
            return None

        # Calculate weights for each detection
        weights = []
        for dot in cluster_dots:
            base_weight = method_weights.get(dot.method, 1.0)
            confidence_weight = dot.confidence
            final_weight = base_weight * confidence_weight
            weights.append(final_weight)

        weights = np.array(weights)
        total_weight = np.sum(weights)

        if total_weight == 0:
            return cluster_dots[0]  # Fallback to first detection

        # Weighted average of positions and properties
        avg_x = (
            np.sum([dot.x * w for dot, w in zip(cluster_dots, weights)]) / total_weight
        )
        avg_y = (
            np.sum([dot.y * w for dot, w in zip(cluster_dots, weights)]) / total_weight
        )
        avg_radius = (
            np.sum([dot.radius * w for dot, w in zip(cluster_dots, weights)])
            / total_weight
        )

        # Combined confidence (max of individual confidences weighted by method performance)
        combined_confidence = np.max([dot.confidence for dot in cluster_dots])

        # Determine dominant method
        method_counts = {}
        for dot in cluster_dots:
            method_counts[dot.method] = method_counts.get(dot.method, 0) + 1
        dominant_method = max(method_counts, key=method_counts.get)

        # Combine properties
        combined_properties = {
            "merged_from": len(cluster_dots),
            "methods_used": list(method_counts.keys()),
            "method_counts": method_counts,
        }

        return DotDetectionResult(
            x=int(avg_x),
            y=int(avg_y),
            radius=avg_radius,
            confidence=combined_confidence,
            method=f"ensemble_{dominant_method}",
            properties=combined_properties,
        )

    def analyze_grid_structure(self, dots: List[DotDetectionResult]) -> Dict:
        """
        Analyze detected dots to determine grid structure with enhanced validation.

        Based on research paper findings that Kolam patterns follow regular grids:
        - Square grids (3×3, 5×5, etc.)
        - Rhombic patterns (1-5-1, 1-7-1, etc.)

        Uses nearest neighbor analysis and spacing statistics with proper error handling.
        """
        if len(dots) < 4:
            return {
                "type": "insufficient_dots",
                "count": len(dots),
                "error": f"Need at least 4 dots for grid analysis, got {len(dots)}",
            }

        try:
            positions = np.array([(dot.x, dot.y) for dot in dots])

            # Build KD-tree for efficient nearest neighbor queries
            tree = cKDTree(positions)

            # Analyze spacing between neighboring dots
            spacings = []
            for i, pos in enumerate(positions):
                # Find nearest neighbors (excluding self)
                k_neighbors = min(5, len(positions))
                distances, indices = tree.query(pos, k=k_neighbors)

                # Skip the first distance (self, distance=0)
                valid_distances = distances[1 : distances.shape[0]]
                spacings.extend(valid_distances)

            if not spacings:
                return {"type": "no_spacing_data", "count": len(dots)}

            spacings = np.array(spacings)
            spacings = spacings[spacings > 0]  # Remove zero distances

            if len(spacings) == 0:
                return {"type": "invalid_spacing", "count": len(dots)}

            # Find dominant spacing using robust statistics
            dominant_spacing = np.median(spacings)  # More robust than mean
            spacing_std = np.std(spacings)

            if dominant_spacing == 0:
                return {"type": "zero_spacing", "count": len(dots)}

            # Calculate regularity score with proper error handling
            regularity_score = 1.0 / (1.0 + spacing_std / dominant_spacing)

            # Analyze grid type based on angles between neighbors
            angles = self._analyze_grid_angles(positions, tree, dominant_spacing)
            grid_type = self._classify_grid_type(angles)

            # Estimate grid dimensions with validation
            x_coords = positions[:, 0]
            y_coords = positions[:, 1]

            x_range = np.max(x_coords) - np.min(x_coords)
            y_range = np.max(y_coords) - np.min(y_coords)

            # Avoid division by zero and unrealistic estimates
            if dominant_spacing > 0:
                estimated_cols = max(1, int(x_range / dominant_spacing) + 1)
                estimated_rows = max(1, int(y_range / dominant_spacing) + 1)
            else:
                estimated_cols = estimated_rows = 1

            # Validate grid estimates
            max_reasonable_size = int(
                math.sqrt(len(dots)) * 3
            )  # Allow some flexibility
            if (
                estimated_rows > max_reasonable_size
                or estimated_cols > max_reasonable_size
            ):
                grid_type = "irregular"

            return {
                "type": grid_type,
                "dominant_spacing": float(dominant_spacing),
                "estimated_dimensions": (estimated_rows, estimated_cols),
                "dot_count": len(dots),
                "spacing_std": float(spacing_std),
                "regularity_score": float(regularity_score),
                "spacing_distribution": {
                    "min": float(np.min(spacings)),
                    "max": float(np.max(spacings)),
                    "median": float(np.median(spacings)),
                    "q25": float(np.percentile(spacings, 25)),
                    "q75": float(np.percentile(spacings, 75)),
                },
            }

        except Exception as e:
            self.logger.error(f"Grid structure analysis failed: {e}")
            return {"type": "analysis_error", "count": len(dots), "error": str(e)}

    def _analyze_grid_angles(
        self, positions: np.ndarray, tree: cKDTree, spacing_threshold: float
    ) -> List[float]:
        """Analyze angles between neighboring dots to classify grid type with validation."""
        angles = []

        for i, pos in enumerate(positions):
            try:
                # Find neighbors within spacing threshold
                neighbors_idx = tree.query_ball_point(pos, spacing_threshold * 1.5)

                # Remove self and validate indices
                neighbors_idx = [
                    idx
                    for idx in neighbors_idx
                    if idx != i and 0 <= idx < len(positions)
                ]

                if len(neighbors_idx) >= 2:
                    # Calculate angles between neighbors
                    for j in neighbors_idx:
                        neighbor_pos = positions[j]
                        vector = neighbor_pos - pos

                        # Avoid zero vectors
                        if np.linalg.norm(vector) > 1e-6:
                            angle = math.degrees(math.atan2(vector[1], vector[0]))
                            # Normalize angle to [0, 180)
                            if angle < 0:
                                angle += 180
                            angles.append(angle)
            except Exception as e:
                self.logger.warning(f"Error analyzing angles for position {i}: {e}")
                continue

        return angles

    def _classify_grid_type(self, angles: List[float]) -> str:
        """Classify grid type based on dominant angles between neighbors with improved logic."""
        if not angles:
            return "unknown"

        try:
            # Histogram of angles with improved binning
            hist, bins = np.histogram(angles, bins=36, range=(0, 180))

            # Find peaks in angle distribution
            threshold = max(np.max(hist) * 0.2, 1)  # At least 20% of max or minimum 1
            prominent_angles = []

            for i in range(len(hist)):
                if hist[i] >= threshold:
                    angle = (bins[i] + bins[i + 1]) / 2
                    prominent_angles.append(angle)

            # Enhanced classification logic
            has_orthogonal = any(
                abs(a - 0) < 15 or abs(a - 90) < 15 or abs(a - 180) < 15
                for a in prominent_angles
            )
            has_diagonal = any(
                abs(a - 45) < 15 or abs(a - 135) < 15 for a in prominent_angles
            )
            has_hexagonal = any(
                abs(a - 60) < 15 or abs(a - 120) < 15 for a in prominent_angles
            )

            if has_orthogonal and has_diagonal:
                return "square_diagonal"
            elif has_orthogonal:
                return "square"
            elif has_hexagonal:
                return "hexagonal"
            elif has_diagonal:
                return "diagonal"
            else:
                return "irregular"

        except Exception as e:
            self.logger.warning(f"Grid classification failed: {e}")
            return "unknown"

    def detect_dots(
        self,
        binary_image: np.ndarray,
        method: str = "ensemble",
        visualize: bool = False,
        return_confidence: bool = True,
    ) -> Tuple[Union[List[DotDetectionResult], List[Tuple[int, int, float]]], Dict]:
        """
        Main dot detection method with comprehensive error handling.

        Args:
            binary_image: Preprocessed binary image
            method: 'hough', 'blob', 'contour', 'template', or 'ensemble'
            visualize: Whether to show detection results
            return_confidence: Whether to return full DotDetectionResult objects

        Returns:
            Tuple of (detected_dots, grid_analysis)
        """
        if not self._validate_input_image(binary_image):
            return [], {"type": "invalid_input", "error": "Input validation failed"}

        try:
            # Select and run detection method
            if method == "hough":
                dots = self.hough_circle_detection(binary_image)
            elif method == "blob":
                dots = self.blob_detection(binary_image)
            elif method == "contour":
                dots = self.contour_based_detection(binary_image)
            elif method == "template":
                dots = self.template_matching_detection(binary_image)
            elif method == "ensemble":
                dots = self.ensemble_dot_detection(binary_image)
            else:
                raise ValueError(f"Unknown detection method: {method}")

            # Apply regularity filter if we have enough dots
            if len(dots) >= 4:
                dots = self.filter_dots_by_regularity(dots)

            # Store detection results
            self.detected_dots = dots

            # Analyze grid structure
            grid_analysis = self.analyze_grid_structure(dots)
            self.grid_structure = grid_analysis

            if visualize:
                self._visualize_detections(binary_image, dots, grid_analysis)

            # Convert to requested format
            if return_confidence:
                return dots, grid_analysis
            else:
                simple_dots = [dot.to_tuple() for dot in dots]
                return simple_dots, grid_analysis

        except Exception as e:
            self.logger.error(f"Dot detection failed: {e}")
            return [], {"type": "detection_error", "error": str(e)}

    def filter_dots_by_regularity(
        self, dots: List[DotDetectionResult], regularity_threshold: float = 0.7
    ) -> List[DotDetectionResult]:
        """
        Filter dots to keep only those that fit regular grid structure.

        Now properly integrated into the detection pipeline with enhanced validation.
        """
        if len(dots) < 4:
            return dots

        try:
            positions = np.array([(dot.x, dot.y) for dot in dots])
            tree = cKDTree(positions)

            # Calculate regularity score for each dot
            regularity_scores = []

            for i, pos in enumerate(positions):
                try:
                    # Find nearest neighbors
                    k_neighbors = min(5, len(positions))
                    distances, indices = tree.query(pos, k=k_neighbors)
                    neighbor_distances = distances[1:]  # Skip self

                    if len(neighbor_distances) >= 2 and np.mean(neighbor_distances) > 0:
                        # Calculate coefficient of variation (std/mean)
                        mean_dist = np.mean(neighbor_distances)
                        std_dist = np.std(neighbor_distances)
                        cv = std_dist / mean_dist if mean_dist > 0 else float("inf")
                        regularity_score = 1.0 / (
                            1.0 + cv
                        )  # Higher score = more regular
                    else:
                        regularity_score = 0.0

                except Exception as e:
                    self.logger.warning(
                        f"Error calculating regularity for dot {i}: {e}"
                    )
                    regularity_score = 0.0

                regularity_scores.append(regularity_score)

            # Keep dots above threshold
            filtered_dots = []
            for dot, score in zip(dots, regularity_scores):
                if score >= regularity_threshold:
                    # Update dot properties with regularity score
                    dot.properties["regularity_score"] = score
                    filtered_dots.append(dot)

            self.logger.info(
                f"Filtered {len(dots)} -> {len(filtered_dots)} dots "
                f"using regularity threshold {regularity_threshold}"
            )
            return filtered_dots

        except Exception as e:
            self.logger.error(f"Error in regularity filtering: {e}")
            return dots  # Return original dots if filtering fails

    def get_grid_coordinates(
        self, dots: Optional[List[DotDetectionResult]] = None
    ) -> np.ndarray:
        """
        Convert pixel coordinates to normalized grid coordinates with proper validation.

        Essential for pattern reconstruction - provides consistent coordinate system
        regardless of image size or perspective variations.

        Returns:
            Array of (grid_row, grid_col) coordinates
        """
        if dots is None:
            dots = self.detected_dots

        if not dots or not self.grid_structure:
            return np.array([])

        try:
            positions = np.array([(dot.x, dot.y) for dot in dots])

            # Find bounding box
            min_x, max_x = np.min(positions[:, 0]), np.max(positions[:, 0])
            min_y, max_y = np.min(positions[:, 1]), np.max(positions[:, 1])

            # Get spacing from grid analysis with validation
            spacing = self.grid_structure.get("dominant_spacing", 1.0)

            if spacing <= 0:
                self.logger.error("Invalid spacing in grid structure")
                return np.array([])

            # Convert to grid coordinates with bounds checking
            grid_coords = []
            for dot in dots:
                try:
                    grid_col = max(0, round((dot.x - min_x) / spacing))
                    grid_row = max(0, round((dot.y - min_y) / spacing))

                    # Validate grid coordinates are reasonable
                    max_grid_size = 50  # Reasonable maximum grid size
                    if grid_row < max_grid_size and grid_col < max_grid_size:
                        grid_coords.append((grid_row, grid_col))
                    else:
                        self.logger.warning(
                            f"Unreasonable grid coordinates: ({grid_row}, {grid_col})"
                        )
                except Exception as e:
                    self.logger.warning(
                        f"Error converting dot to grid coordinates: {e}"
                    )
                    continue

            return np.array(grid_coords)

        except Exception as e:
            self.logger.error(f"Error in grid coordinate conversion: {e}")
            return np.array([])

    def validate_dot_consistency(self, dots: List[DotDetectionResult]) -> Dict:
        """
        Validate that detected dots have consistent sizes and properties.

        Returns validation metrics and identifies potential outliers.
        """
        if not dots:
            return {"valid": False, "reason": "no_dots"}

        try:
            radii = [dot.radius for dot in dots]
            confidences = [dot.confidence for dot in dots]

            # Calculate size consistency metrics
            mean_radius = np.mean(radii)
            std_radius = np.std(radii)
            cv_radius = std_radius / mean_radius if mean_radius > 0 else float("inf")

            # Calculate confidence metrics
            mean_confidence = np.mean(confidences)
            min_confidence = np.min(confidences)

            # Identify outliers using IQR method
            q1_radius = np.percentile(radii, 25)
            q3_radius = np.percentile(radii, 75)
            iqr_radius = q3_radius - q1_radius

            outlier_threshold = 1.5 * iqr_radius
            outliers = []

            for i, dot in enumerate(dots):
                if (
                    dot.radius < q1_radius - outlier_threshold
                    or dot.radius > q3_radius + outlier_threshold
                ):
                    outliers.append(
                        {
                            "index": i,
                            "position": (dot.x, dot.y),
                            "radius": dot.radius,
                            "reason": "size_outlier",
                        }
                    )

            # Determine overall validity
            size_consistency_good = cv_radius < 0.5  # CV less than 50%
            confidence_good = mean_confidence > 0.5 and min_confidence > 0.2
            outlier_ratio = len(outliers) / len(dots)
            outliers_acceptable = outlier_ratio < 0.3  # Less than 30% outliers

            is_valid = size_consistency_good and confidence_good and outliers_acceptable

            return {
                "valid": is_valid,
                "metrics": {
                    "mean_radius": mean_radius,
                    "radius_cv": cv_radius,
                    "mean_confidence": mean_confidence,
                    "min_confidence": min_confidence,
                    "outlier_count": len(outliers),
                    "outlier_ratio": outlier_ratio,
                },
                "outliers": outliers,
                "recommendations": self._generate_validation_recommendations(
                    cv_radius, mean_confidence, outlier_ratio
                ),
            }

        except Exception as e:
            return {"valid": False, "reason": "validation_error", "error": str(e)}

    def _generate_validation_recommendations(
        self, cv_radius: float, mean_confidence: float, outlier_ratio: float
    ) -> List[str]:
        """Generate recommendations based on validation metrics"""
        recommendations = []

        if cv_radius > 0.5:
            recommendations.append(
                "High size variation detected - consider adjusting size parameters"
            )

        if mean_confidence < 0.5:
            recommendations.append(
                "Low confidence detections - try different detection method"
            )

        if outlier_ratio > 0.3:
            recommendations.append(
                "Many outliers detected - check image preprocessing quality"
            )

        if not recommendations:
            recommendations.append("Detection quality looks good")

        return recommendations

    def _visualize_detections(
        self, image: np.ndarray, dots: List[DotDetectionResult], grid_analysis: Dict
    ):
        """Visualize detected dots and grid analysis with enhanced information display."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Original image with detected dots
        ax1 = axes[0, 0]
        ax1.imshow(image, cmap="gray")

        # Plot detected dots with different colors for different methods
        method_colors = {
            "hough": "red",
            "blob": "blue",
            "contour": "green",
            "template": "orange",
            "ensemble_hough": "purple",
            "ensemble_blob": "cyan",
            "ensemble_contour": "magenta",
        }

        for dot in dots:
            color = method_colors.get(dot.method, "yellow")
            circle = plt.Circle(
                (dot.x, dot.y),
                dot.radius,
                fill=False,
                color=color,
                linewidth=2,
                alpha=0.8,
            )
            ax1.add_patch(circle)
            ax1.plot(dot.x, dot.y, "+", color=color, markersize=8, markeredgewidth=2)

        ax1.set_title(f"Detected Dots ({len(dots)} found)")
        ax1.axis("off")

        # Grid structure visualization
        ax2 = axes[0, 1]
        if dots:
            positions = np.array([(dot.x, dot.y) for dot in dots])

            # Color by confidence
            confidences = [dot.confidence for dot in dots]
            scatter = ax2.scatter(
                positions[:, 0],
                positions[:, 1],
                c=confidences,
                s=50,
                alpha=0.7,
                cmap="viridis",
            )
            plt.colorbar(scatter, ax=ax2, label="Confidence")

            # Draw grid connections if regular grid detected
            if grid_analysis.get("type") in ["square", "square_diagonal", "hexagonal"]:
                self._draw_grid_connections(ax2, positions, grid_analysis)

        ax2.set_title(f"Grid Structure: {grid_analysis.get('type', 'unknown')}")
        ax2.set_aspect("equal")
        ax2.grid(True, alpha=0.3)

        # Statistics and quality metrics
        ax3 = axes[1, 0]
        ax3.axis("off")

        # Prepare detailed statistics
        stats_text = "Detection Statistics:\n\n"
        stats_text += f"Total Dots: {len(dots)}\n"

        # Method breakdown
        method_counts = {}
        for dot in dots:
            method_counts[dot.method] = method_counts.get(dot.method, 0) + 1

        stats_text += "Methods Used:\n"
        for method, count in method_counts.items():
            stats_text += f"  {method}: {count}\n"

        # Grid analysis info
        stats_text += f"\nGrid Analysis:\n"
        stats_text += f"  Type: {grid_analysis.get('type', 'unknown')}\n"
        if "dominant_spacing" in grid_analysis:
            stats_text += f"  Spacing: {grid_analysis['dominant_spacing']:.1f}px\n"
        if "estimated_dimensions" in grid_analysis:
            rows, cols = grid_analysis["estimated_dimensions"]
            stats_text += f"  Est. Grid: {rows}×{cols}\n"
        if "regularity_score" in grid_analysis:
            stats_text += f"  Regularity: {grid_analysis['regularity_score']:.3f}\n"

        # Quality metrics
        if dots:
            radii = [dot.radius for dot in dots]
            confidences = [dot.confidence for dot in dots]
            stats_text += f"\nQuality Metrics:\n"
            stats_text += f"  Avg Radius: {np.mean(radii):.1f}px\n"
            stats_text += f"  Radius Std: {np.std(radii):.1f}px\n"
            stats_text += f"  Avg Confidence: {np.mean(confidences):.3f}\n"
            stats_text += f"  Min Confidence: {np.min(confidences):.3f}\n"

        ax3.text(
            0.05,
            0.95,
            stats_text,
            transform=ax3.transAxes,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.8),
        )

        # Confidence and size distribution
        ax4 = axes[1, 1]
        if dots:
            confidences = [dot.confidence for dot in dots]
            radii = [dot.radius for dot in dots]

            # Create subplot within subplot
            ax4_twin = ax4.twinx()

            # Histogram of confidences
            ax4.hist(confidences, bins=10, alpha=0.7, color="blue", label="Confidence")
            ax4.set_xlabel("Confidence Score")
            ax4.set_ylabel("Count (Confidence)", color="blue")
            ax4.tick_params(axis="y", labelcolor="blue")

            # Histogram of radii
            ax4_twin.hist(radii, bins=10, alpha=0.7, color="red", label="Radius")
            ax4_twin.set_ylabel("Count (Radius)", color="red")
            ax4_twin.tick_params(axis="y", labelcolor="red")

            ax4.set_title("Distribution Analysis")
        else:
            ax4.text(
                0.5,
                0.5,
                "No dots detected",
                transform=ax4.transAxes,
                ha="center",
                va="center",
            )

        plt.tight_layout()
        plt.show()

    def _draw_grid_connections(self, ax, positions: np.ndarray, grid_analysis: Dict):
        """Draw expected grid connections for visualization with improved logic."""
        if "dominant_spacing" not in grid_analysis:
            return

        try:
            spacing = grid_analysis["dominant_spacing"]
            tolerance = spacing * 0.4  # Increased tolerance

            # Build KD-tree for efficient neighbor queries
            tree = cKDTree(positions)
            connections_drawn = set()

            for i, pos in enumerate(positions):
                # Find neighbors within grid spacing
                neighbors_idx = tree.query_ball_point(pos, spacing + tolerance)
                neighbors_idx = [idx for idx in neighbors_idx if idx != i]

                for j in neighbors_idx:
                    # Create unique connection identifier
                    connection_id = tuple(sorted([i, j]))
                    if connection_id not in connections_drawn:
                        neighbor_pos = positions[j]
                        ax.plot(
                            [pos[0], neighbor_pos[0]],
                            [pos[1], neighbor_pos[1]],
                            "g--",
                            alpha=0.5,
                            linewidth=1,
                        )
                        connections_drawn.add(connection_id)

        except Exception as e:
            self.logger.warning(f"Error drawing grid connections: {e}")

    def export_dot_coordinates(
        self, filename: str, format: str = "json", include_analysis: bool = True
    ):
        """
        Export detected dot coordinates with enhanced data and error handling.
        """
        if not self.detected_dots:
            self.logger.warning("No dots detected to export")
            return False

        try:
            # Prepare export data
            export_data = {
                "metadata": {
                    "total_dots": len(self.detected_dots),
                    "detection_methods": list(
                        set(dot.method for dot in self.detected_dots)
                    ),
                    "export_format": format,
                    "timestamp": __import__("datetime").datetime.now().isoformat(),
                },
                "dots": [dot.to_dict() for dot in self.detected_dots],
            }

            if include_analysis:
                export_data["grid_structure"] = self.grid_structure
                export_data["grid_coordinates"] = self.get_grid_coordinates().tolist()
                export_data["validation"] = self.validate_dot_consistency(
                    self.detected_dots
                )

            # Export in requested format
            if format.lower() == "json":
                with open(filename, "w") as f:
                    json.dump(export_data, f, indent=2, default=str)
            elif format.lower() == "csv":
                self._export_as_csv(filename, export_data)
            else:
                raise ValueError(f"Unsupported export format: {format}")

            self.logger.info(f"Dot coordinates exported to {filename}")
            return True

        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            return False

    def _export_as_csv(self, filename: str, data: Dict):
        """Export data as CSV format"""
        import csv

        with open(filename, "w", newline="") as f:
            writer = csv.writer(f)

            # Write header
            header = ["x", "y", "radius", "confidence", "method"]
            if data.get("grid_coordinates"):
                header.extend(["grid_row", "grid_col"])
            writer.writerow(header)

            # Write dot data
            grid_coords = data.get("grid_coordinates", [])
            for i, dot_data in enumerate(data["dots"]):
                row = [
                    dot_data["x"],
                    dot_data["y"],
                    dot_data["radius"],
                    dot_data["confidence"],
                    dot_data["method"],
                ]

                if i < len(grid_coords) and grid_coords:
                    row.extend([grid_coords[i][0], grid_coords[i][1]])
                elif grid_coords:  # If grid_coords exist but not for this dot
                    row.extend([None, None])

                writer.writerow(row)


# Example usage and testing
if __name__ == "__main__":
    """
    Test the enhanced dot detection module with comprehensive validation.
    """
    import sys
    import tempfile
    import os

    def create_test_kolam_with_dots():
        """Create a test Kolam pattern with clear dot structure."""
        img = np.ones((400, 400), dtype=np.uint8) * 255

        # Create 5x5 dot grid with some variation to test robustness
        dot_positions = []

        # Create a more complex pattern
        center_x, center_y = 200, 200
        spacing = 60

        # 5x5 grid with slight variations
        for i in range(5):
            for j in range(5):
                x = center_x + (j - 2) * spacing + np.random.randint(-5, 6)
                y = center_y + (i - 2) * spacing + np.random.randint(-5, 6)
                radius = 8 + np.random.randint(-2, 3)  # Slight size variation

                cv2.circle(img, (x, y), radius, (0, 0, 0), -1)
                dot_positions.append((x, y, radius))

        # Add some noise and connecting lines
        for i in range(4):
            for j in range(4):
                start_x = center_x + (j - 2) * spacing
                start_y = center_y + (i - 2) * spacing
                end_x = center_x + (j - 1) * spacing
                end_y = center_y + (i - 2) * spacing
                cv2.line(img, (start_x, start_y), (end_x, end_y), (0, 0, 0), 2)

        # Add some noise
        noise = np.random.randint(0, 30, img.shape)
        img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)

        return img, dot_positions

    # Set up logging
    logging.basicConfig(level=logging.INFO)

    # Test the enhanced detector
    detector = KolamDotDetector(
        min_dot_size=10, max_dot_size=25, enable_template_matching=True
    )

    # Create test image
    test_img, true_positions = create_test_kolam_with_dots()

    print("Testing Enhanced Kolam Dot Detector...")
    print(f"True number of dots: {len(true_positions)}")

    # Test different detection methods
    methods = ["hough", "blob", "contour", "template", "ensemble"]

    for method in methods:
        print(f"\n--- Testing {method.upper()} method ---")

        try:
            detected_dots, grid_analysis = detector.detect_dots(
                test_img,
                method=method,
                visualize=(method == "ensemble"),
                return_confidence=True,
            )

            print(f"Detected dots: {len(detected_dots)}")

            if detected_dots:
                confidences = [dot.confidence for dot in detected_dots]
                methods_used = set(dot.method for dot in detected_dots)

                print(f"Average confidence: {np.mean(confidences):.3f}")
                print(f"Methods used: {methods_used}")

            print(f"Grid analysis: {grid_analysis.get('type', 'unknown')}")

            # Validate detection quality
            validation = detector.validate_dot_consistency(detected_dots)
            print(f"Detection valid: {validation['valid']}")
            if validation.get("recommendations"):
                print(f"Recommendations: {validation['recommendations']}")

        except Exception as e:
            print(f"Error testing {method}: {e}")
            import traceback

            traceback.print_exc()

    # Test export functionality
    print("\n--- Testing Export Functionality ---")
    try:
        success = detector.export_dot_coordinates("test_dots_enhanced.json", "json")
        success &= detector.export_dot_coordinates("test_dots_enhanced.csv", "csv")

        if success:
            print("Export tests completed successfully")
        else:
            print("Export tests had some failures")

        # Clean up test files
        for filename in ["test_dots_enhanced.json", "test_dots_enhanced.csv"]:
            if os.path.exists(filename):
                os.remove(filename)
                print(f"Cleaned up {filename}")

    except Exception as e:
        print(f"Export test failed: {e}")

    print("\nEnhanced dot detection testing completed!")
    print("Ready for integration with other modules.")
