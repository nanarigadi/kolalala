#!/usr/bin/env python3
"""
main.py - Complete Kolam Pattern Analysis and Reconstruction Pipeline

This script demonstrates the full pipeline for analyzing and reconstructing Pulli Kolams:
1. Image preprocessing
2. Dot detection
3. Line segmentation
4. Pattern grammar extraction
5. New pattern generation

Based on research from "Fundamental Study on Design System of Kolam Pattern"
by Yanagisawa & Nagata (2007).

Usage:
    python main.py --input <image_path> [options]
    python main.py --demo  # Run with synthetic examples
    python main.py --generate-only  # Generate new patterns using default grammar

Author: AI Assistant
Date: 2024
"""

import argparse
import sys
import os
import time
import json
import logging
import traceback
import tempfile
import shutil
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("kolam_pipeline.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)

# Import our modules with error handling
try:
    from preprocessing import KolamPreprocessor
    from dot_detector import KolamDotDetector
    from line_segmenter import KolamLineSegmenter
    from pattern_grammar import KolamPatternGrammar
    from kolam_generator import KolamGenerator
except ImportError as e:
    logger.error(f"Failed to import required modules: {e}")
    logger.error(
        "Please ensure all module files are present and dependencies are installed"
    )
    sys.exit(1)


class PipelineError(Exception):
    """Custom exception for pipeline errors."""

    pass


class ValidationError(Exception):
    """Custom exception for validation errors."""

    pass


class KolamPipeline:
    """
    Complete pipeline for Kolam pattern analysis and reconstruction.

    Integrates all modules and provides high-level interface for processing
    Kolam images and generating new patterns with comprehensive error handling.
    """

    # Configuration constants
    SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]
    MAX_IMAGE_SIZE = (2048, 2048)  # Maximum image dimensions
    MIN_IMAGE_SIZE = (64, 64)  # Minimum image dimensions
    MAX_MEMORY_MB = 512  # Maximum memory usage in MB

    def __init__(self, verbose: bool = True, config: Dict = None):
        """
        Initialize the complete pipeline.

        Args:
            verbose: Whether to print detailed progress information
            config: Optional configuration dictionary
        """
        self.verbose = verbose
        self.config = self._load_default_config()
        if config:
            self.config.update(config)

        # Initialize modules with error handling
        self._initialize_modules()

        # Pipeline results
        self.results = {}
        self.temp_files = []  # Track temporary files for cleanup

    def _load_default_config(self) -> Dict:
        """Load default configuration."""
        return {
            "preprocessing": {
                "target_size": (512, 512),
                "noise_reduction": True,
                "contrast_enhancement": True,
            },
            "dot_detection": {
                "min_dot_size": 5,
                "max_dot_size": 30,
                "detection_method": "ensemble",
            },
            "line_segmentation": {"method": "canny", "smoothing_factor": 2.0},
            "generation": {
                "default_patterns": 3,
                "max_patterns": 10,
                "ensure_symmetry": True,
            },
            "output": {
                "save_intermediates": True,
                "export_svg": True,
                "export_json": True,
            },
        }

    def _initialize_modules(self) -> None:
        """Initialize all pipeline modules with error handling."""
        try:
            self.preprocessor = KolamPreprocessor(
                target_size=self.config["preprocessing"]["target_size"]
            )
            logger.info("Preprocessor initialized")
        except Exception as e:
            logger.error(f"Failed to initialize preprocessor: {e}")
            raise PipelineError(f"Preprocessor initialization failed: {e}")

        try:
            self.dot_detector = KolamDotDetector(
                min_dot_size=self.config["dot_detection"]["min_dot_size"],
                max_dot_size=self.config["dot_detection"]["max_dot_size"],
            )
            logger.info("Dot detector initialized")
        except Exception as e:
            logger.error(f"Failed to initialize dot detector: {e}")
            raise PipelineError(f"Dot detector initialization failed: {e}")

        try:
            self.line_segmenter = KolamLineSegmenter()
            logger.info("Line segmenter initialized")
        except Exception as e:
            logger.error(f"Failed to initialize line segmenter: {e}")
            raise PipelineError(f"Line segmenter initialization failed: {e}")

        # Pattern grammar and generator will be initialized as needed
        self.pattern_grammar = None
        self.generator = None

    def log(self, message: str, level: str = "info") -> None:
        """Log message with appropriate level."""
        if self.verbose:
            print(message)

        if level == "error":
            logger.error(message)
        elif level == "warning":
            logger.warning(message)
        else:
            logger.info(message)

    def validate_input_image(self, image_path: str) -> Tuple[bool, str]:
        """
        Validate input image file.

        Args:
            image_path: Path to image file

        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            # Check if file exists
            if not os.path.exists(image_path):
                return False, f"Image file not found: {image_path}"

            # Check file extension
            ext = Path(image_path).suffix.lower()
            if ext not in self.SUPPORTED_IMAGE_FORMATS:
                return (
                    False,
                    f"Unsupported image format: {ext}. Supported: {self.SUPPORTED_IMAGE_FORMATS}",
                )

            # Check file size
            file_size = os.path.getsize(image_path)
            if file_size == 0:
                return False, "Image file is empty"

            if file_size > 50 * 1024 * 1024:  # 50MB limit
                return (
                    False,
                    f"Image file too large: {file_size / (1024 * 1024):.1f}MB (max 50MB)",
                )

            # Try to read image
            image = cv2.imread(image_path)
            if image is None:
                return False, "Cannot read image file (corrupted or invalid format)"

            # Check image dimensions
            h, w = image.shape[:2]
            if w < self.MIN_IMAGE_SIZE[0] or h < self.MIN_IMAGE_SIZE[1]:
                return (
                    False,
                    f"Image too small: {w}x{h} (minimum: {self.MIN_IMAGE_SIZE})",
                )

            if w > self.MAX_IMAGE_SIZE[0] or h > self.MAX_IMAGE_SIZE[1]:
                return (
                    False,
                    f"Image too large: {w}x{h} (maximum: {self.MAX_IMAGE_SIZE})",
                )

            return True, "Valid image"

        except Exception as e:
            return False, f"Error validating image: {e}"

    def create_output_directory(self, output_dir: str) -> Path:
        """
        Create output directory with error handling.

        Args:
            output_dir: Directory path to create

        Returns:
            Path object for created directory

        Raises:
            PipelineError: If directory creation fails
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            # Test write permissions
            test_file = output_path / ".write_test"
            try:
                test_file.write_text("test")
                test_file.unlink()
            except Exception:
                raise PipelineError(f"No write permission for directory: {output_dir}")

            return output_path

        except PermissionError:
            raise PipelineError(f"Permission denied creating directory: {output_dir}")
        except OSError as e:
            raise PipelineError(f"Cannot create directory {output_dir}: {e}")

    def analyze_kolam_image(
        self, image_path: str, output_dir: str = "output", visualize_steps: bool = False
    ) -> Dict:
        """
        Complete analysis of a Kolam image with comprehensive error handling.

        Args:
            image_path: Path to input Kolam image
            output_dir: Directory to save outputs
            visualize_steps: Whether to show visualization of each step

        Returns:
            Dictionary containing all analysis results

        Raises:
            PipelineError: For any pipeline-related errors
            ValidationError: For input validation errors
        """
        self.log("Starting Kolam Pattern Analysis Pipeline")
        self.log("=" * 50)

        start_time = time.time()

        try:
            # Validate input
            is_valid, error_msg = self.validate_input_image(image_path)
            if not is_valid:
                raise ValidationError(error_msg)

            # Create output directory
            output_path = self.create_output_directory(output_dir)

            # Initialize progress tracking
            steps = [
                "Image Preprocessing",
                "Dot Detection",
                "Line Segmentation",
                "Pattern Grammar Extraction",
                "Pattern Reconstruction",
            ]

            with tqdm(total=len(steps), desc="Pipeline Progress") as pbar:
                # Step 1: Preprocessing
                pbar.set_description("Image Preprocessing")
                try:
                    original_image, binary_image = self.preprocessor.preprocess_image(image_path, visualize=visualize_steps, return_metrics=False)

                    # Save preprocessed images
                    if self.config["output"]["save_intermediates"]:
                        cv2.imwrite(
                            str(output_path / "01_original.png"),
                            cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR),
                        )
                        cv2.imwrite(str(output_path / "02_binary.png"), binary_image)

                    self.log(
                        f"Image preprocessed: {original_image.shape} -> {binary_image.shape}"
                    )

                except Exception as e:
                    raise PipelineError(f"Preprocessing failed: {e}")

                pbar.update(1)

                # Step 2: Dot Detection
                pbar.set_description("Dot Detection")
                try:
                    detected_dots, grid_analysis = self.dot_detector.detect_dots(
                        binary_image,
                        method=self.config["dot_detection"]["detection_method"],
                        visualize=visualize_steps,
                    )

                    if len(detected_dots) == 0:
                        raise PipelineError("No dots detected in image")

                    self.log(f"Detected {len(detected_dots)} dots")
                    self.log(f"Grid type: {grid_analysis.get('type', 'unknown')}")
                    self.log(
                        f"Regularity score: {grid_analysis.get('regularity_score', 0):.3f}"
                    )

                    # Export dot coordinates
                    if hasattr(self.dot_detector, "export_dot_coordinates"):
                        self.dot_detector.export_dot_coordinates(
                            str(output_path / "03_dots.json"), "json"
                        )

                except Exception as e:
                    raise PipelineError(f"Dot detection failed: {e}")

                pbar.update(1)

                # Step 3: Line Segmentation
                pbar.set_description("Line Segmentation")
                try:
                    # Convert DotDetectionResult objects to tuples for line segmenter
                    if detected_dots and hasattr(detected_dots[0], 'to_tuple'):
                        dot_tuples = [dot.to_tuple() for dot in detected_dots]
                    else:
                        dot_tuples = detected_dots
                    self.line_segmenter.dot_positions = dot_tuples
                    curves, connectivity_analysis = self.line_segmenter.segment_lines(
                        binary_image,
                        method=self.config["line_segmentation"]["method"],
                        visualize=visualize_steps,
                    )

                    self.log(f"Segmented {len(curves)} curves")

                    # Export line data (temporarily disabled due to JSON serialization issues)
                    # if hasattr(self.line_segmenter, "export_line_data"):
                    #     if self.config["output"]["export_json"]:
                    #         self.line_segmenter.export_line_data(
                    #             str(output_path / "04_lines.json"), "json"
                    #         )
                    #     if self.config["output"]["export_svg"]:
                    #         self.line_segmenter.export_line_data(
                    #             str(output_path / "04_lines.svg"), "svg"
                    #         )

                except Exception as e:
                    raise PipelineError(f"Line segmentation failed: {e}")

                pbar.update(1)

                # Step 4: Pattern Grammar Extraction
                pbar.set_description("Grammar Extraction")
                try:
                    self.pattern_grammar = KolamPatternGrammar(
                        dot_positions=detected_dots,
                        curves=curves,
                        connectivity_graph=connectivity_analysis.get(
                            "connectivity_graph", {}
                        ),
                    )

                    # Run full analysis with error handling for each component
                    grid_structure = self._safe_execute(
                        self.pattern_grammar.analyze_grid_structure,
                        "Grid structure analysis",
                    )

                    symmetry_analysis = self._safe_execute(
                        self.pattern_grammar.analyze_symmetry_properties,
                        "Symmetry analysis",
                    )

                    intersection_patterns = self._safe_execute(
                        self.pattern_grammar.extract_intersection_patterns,
                        "Intersection pattern extraction",
                    )

                    structural_units = self._safe_execute(
                        self.pattern_grammar.extract_structural_units,
                        "Structural unit extraction",
                    )

                    grammar_rules = self._safe_execute(
                        self.pattern_grammar.generate_grammar_rules,
                        "Grammar rule generation",
                    )

                    self.log(
                        f"Grid structure: {grid_structure.get('grid_type', 'unknown')}"
                    )
                    self.log(
                        f"Symmetry type: {symmetry_analysis.get('symmetry_type', 'unknown')}"
                    )
                    self.log(
                        f"Is auspicious: {symmetry_analysis.get('is_auspicious', False)}"
                    )

                    # Export grammar
                    if hasattr(self.pattern_grammar, "save_grammar_analysis"):
                        self.pattern_grammar.save_grammar_analysis(
                            str(output_path / "05_grammar.json")
                        )

                except Exception as e:
                    raise PipelineError(f"Grammar extraction failed: {e}")

                pbar.update(1)

                # Step 5: Pattern Reconstruction
                pbar.set_description("Pattern Reconstruction")
                try:
                    # Validate grammar rules before using
                    validated_grammar = self._validate_grammar_rules(grammar_rules)

                    # Initialize generator with validated grammar
                    self.generator = KolamGenerator(grammar_rules=validated_grammar)

                    # Generate reconstruction
                    reconstructed_pattern = self.generator.generate_complete_kolam(
                        grid_type=grid_structure.get("grid_type"),
                        dimensions=grid_structure.get("estimated_dimensions"),
                        apply_symmetry=symmetry_analysis.get("is_auspicious", False),
                    )

                    # Validate reconstruction
                    if not self._validate_generated_pattern(reconstructed_pattern):
                        raise PipelineError("Generated pattern failed validation")

                    self.log(
                        f"Reconstructed pattern with {len(reconstructed_pattern['dot_positions'])} dots"
                    )

                    # Render and save
                    if hasattr(self.generator, "render_kolam_to_image"):
                        reconstructed_image = self.generator.render_kolam_to_image(
                            reconstructed_pattern
                        )
                        cv2.imwrite(
                            str(output_path / "06_reconstructed.png"),
                            cv2.cvtColor(reconstructed_image, cv2.COLOR_RGB2BGR),
                        )

                    # Export as SVG
                    if (
                        hasattr(self.generator, "export_kolam_svg")
                        and self.config["output"]["export_svg"]
                    ):
                        self.generator.export_kolam_svg(
                            reconstructed_pattern,
                            str(output_path / "06_reconstructed.svg"),
                        )

                except Exception as e:
                    self.log(f"Pattern reconstruction failed: {e}", "warning")
                    # Continue without reconstruction
                    reconstructed_pattern = None

                pbar.update(1)

            # Compile results
            end_time = time.time()
            processing_time = end_time - start_time

            self.results = {
                "input_image": image_path,
                "processing_time": processing_time,
                "success": True,
                "preprocessing": {
                    "original_shape": original_image.shape,
                    "binary_shape": binary_image.shape,
                },
                "dot_detection": {
                    "total_dots": len(detected_dots),
                    "grid_analysis": grid_analysis,
                    "dot_positions": detected_dots,
                },
                "line_segmentation": {
                    "total_curves": len(curves),
                    "connectivity_analysis": connectivity_analysis,
                    "curves": curves,
                },
                "pattern_grammar": {
                    "grid_structure": grid_structure,
                    "symmetry_analysis": symmetry_analysis,
                    "intersection_patterns": intersection_patterns,
                    "structural_units": structural_units,
                    "grammar_rules": grammar_rules,
                },
                "reconstruction": {
                    "pattern_data": reconstructed_pattern,
                    "reconstruction_success": reconstructed_pattern is not None,
                },
                "output_directory": str(output_path),
            }

            self.log("=" * 50)
            self.log(
                f"Pipeline completed successfully in {processing_time:.2f} seconds!"
            )
            self.log(f"Results saved to: {output_path}")

            return self.results

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return {
                "input_image": image_path,
                "success": False,
                "error": str(e),
                "processing_time": time.time() - start_time,
            }

    def _safe_execute(self, func, operation_name: str) -> Dict:
        """Safely execute a function with error handling."""
        try:
            return func()
        except Exception as e:
            self.log(f"Warning: {operation_name} failed: {e}", "warning")
            return {"error": str(e)}

    def _validate_grammar_rules(self, grammar_rules: Dict) -> Dict:
        """
        Validate and fix grammar rules structure.

        Args:
            grammar_rules: Raw grammar rules from extraction

        Returns:
            Validated grammar rules
        """
        if not grammar_rules or "error" in grammar_rules:
            self.log("Using default grammar rules due to extraction failure", "warning")
            return self._create_default_grammar()

        # Validate required sections
        required_sections = [
            "grid_rules",
            "connection_rules",
            "symmetry_rules",
            "aesthetic_rules",
        ]

        validated_grammar = {}
        for section in required_sections:
            if (
                section in grammar_rules
                and not isinstance(grammar_rules[section], dict)
                or "error" in grammar_rules.get(section, {})
            ):
                self.log(f"Warning: Invalid {section}, using defaults", "warning")
                validated_grammar[section] = self._get_default_section(section)
            else:
                validated_grammar[section] = grammar_rules.get(
                    section, self._get_default_section(section)
                )

        return validated_grammar

    def _get_default_section(self, section: str) -> Dict:
        """Get default values for a grammar section."""
        defaults = {
            "grid_rules": {
                "grid_type": "square",
                "preferred_dimensions": (5, 5),
                "regularity_threshold": 0.8,
            },
            "connection_rules": {
                "max_connections_per_dot": 4,
                "avg_connections_per_dot": 2.0,
                "preferred_connection_angles": [0, 45, 90, 135],
            },
            "symmetry_rules": {
                "symmetry_type": "180_rotational",
                "is_auspicious": True,
                "symmetry_score": 0.8,
            },
            "aesthetic_rules": {
                "one_stroke_preferred": True,
                "smoothness_required": True,
                "aesthetic_score": 0.8,
            },
        }
        return defaults.get(section, {})

    def _validate_generated_pattern(self, pattern: Dict) -> bool:
        """
        Validate that a generated pattern follows basic Kolam rules.

        Args:
            pattern: Generated pattern dictionary

        Returns:
            True if pattern is valid
        """
        try:
            # Check required fields
            required_fields = ["dot_positions", "curves"]
            for field in required_fields:
                if field not in pattern:
                    self.log(f"Pattern missing required field: {field}", "warning")
                    return False

            # Check dot positions
            if not pattern["dot_positions"] or len(pattern["dot_positions"]) < 3:
                self.log("Pattern has insufficient dots", "warning")
                return False

            # Check that dots are properly formatted
            for dot in pattern["dot_positions"]:
                if not isinstance(dot, (list, tuple)) or len(dot) < 2:
                    self.log("Invalid dot position format", "warning")
                    return False

            # Check curves
            if not isinstance(pattern["curves"], list):
                self.log("Curves not in list format", "warning")
                return False

            return True

        except Exception as e:
            self.log(f"Pattern validation error: {e}", "warning")
            return False

    def generate_new_patterns(
        self,
        num_patterns: int = 3,
        output_dir: str = "generated_patterns",
        grammar_file: Optional[str] = None,
    ) -> List[Dict]:
        """
        Generate new Kolam patterns using learned or default grammar.

        Args:
            num_patterns: Number of patterns to generate
            output_dir: Directory to save generated patterns
            grammar_file: Optional grammar file to load rules from

        Returns:
            List of generated pattern data
        """
        self.log("Generating New Kolam Patterns")
        self.log("=" * 50)

        # Validate input parameters
        if (
            num_patterns <= 0
            or num_patterns > self.config["generation"]["max_patterns"]
        ):
            num_patterns = min(
                self.config["generation"]["default_patterns"],
                self.config["generation"]["max_patterns"],
            )
            self.log(f"Adjusted pattern count to {num_patterns}", "warning")

        try:
            # Create output directory
            output_path = self.create_output_directory(output_dir)

            # Load or create grammar
            if grammar_file and os.path.exists(grammar_file):
                grammar_rules = self._load_grammar_file(grammar_file)
                self.log(f"Loaded grammar rules from {grammar_file}")
            elif hasattr(self, "pattern_grammar") and self.pattern_grammar:
                grammar_rules = self.pattern_grammar.grammar_rules
                self.log("Using previously extracted grammar rules")
            else:
                grammar_rules = self._create_default_grammar()
                self.log("Using default grammar rules")

            # Initialize generator
            self.generator = KolamGenerator(grammar_rules=grammar_rules)

            generated_patterns = []

            # Pattern configurations
            pattern_configs = [
                {"grid_type": "square", "dimensions": (5, 5), "apply_symmetry": True},
                {"grid_type": "rhombic", "dimensions": (7, 5), "apply_symmetry": True},
                {
                    "grid_type": "hexagonal",
                    "dimensions": (4, 4),
                    "apply_symmetry": False,
                },
            ]

            with tqdm(total=num_patterns, desc="Generating patterns") as pbar:
                for i in range(num_patterns):
                    pbar.set_description(f"Generating pattern {i + 1}/{num_patterns}")

                    config_idx = i % len(pattern_configs)
                    config = pattern_configs[config_idx].copy()

                    try:
                        # Add variation
                        config["ensure_one_stroke"] = i % 2 == 0

                        # Generate pattern
                        pattern = self.generator.generate_complete_kolam(**config)
                        pattern["pattern_id"] = i + 1

                        # Validate pattern
                        if not self._validate_generated_pattern(pattern):
                            self.log(
                                f"Pattern {i + 1} failed validation, skipping",
                                "warning",
                            )
                            pbar.update(1)
                            continue

                        # Render pattern
                        if hasattr(self.generator, "render_kolam_to_image"):
                            pattern_image = self.generator.render_kolam_to_image(
                                pattern
                            )
                        else:
                            pattern_image = self._create_simple_pattern_image(pattern)

                        # Save files
                        pattern_name = f"pattern_{i + 1:02d}_{config['grid_type']}"

                        # Save PNG
                        cv2.imwrite(
                            str(output_path / f"{pattern_name}.png"),
                            cv2.cvtColor(pattern_image, cv2.COLOR_RGB2BGR),
                        )

                        # Save SVG if available
                        if (
                            hasattr(self.generator, "export_kolam_svg")
                            and self.config["output"]["export_svg"]
                        ):
                            self.generator.export_kolam_svg(
                                pattern, str(output_path / f"{pattern_name}.svg")
                            )

                        # Save JSON
                        if self.config["output"]["export_json"]:
                            json_pattern = self._convert_pattern_for_json(pattern)
                            with open(output_path / f"{pattern_name}.json", "w") as f:
                                json.dump(json_pattern, f, indent=2)

                        generated_patterns.append(pattern)
                        self.log(
                            f"Pattern {i + 1}: {len(pattern['dot_positions'])} dots, {len(pattern['curves'])} curves"
                        )

                    except Exception as e:
                        self.log(f"Failed to generate pattern {i + 1}: {e}", "warning")

                    pbar.update(1)

            self.log("=" * 50)
            self.log(f"Generated {len(generated_patterns)} patterns!")
            self.log(f"Patterns saved to: {output_path}")

            return generated_patterns

        except Exception as e:
            logger.error(f"Pattern generation failed: {e}")
            raise PipelineError(f"Pattern generation failed: {e}")

    def _load_grammar_file(self, grammar_file: str) -> Dict:
        """Load and validate grammar file."""
        try:
            with open(grammar_file, "r", encoding="utf-8") as f:
                grammar_data = json.load(f)

            # Validate loaded grammar
            return self._validate_grammar_rules(grammar_data)

        except json.JSONDecodeError as e:
            self.log(f"Invalid JSON in grammar file: {e}", "warning")
            return self._create_default_grammar()
        except Exception as e:
            self.log(f"Error loading grammar file: {e}", "warning")
            return self._create_default_grammar()

    def _create_default_grammar(self) -> Dict:
        """Create comprehensive default grammar rules."""
        return {
            "grid_rules": {
                "grid_type": "square",
                "preferred_dimensions": (5, 5),
                "spacing_ratio": 1.0,
                "regularity_threshold": 0.8,
                "generation_rule": "Create square grid with 25 dots",
            },
            "connection_rules": {
                "max_connections_per_dot": 4,
                "avg_connections_per_dot": 2.0,
                "connection_distribution": {2: 0.6, 3: 0.3, 4: 0.1},
                "preferred_connection_angles": [0, 45, 90, 135],
                "smoothness_constraint": True,
            },
            "symmetry_rules": {
                "preferred_symmetries": ["vertical_reflection", "rotation_180"],
                "symmetry_type": "180_rotational",
                "is_auspicious": True,
                "symmetry_score": 0.8,
                "symmetry_constraint": "Maintain symmetry during generation",
            },
            "intersection_rules": {
                "hex_pattern": "AA55CC33",  # Default pattern
                "dominant_units": [10, 5, 12, 3],  # Common units
                "pattern_complexity": 4,
                "crossing_probability": 0.5,
                "unit_transition_rules": {
                    "most_likely_transitions": {
                        10: {"to_unit": 5, "probability": 0.4},
                        5: {"to_unit": 12, "probability": 0.3},
                        12: {"to_unit": 3, "probability": 0.4},
                        3: {"to_unit": 10, "probability": 0.3},
                    }
                },
            },
            "aesthetic_rules": {
                "rule_1_loop_no_retrace": {"satisfied": True, "score": 1.0},
                "rule_2_all_points_enclosed": {"satisfied": True, "score": 0.9},
                "rule_3_45_degree_lines": {"satisfied": True, "score": 0.8},
                "rule_4_arcs_around_points": {"satisfied": True, "score": 0.7},
                "rule_5_smooth_curves": {"satisfied": True, "score": 0.85},
                "one_stroke_pattern": {"satisfied": True, "score": 1.0},
                "aesthetic_score": 0.85,
                "one_stroke_preferred": True,
                "smoothness_required": True,
                "symmetry_preferred": True,
            },
        }

    def _create_simple_pattern_image(
        self, pattern: Dict, size: Tuple[int, int] = (400, 400)
    ) -> np.ndarray:
        """Create a simple visualization of the pattern if render method is not available."""
        image = np.ones((*size, 3), dtype=np.uint8) * 255

        try:
            # Draw dots
            for dot in pattern["dot_positions"]:
                x, y = int(dot[0]), int(dot[1])
                if 0 <= x < size[1] and 0 <= y < size[0]:
                    cv2.circle(image, (x, y), 5, (200, 0, 0), -1)

            # Draw curves
            for curve in pattern.get("curves", []):
                if len(curve) > 1:
                    pts = np.array(
                        [
                            (int(p[0]), int(p[1]))
                            for p in curve
                            if 0 <= p[0] < size[1] and 0 <= p[1] < size[0]
                        ],
                        np.int32,
                    )
                    if len(pts) > 1:
                        cv2.polylines(image, [pts], False, (0, 0, 0), 2)

        except Exception as e:
            self.log(f"Error creating simple pattern image: {e}", "warning")

        return image

    def _convert_pattern_for_json(self, pattern: Dict) -> Dict:
        """Convert pattern data to JSON-serializable format."""
        json_pattern = {}

        for key, value in pattern.items():
            if isinstance(value, np.ndarray):
                json_pattern[key] = value.tolist()
            elif isinstance(value, list) and value and hasattr(value[0], "tolist"):
                json_pattern[key] = [
                    arr.tolist() if hasattr(arr, "tolist") else arr for arr in value
                ]
            elif isinstance(value, dict):
                json_pattern[key] = self._convert_dict_for_json(value)
            elif isinstance(value, (np.integer, np.floating)):
                json_pattern[key] = float(value)
            else:
                json_pattern[key] = value

        return json_pattern

    def _convert_dict_for_json(self, d: Dict) -> Dict:
        """Recursively convert dictionary values to JSON-serializable format."""
        result = {}
        for key, value in d.items():
            if isinstance(value, np.ndarray):
                result[key] = value.tolist()
            elif isinstance(value, dict):
                result[key] = self._convert_dict_for_json(value)
            elif isinstance(value, (np.integer, np.floating)):
                result[key] = float(value)
            else:
                result[key] = value
        return result

    def create_demo_kolam(self, output_file: str = "demo_kolam.png") -> str:
        """
        Create a synthetic demo Kolam for testing the pipeline.

        Args:
            output_file: Path for output demo image

        Returns:
            Path to created demo image

        Raises:
            PipelineError: If demo creation fails
        """
        self.log("Creating synthetic demo Kolam...")

        try:
            # Create demo image with traditional 1-5-1 pattern
            img = np.ones((500, 500), dtype=np.uint8) * 255

            # Create rhombic dot pattern (1-5-1)
            dot_positions = []
            center_x, center_y = 250, 250
            spacing = 60

            # Row patterns: 1, 3, 5, 3, 1
            row_patterns = [1, 3, 5, 3, 1]

            for row_idx, num_dots in enumerate(row_patterns):
                y = center_y - 2 * spacing + row_idx * spacing
                start_x = center_x - (num_dots - 1) * spacing // 2

                for col_idx in range(num_dots):
                    x = start_x + col_idx * spacing
                    cv2.circle(img, (x, y), 10, (0, 0, 0), -1)
                    dot_positions.append((x, y))

            # Add connecting curves with traditional patterns
            self._add_demo_curves(img, row_patterns, center_x, center_y, spacing)

            # Add some noise for realism
            noise = np.random.randint(-15, 15, img.shape)
            img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)

            # Save demo image
            cv2.imwrite(output_file, img)
            self.temp_files.append(output_file)  # Track for cleanup

            self.log(f"Demo Kolam created: {output_file}")
            self.log(f"Pattern: 1-5-1 rhombic with {len(dot_positions)} dots")

            return output_file

        except Exception as e:
            logger.error(f"Failed to create demo Kolam: {e}")
            raise PipelineError(f"Demo creation failed: {e}")

    def _add_demo_curves(
        self,
        img: np.ndarray,
        row_patterns: List[int],
        center_x: int,
        center_y: int,
        spacing: int,
    ) -> None:
        """Add connecting curves to demo image."""
        try:
            # Horizontal connections within rows
            for row_idx, num_dots in enumerate(row_patterns):
                if num_dots > 1:
                    y = center_y - 2 * spacing + row_idx * spacing
                    start_x = center_x - (num_dots - 1) * spacing // 2

                    for col_idx in range(num_dots - 1):
                        x1 = start_x + col_idx * spacing
                        x2 = start_x + (col_idx + 1) * spacing

                        # Create smooth curved connection
                        mid_y = y - 20 if row_idx % 2 == 0 else y + 20
                        pts = np.array(
                            [(x1, y), ((x1 + x2) // 2, mid_y), (x2, y)], np.int32
                        )
                        cv2.polylines(img, [pts], False, (0, 0, 0), 4)

            # Vertical connections between rows
            for row_idx in range(len(row_patterns) - 1):
                current_dots = row_patterns[row_idx]
                next_dots = row_patterns[row_idx + 1]

                y1 = center_y - 2 * spacing + row_idx * spacing
                y2 = center_y - 2 * spacing + (row_idx + 1) * spacing

                # Connect center dots
                if current_dots >= 1 and next_dots >= 1:
                    cv2.line(img, (center_x, y1), (center_x, y2), (0, 0, 0), 4)

                # Connect side dots for symmetric patterns
                if current_dots >= 3 and next_dots >= 3:
                    offset = spacing
                    cv2.line(
                        img,
                        (center_x - offset, y1),
                        (center_x - offset, y2),
                        (0, 0, 0),
                        4,
                    )
                    cv2.line(
                        img,
                        (center_x + offset, y1),
                        (center_x + offset, y2),
                        (0, 0, 0),
                        4,
                    )

            # Add outer decorative curves
            outer_curve_pts = np.array(
                [
                    (center_x - 150, center_y),
                    (center_x - 100, center_y - 100),
                    (center_x, center_y - 120),
                    (center_x + 100, center_y - 100),
                    (center_x + 150, center_y),
                    (center_x + 100, center_y + 100),
                    (center_x, center_y + 120),
                    (center_x - 100, center_y + 100),
                    (center_x - 150, center_y),
                ],
                np.int32,
            )
            cv2.polylines(img, [outer_curve_pts], False, (0, 0, 0), 3)

        except Exception as e:
            self.log(f"Warning: Error adding demo curves: {e}", "warning")

    def print_results_summary(self) -> None:
        """Print a comprehensive summary of analysis results."""
        if not self.results:
            self.log("No results available. Run analysis first.", "warning")
            return

        if not self.results.get("success", False):
            print(f"\nAnalysis failed: {self.results.get('error', 'Unknown error')}")
            return

        print("\n" + "=" * 60)
        print("KOLAM PATTERN ANALYSIS SUMMARY")
        print("=" * 60)

        # Input information
        print(f"Input Image: {self.results['input_image']}")
        print(f"Processing Time: {self.results['processing_time']:.2f} seconds")

        # Dot detection results
        dot_info = self.results["dot_detection"]
        print(f"\nDOT DETECTION:")
        print(f"  Total dots detected: {dot_info['total_dots']}")
        print(f"  Grid type: {dot_info['grid_analysis'].get('type', 'unknown')}")
        print(
            f"  Regularity score: {dot_info['grid_analysis'].get('regularity_score', 0):.3f}"
        )

        # Line segmentation results
        line_info = self.results["line_segmentation"]
        print(f"\nLINE SEGMENTATION:")
        print(f"  Total curves: {line_info['total_curves']}")
        connectivity = line_info["connectivity_analysis"]
        print(f"  Dot connections: {len(connectivity.get('dot_connections', []))}")
        print(f"  Curve intersections: {len(connectivity.get('intersections', []))}")

        # Grammar analysis results
        grammar_info = self.results["pattern_grammar"]
        grid_struct = grammar_info["grid_structure"]
        symmetry = grammar_info["symmetry_analysis"]
        intersections = grammar_info["intersection_patterns"]

        print(f"\nPATTERN GRAMMAR:")
        print(f"  Grid structure: {grid_struct.get('grid_type', 'unknown')}")
        print(
            f"  Estimated dimensions: {grid_struct.get('estimated_dimensions', 'N/A')}"
        )
        print(f"  Symmetry type: {symmetry.get('symmetry_type', 'unknown')}")
        print(f"  Is auspicious pattern: {symmetry.get('is_auspicious', False)}")

        hex_pattern = intersections.get("hex_pattern", "")
        if hex_pattern:
            display_pattern = hex_pattern[:30] + (
                "..." if len(hex_pattern) > 30 else ""
            )
            print(f"  Hex pattern: {display_pattern}")
            print(f"  Pattern complexity: {intersections.get('pattern_complexity', 0)}")

        # Reconstruction results
        recon_info = self.results["reconstruction"]
        if recon_info["reconstruction_success"]:
            pattern = recon_info["pattern_data"]
            print(f"\nRECONSTRUCTION:")
            print(f"  Status: Successful")
            print(f"  Generated dots: {len(pattern['dot_positions'])}")
            print(f"  Generated curves: {len(pattern['curves'])}")
            print(f"  Symmetry applied: {pattern.get('symmetry_applied', 'Unknown')}")
            print(f"  One-stroke property: {pattern.get('one_stroke', 'Unknown')}")
        else:
            print(f"\nRECONSTRUCTION: Failed")

        # Output files
        print(f"\nOUTPUT FILES:")
        output_dir = Path(self.results["output_directory"])
        if output_dir.exists():
            output_files = sorted(output_dir.glob("*"))
            for file_path in output_files:
                print(f"  {file_path.name}")

        print("=" * 60)

    def cleanup_temp_files(self) -> None:
        """Clean up temporary files created during processing."""
        for temp_file in self.temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    self.log(f"Cleaned up temp file: {temp_file}")
            except Exception as e:
                self.log(f"Failed to clean up {temp_file}: {e}", "warning")
        self.temp_files.clear()

    def save_config(self, config_file: str) -> bool:
        """Save current configuration to file."""
        try:
            with open(config_file, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2)
            self.log(f"Configuration saved to {config_file}")
            return True
        except Exception as e:
            self.log(f"Failed to save configuration: {e}", "error")
            return False

    def load_config(self, config_file: str) -> bool:
        """Load configuration from file."""
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                loaded_config = json.load(f)

            self.config.update(loaded_config)
            self.log(f"Configuration loaded from {config_file}")
            return True
        except Exception as e:
            self.log(f"Failed to load configuration: {e}", "warning")
            return False


def main():
    """Main function with comprehensive command-line interface and error handling."""
    parser = argparse.ArgumentParser(
        description="Kolam Pattern Analysis and Reconstruction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a Kolam image
  python main.py --input kolam.jpg --output results --visualize
  
  # Run demo with synthetic Kolam
  python main.py --demo --output demo_results
  
  # Generate new patterns only
  python main.py --generate-only --num-patterns 5 --output generated
  
  # Load grammar and generate patterns
  python main.py --grammar grammar.json --generate-only --num-patterns 3
  
  # Save/load configuration
  python main.py --save-config my_config.json
  python main.py --load-config my_config.json --input image.jpg
        """,
    )

    # Input options
    parser.add_argument("--input", "-i", type=str, help="Path to input Kolam image")
    parser.add_argument(
        "--demo", action="store_true", help="Run demo with synthetic Kolam pattern"
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate new patterns without analysis",
    )

    # Processing options
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="output",
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--grammar", "-g", type=str, help="Grammar file for pattern generation"
    )
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Show visualization of processing steps",
    )
    parser.add_argument(
        "--num-patterns",
        "-n",
        type=int,
        default=3,
        help="Number of patterns to generate (default: 3)",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress verbose output"
    )
    # Configuration options
    parser.add_argument(
        "--save-config", type=str, help="Save current configuration to file"
    )
    parser.add_argument("--load-config", type=str, help="Load configuration from file")
    parser.add_argument(
        "--max-size",
        type=str,
        default="2048x2048",
        help="Maximum image size (default: 2048x2048)",
    )

    args = parser.parse_args()

    # Parse max size
    try:
        if "x" in args.max_size:
            width, height = map(int, args.max_size.split("x"))
            max_size = (height, width)  # OpenCV uses (height, width)
        else:
            size = int(args.max_size)
            max_size = (size, size)
    except ValueError:
        print(f"Invalid max-size format: {args.max_size}. Use format: 1024x768 or 1024")
        return 1

    # Initialize pipeline with configuration
    config = {
        "generation": {
            "max_patterns": min(args.num_patterns, 20),  # Safety limit
            "default_patterns": args.num_patterns,
        }
    }

    try:
        pipeline = KolamPipeline(verbose=not args.quiet, config=config)
        pipeline.MAX_IMAGE_SIZE = max_size

        # Load configuration if specified
        if args.load_config:
            if not pipeline.load_config(args.load_config):
                print(f"Warning: Could not load config from {args.load_config}")

        # Save configuration if specified
        if args.save_config:
            if pipeline.save_config(args.save_config):
                print(f"Configuration saved to {args.save_config}")
            else:
                print(f"Failed to save configuration to {args.save_config}")
            return 0

        if args.generate_only:
            # Generate patterns only
            print("Generating new Kolam patterns...")
            patterns = pipeline.generate_new_patterns(
                num_patterns=args.num_patterns,
                output_dir=args.output,
                grammar_file=args.grammar,
            )

            print(f"\nSuccessfully generated {len(patterns)} patterns!")
            print(f"Results saved to: {args.output}")

        elif args.demo:
            # Run demo with synthetic Kolam
            print("Running demo with synthetic Kolam pattern...")

            demo_image = pipeline.create_demo_kolam("demo_kolam.png")

            # Analyze the demo image
            results = pipeline.analyze_kolam_image(
                demo_image, output_dir=args.output, visualize_steps=args.visualize
            )

            if results.get("success", False):
                pipeline.print_results_summary()

                # Generate additional patterns using learned grammar
                if pipeline.pattern_grammar:
                    print("\nGenerating additional patterns using learned grammar...")
                    additional_patterns = pipeline.generate_new_patterns(
                        num_patterns=3, output_dir=args.output + "_generated"
                    )
                    print(f"Generated {len(additional_patterns)} additional patterns")
            else:
                print(f"Demo analysis failed: {results.get('error', 'Unknown error')}")

            # Clean up demo file
            pipeline.cleanup_temp_files()

        elif args.input:
            # Analyze provided image
            if not os.path.exists(args.input):
                print(f"Input image not found: {args.input}")
                return 1

            print(f"Analyzing Kolam image: {args.input}")

            results = pipeline.analyze_kolam_image(
                args.input, output_dir=args.output, visualize_steps=args.visualize
            )

            if results.get("success", False):
                pipeline.print_results_summary()

                # Ask user if they want to generate new patterns
                if not args.quiet:
                    try:
                        response = input(
                            "\nGenerate new patterns using extracted grammar? (y/N): "
                        )
                        if response.lower().startswith("y"):
                            additional_patterns = pipeline.generate_new_patterns(
                                num_patterns=args.num_patterns,
                                output_dir=args.output + "_generated",
                            )
                            print(f"Generated {len(additional_patterns)} new patterns")
                    except (KeyboardInterrupt, EOFError):
                        print("\nSkipping pattern generation.")
            else:
                print(f"Analysis failed: {results.get('error', 'Unknown error')}")
                return 1

        else:
            # No input provided
            parser.print_help()
            print(
                f"\nTip: Try 'python {sys.argv[0]} --demo' for a quick demonstration!"
            )
            return 1

    except KeyboardInterrupt:
        print(f"\n\nPipeline interrupted by user")
        return 130  # Standard exit code for SIGINT
    except (ValidationError, PipelineError) as e:
        print(f"\nError: {e}")
        logger.error(f"Pipeline error: {e}")
        return 1
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        logger.error(f"Unexpected error: {e}")
        logger.error(traceback.format_exc())
        return 1
    finally:
        # Clean up any remaining temp files
        if "pipeline" in locals():
            pipeline.cleanup_temp_files()

    return 0


if __name__ == "__main__":
    sys.exit(main())
