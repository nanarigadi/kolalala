"""
preprocessing.py - Kolam Image Preprocessing Module

Research Background (Classical CV + Deep Learning):
- Classical preprocessing follows standard computer vision pipelines used in document analysis
- Similar to handwriting recognition preprocessing (Zhang & Suen, 2004)
- Noise reduction techniques borrowed from medical image processing (Gonzalez & Woods)
- Adaptive thresholding particularly effective for varying lighting conditions in floor patterns
- Morphological operations help preserve structural integrity of thin lines (Soille, 2003)

Deep Learning Context:
- Modern preprocessing often uses learned normalization (BatchNorm in CNNs)
- However, traditional CV preprocessing still crucial for maintaining geometric relationships
- UNet and similar segmentation models perform better with clean, normalized inputs
- Histogram equalization improves feature extraction in subsequent CNN layers
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, Dict, List, Union
import os
import tempfile
import logging
from pathlib import Path
from enum import Enum
import warnings


class NoiseType(Enum):
    """Types of noise commonly found in Kolam images"""

    GAUSSIAN = "gaussian"
    SALT_PEPPER = "salt_pepper"
    SCAN_ARTIFACTS = "scan_artifacts"
    UNIFORM = "uniform"


class KolamMaterial(Enum):
    """Different Kolam drawing materials affecting preprocessing"""

    RICE_FLOUR = "rice_flour"
    CHALK = "chalk"
    DIGITAL = "digital"
    PAPER = "paper"
    UNKNOWN = "unknown"


class PreprocessingQuality:
    """Class to assess preprocessing quality metrics"""

    @staticmethod
    def calculate_contrast_ratio(image: np.ndarray) -> float:
        """Calculate Michelson contrast ratio"""
        if len(image.shape) > 2:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        max_intensity = np.max(image)
        min_intensity = np.min(image)

        if max_intensity + min_intensity == 0:
            return 0.0

        return (max_intensity - min_intensity) / (max_intensity + min_intensity)

    @staticmethod
    def estimate_noise_level(image: np.ndarray) -> float:
        """Estimate noise level using Laplacian variance"""
        if len(image.shape) > 2:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        return cv2.Laplacian(image, cv2.CV_64F).var()

    @staticmethod
    def calculate_sharpness(image: np.ndarray) -> float:
        """Calculate image sharpness using gradient magnitude"""
        if len(image.shape) > 2:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return np.mean(magnitude)


class KolamPreprocessor:
    """
    Preprocesses Kolam images for dot and line detection.

    Based on research showing Kolam patterns have:
    1. Regular dot grids as structural anchors
    2. Smooth curved lines connecting dots
    3. High contrast between pattern and background
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        material_type: KolamMaterial = KolamMaterial.UNKNOWN,
        adaptive_params: bool = True,
    ):
        """
        Initialize preprocessor with configurable parameters.

        Args:
            target_size: Target dimensions for resized images
            material_type: Type of Kolam material for parameter optimization
            adaptive_params: Whether to adapt parameters based on image characteristics
        """
        self.target_size = target_size
        self.material_type = material_type
        self.adaptive_params = adaptive_params
        self.quality_assessor = PreprocessingQuality()

        # Material-specific parameter presets
        self.material_params = {
            KolamMaterial.RICE_FLOUR: {
                "clahe_clip": 3.0,
                "clahe_grid": (8, 8),
                "denoise_strength": 12,
                "morph_kernel": (3, 3),
            },
            KolamMaterial.CHALK: {
                "clahe_clip": 2.0,
                "clahe_grid": (6, 6),
                "denoise_strength": 8,
                "morph_kernel": (2, 2),
            },
            KolamMaterial.DIGITAL: {
                "clahe_clip": 1.5,
                "clahe_grid": (4, 4),
                "denoise_strength": 5,
                "morph_kernel": (3, 3),
            },
            KolamMaterial.PAPER: {
                "clahe_clip": 2.5,
                "clahe_grid": (8, 8),
                "denoise_strength": 10,
                "morph_kernel": (3, 3),
            },
            KolamMaterial.UNKNOWN: {
                "clahe_clip": 2.0,
                "clahe_grid": (8, 8),
                "denoise_strength": 10,
                "morph_kernel": (3, 3),
            },
        }

        # Set up logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def validate_input_image(self, image: np.ndarray) -> bool:
        """
        Validate input image for processing suitability.

        Args:
            image: Input image array

        Returns:
            Boolean indicating if image is suitable for processing
        """
        if image is None or image.size == 0:
            self.logger.error("Empty or None image provided")
            return False

        h, w = image.shape[:2]

        # Check minimum dimensions
        if h < 64 or w < 64:
            self.logger.warning(f"Image too small: {w}x{h}. Minimum recommended: 64x64")
            return False

        # Check maximum dimensions (memory protection)
        max_pixels = 4096 * 4096  # 16 megapixels
        if h * w > max_pixels:
            self.logger.warning(
                f"Image too large: {w}x{h}. Maximum recommended: {max_pixels} pixels"
            )
            return False

        # Check bit depth
        if image.dtype not in [np.uint8, np.uint16]:
            self.logger.warning(
                f"Unusual bit depth: {image.dtype}. Converting to uint8"
            )

        return True

    def detect_material_type(self, image: np.ndarray) -> KolamMaterial:
        """
        Automatically detect Kolam material type based on image characteristics.

        Args:
            image: Input image

        Returns:
            Estimated material type
        """
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Calculate image statistics
        contrast = self.quality_assessor.calculate_contrast_ratio(gray)
        noise_level = self.quality_assessor.estimate_noise_level(gray)

        # Simple heuristic classification
        if contrast > 0.8 and noise_level < 100:
            return KolamMaterial.DIGITAL
        elif contrast > 0.6 and noise_level > 500:
            return KolamMaterial.RICE_FLOUR
        elif contrast > 0.4 and 100 < noise_level < 300:
            return KolamMaterial.CHALK
        elif noise_level > 300:
            return KolamMaterial.PAPER
        else:
            return KolamMaterial.UNKNOWN

    def detect_noise_type(self, image: np.ndarray) -> NoiseType:
        """
        Detect the primary type of noise in the image.

        Args:
            image: Input grayscale image

        Returns:
            Detected noise type
        """
        if len(image.shape) > 2:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Calculate noise statistics
        mean_val = np.mean(image)
        std_val = np.std(image)

        # Simple noise classification heuristics
        hist, _ = np.histogram(image, bins=256, range=(0, 256))

        # Check for salt and pepper (spikes at extremes)
        if hist[0] > 0.01 * image.size or hist[255] > 0.01 * image.size:
            return NoiseType.SALT_PEPPER

        # Check for uniform noise (flat histogram)
        hist_var = np.var(hist)
        if hist_var < np.mean(hist) * 0.5:
            return NoiseType.UNIFORM

        # Check for scan artifacts (periodic patterns)
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)

        # Look for periodic spikes indicating scan lines
        if np.max(magnitude) > 10 * np.mean(magnitude):
            return NoiseType.SCAN_ARTIFACTS

        return NoiseType.GAUSSIAN

    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load image with comprehensive error handling and validation.

        Args:
            image_path: Path to Kolam image

        Returns:
            RGB image array
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            # Load in color first for potential color-based analysis
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")

            # Handle different image formats and bit depths
            if image.dtype == np.uint16:
                image = (image / 256).astype(np.uint8)

            # Handle transparency
            if len(image.shape) == 3 and image.shape[2] == 4:
                # Convert RGBA to RGB with white background
                alpha = image[:, :, 3] / 255.0
                rgb = image[:, :, :3]
                white_bg = np.ones_like(rgb) * 255
                image = (
                    alpha[:, :, np.newaxis] * rgb
                    + (1 - alpha[:, :, np.newaxis]) * white_bg
                ).astype(np.uint8)

            # Convert BGR to RGB for matplotlib compatibility
            if len(image.shape) == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Validate the loaded image
            if not self.validate_input_image(image):
                raise ValueError(f"Image validation failed for: {image_path}")

            return image

        except Exception as e:
            self.logger.error(f"Error loading image {image_path}: {str(e)}")
            raise

    def resize_image(
        self,
        image: np.ndarray,
        maintain_aspect: bool = True,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Resize image while preserving important geometric relationships.

        Critical for Kolam analysis - dot spacing ratios must be preserved!

        Args:
            image: Input image
            maintain_aspect: Whether to maintain aspect ratio
            target_size: Override default target size

        Returns:
            Resized image
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size or self.target_size

        if maintain_aspect:
            # Calculate scaling factor to fit within target size
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            # Use different interpolation based on scaling direction
            if scale > 1:
                interpolation = cv2.INTER_CUBIC  # Upscaling
            else:
                interpolation = cv2.INTER_AREA  # Downscaling

            resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

            # Pad to target size with white background (common Kolam background)
            if len(image.shape) == 3:
                padded = np.full(
                    (target_h, target_w, image.shape[2]), 255, dtype=np.uint8
                )
            else:
                padded = np.full((target_h, target_w), 255, dtype=np.uint8)

            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2

            if len(image.shape) == 3:
                padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = (
                    resized
                )
            else:
                padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = (
                    resized
                )

            return padded
        else:
            interpolation = (
                cv2.INTER_CUBIC
                if min(target_w / w, target_h / h) > 1
                else cv2.INTER_AREA
            )
            return cv2.resize(image, (target_w, target_h), interpolation=interpolation)

    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convert to grayscale using luminance weighting.

        Uses standard ITU-R BT.709 coefficients for perceptually accurate conversion.
        Important for preserving contrast in traditional Kolam materials.
        """
        if len(image.shape) == 3:
            # Weighted conversion preserves contrast better than simple averaging
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        return gray

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using adaptive CLAHE parameters.

        CLAHE prevents over-amplification while improving local contrast.
        Parameters adapt based on material type and image characteristics.

        Args:
            image: Grayscale image

        Returns:
            Contrast-enhanced image
        """
        params = self.material_params[self.material_type]

        if self.adaptive_params:
            # Adapt parameters based on image characteristics
            contrast = self.quality_assessor.calculate_contrast_ratio(image)

            # Adjust CLAHE parameters based on existing contrast
            if contrast < 0.3:
                clip_limit = params["clahe_clip"] * 1.5
                tile_size = (6, 6)  # Smaller tiles for local adaptation
            elif contrast > 0.7:
                clip_limit = params["clahe_clip"] * 0.7
                tile_size = (12, 12)  # Larger tiles to prevent over-enhancement
            else:
                clip_limit = params["clahe_clip"]
                tile_size = params["clahe_grid"]
        else:
            clip_limit = params["clahe_clip"]
            tile_size = params["clahe_grid"]

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        enhanced = clahe.apply(image)
        return enhanced

    def denoise_image(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise using adaptive denoising based on detected noise type.

        Args:
            image: Grayscale image

        Returns:
            Denoised image
        """
        noise_type = self.detect_noise_type(image)
        params = self.material_params[self.material_type]

        if noise_type == NoiseType.SALT_PEPPER:
            # Use median filter for salt and pepper noise
            denoised = cv2.medianBlur(image, 5)
        elif noise_type == NoiseType.SCAN_ARTIFACTS:
            # Use Gaussian blur for scan artifacts
            denoised = cv2.GaussianBlur(image, (5, 5), 1.0)
        else:  # GAUSSIAN or UNIFORM
            # Use Non-local Means for Gaussian noise
            h = params["denoise_strength"]
            if self.adaptive_params:
                noise_level = self.quality_assessor.estimate_noise_level(image)
                h = min(20, max(5, int(noise_level / 50)))

            denoised = cv2.fastNlMeansDenoising(
                image,
                None,
                h=h,
                templateWindowSize=7,
                searchWindowSize=21,
            )

        return denoised

    def adaptive_threshold(
        self, image: np.ndarray, method: str = "gaussian"
    ) -> np.ndarray:
        """
        Apply adaptive thresholding with optimized parameters.

        Args:
            image: Grayscale image
            method: 'mean' or 'gaussian'

        Returns:
            Binary image
        """
        # Adapt block size based on image dimensions
        min_dim = min(image.shape[:2])
        if min_dim < 256:
            block_size = 7
        elif min_dim < 512:
            block_size = 11
        else:
            block_size = 15

        # Ensure block size is odd
        if block_size % 2 == 0:
            block_size += 1

        # Adapt C parameter based on image characteristics
        if self.adaptive_params:
            mean_intensity = np.mean(image)
            if mean_intensity < 100:  # Dark image
                c_param = 5
            elif mean_intensity > 200:  # Bright image
                c_param = 1
            else:
                c_param = 2
        else:
            c_param = 2

        if method == "gaussian":
            binary = cv2.adaptiveThreshold(
                image,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                c_param,
            )
        else:  # mean
            binary = cv2.adaptiveThreshold(
                image,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                block_size,
                c_param,
            )
        return binary

    def morphological_operations(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Apply adaptive morphological operations to clean up binary image.

        Kernel size adapts to material type and image characteristics.
        """
        params = self.material_params[self.material_type]
        kernel_size = params["morph_kernel"]

        if self.adaptive_params:
            # Adapt kernel size based on image resolution
            min_dim = min(binary_image.shape[:2])
            if min_dim < 256:
                kernel_size = (2, 2)
            elif min_dim > 1024:
                kernel_size = (4, 4)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)

        # Opening: erosion followed by dilation (removes noise)
        opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)

        # Closing: dilation followed by erosion (fills gaps)
        cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        return cleaned

    def preprocess_image(
        self, image_path: str, visualize: bool = False, return_metrics: bool = True
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict]]:
        """
        Complete preprocessing pipeline for Kolam images.

        Args:
            image_path: Path to input image
            visualize: Whether to show processing steps
            return_metrics: Whether to return quality metrics (for backward compatibility)

        Returns:
            If return_metrics=True: Tuple of (original_resized, processed_binary, quality_metrics)
            If return_metrics=False: Tuple of (original_resized, processed_binary)
        """
        try:
            # Load and validate
            original = self.load_image(image_path)

            # Auto-detect material type if unknown
            original_material_type = self.material_type  # Store original
            if self.material_type == KolamMaterial.UNKNOWN and self.adaptive_params:
                detected_material = self.detect_material_type(original)
                self.logger.info(f"Detected material type: {detected_material.value}")
                # Update material type for this processing session
                self.material_type = detected_material

            # Resize with validation
            resized = self.resize_image(original)

            # Convert to grayscale
            gray = self.convert_to_grayscale(resized)

            # Calculate initial quality metrics
            initial_contrast = self.quality_assessor.calculate_contrast_ratio(gray)
            initial_noise = self.quality_assessor.estimate_noise_level(gray)
            initial_sharpness = self.quality_assessor.calculate_sharpness(gray)

            # Enhance contrast
            enhanced = self.enhance_contrast(gray)

            # Denoise
            denoised = self.denoise_image(enhanced)

            # Threshold
            binary = self.adaptive_threshold(denoised)

            # Morphological cleanup
            cleaned = self.morphological_operations(binary)

            # Calculate final quality metrics
            final_contrast = self.quality_assessor.calculate_contrast_ratio(cleaned)
            final_noise = self.quality_assessor.estimate_noise_level(cleaned)
            final_sharpness = self.quality_assessor.calculate_sharpness(cleaned)

            quality_metrics = {
                "initial_contrast": initial_contrast,
                "final_contrast": final_contrast,
                "contrast_improvement": final_contrast - initial_contrast,
                "initial_noise": initial_noise,
                "final_noise": final_noise,
                "noise_reduction": initial_noise - final_noise,
                "initial_sharpness": initial_sharpness,
                "final_sharpness": final_sharpness,
                "sharpness_change": final_sharpness - initial_sharpness,
                "material_type": self.material_type.value,
            }

            if visualize:
                self._visualize_preprocessing_steps(
                    resized, gray, enhanced, denoised, binary, cleaned, quality_metrics
                )

            # Restore original material type
            self.material_type = original_material_type

            # Return based on return_metrics flag for backward compatibility
            if return_metrics:
                return resized, cleaned, quality_metrics
            else:
                return resized, cleaned

        except Exception as e:
            # Restore original material type in case of error
            if "original_material_type" in locals():
                self.material_type = original_material_type
            self.logger.error(f"Preprocessing failed for {image_path}: {str(e)}")
            raise RuntimeError(f"Preprocessing failed: {str(e)}")

    def process(self, image_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simple processing method for backward compatibility.

        Args:
            image_path: Path to input image

        Returns:
            Tuple of (original_resized, processed_binary)
        """
        return self.preprocess_image(image_path, return_metrics=False)

    def _visualize_preprocessing_steps(
        self, original, gray, enhanced, denoised, binary, cleaned, quality_metrics
    ):
        """Visualize all preprocessing steps with quality metrics."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        steps = [
            (original, "Original Resized", "color"),
            (gray, "Grayscale", "gray"),
            (enhanced, "Contrast Enhanced", "gray"),
            (denoised, "Denoised", "gray"),
            (binary, "Thresholded", "gray"),
            (cleaned, "Final Cleaned", "gray"),
        ]

        for idx, (img, title, cmap) in enumerate(steps):
            ax = axes[idx // 3, idx % 3]
            if cmap == "color":
                ax.imshow(img)
            else:
                ax.imshow(img, cmap="gray")
            ax.set_title(title)
            ax.axis("off")

        # Add quality metrics as text
        metrics_text = (
            f"Material: {quality_metrics['material_type']}\n"
            f"Contrast: {quality_metrics['initial_contrast']:.3f} → "
            f"{quality_metrics['final_contrast']:.3f}\n"
            f"Noise: {quality_metrics['initial_noise']:.1f} → "
            f"{quality_metrics['final_noise']:.1f}\n"
            f"Sharpness: {quality_metrics['initial_sharpness']:.1f} → "
            f"{quality_metrics['final_sharpness']:.1f}"
        )

        fig.suptitle("Kolam Preprocessing Pipeline", fontsize=16)
        plt.figtext(
            0.02,
            0.02,
            metrics_text,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
        )
        plt.tight_layout()
        plt.subplots_adjust(top=0.93, bottom=0.15)
        plt.show()

    def batch_preprocess(
        self,
        input_dir: str,
        output_dir: str,
        progress_callback: Optional[callable] = None,
    ) -> Dict:
        """
        Batch preprocess multiple Kolam images with progress tracking and validation.

        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            progress_callback: Optional callback function for progress updates

        Returns:
            Dictionary with processing statistics
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)

        if not input_path.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")

        # Create output directory with error handling
        try:
            output_path.mkdir(parents=True, exist_ok=True)
        except PermissionError:
            raise PermissionError(f"Cannot create output directory: {output_dir}")

        # Support common image formats
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]
        image_files = [
            f for f in input_path.iterdir() if f.suffix.lower() in image_extensions
        ]

        if not image_files:
            self.logger.warning(f"No image files found in {input_dir}")
            return {"processed": 0, "failed": 0, "total": 0}

        # Check available disk space (rough estimate)
        try:
            import shutil

            free_space = shutil.disk_usage(output_path).free
            estimated_space_needed = (
                len(image_files) * 2 * 1024 * 1024
            )  # 2MB per image estimate

            if free_space < estimated_space_needed:
                self.logger.warning(
                    f"Low disk space. Available: {free_space // 1024 // 1024}MB, "
                    f"Estimated needed: {estimated_space_needed // 1024 // 1024}MB"
                )
        except:
            pass  # Continue processing even if disk space check fails

        processed_count = 0
        failed_count = 0
        processing_stats = []

        for idx, img_path in enumerate(image_files):
            try:
                if progress_callback:
                    progress_callback(idx + 1, len(image_files), img_path.name)

                self.logger.info(
                    f"Processing {idx + 1}/{len(image_files)}: {img_path.name}"
                )

                # Preprocess with quality metrics
                original, binary, metrics = self.preprocess_image(
                    str(img_path), return_metrics=True
                )

                # Generate output filenames
                orig_out = output_path / f"orig_{img_path.stem}.png"
                bin_out = output_path / f"binary_{img_path.stem}.png"

                # Check if files would be overwritten
                if orig_out.exists() or bin_out.exists():
                    self.logger.warning(
                        f"Output files already exist for {img_path.name}"
                    )

                # Save both versions
                cv2.imwrite(str(orig_out), cv2.cvtColor(original, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(bin_out), binary)

                processing_stats.append(
                    {"filename": img_path.name, "success": True, **metrics}
                )
                processed_count += 1

            except Exception as e:
                self.logger.error(f"Error processing {img_path.name}: {e}")
                processing_stats.append(
                    {"filename": img_path.name, "success": False, "error": str(e)}
                )
                failed_count += 1

        # Save processing report
        report_path = output_path / "processing_report.txt"
        with open(report_path, "w") as f:
            f.write(f"Kolam Preprocessing Report\n")
            f.write(f"========================\n")
            f.write(f"Total files: {len(image_files)}\n")
            f.write(f"Processed successfully: {processed_count}\n")
            f.write(f"Failed: {failed_count}\n")
            f.write(
                f"Success rate: {processed_count / len(image_files) * 100:.1f}%\n\n"
            )

            # Calculate average metrics for successful processings
            successful_stats = [s for s in processing_stats if s["success"]]
            if successful_stats:
                avg_contrast_improvement = np.mean(
                    [s["contrast_improvement"] for s in successful_stats]
                )
                avg_noise_reduction = np.mean(
                    [s["noise_reduction"] for s in successful_stats]
                )
                f.write(
                    f"Average contrast improvement: {avg_contrast_improvement:.3f}\n"
                )
                f.write(f"Average noise reduction: {avg_noise_reduction:.1f}\n")

        return {
            "processed": processed_count,
            "failed": failed_count,
            "total": len(image_files),
            "success_rate": processed_count / len(image_files) if image_files else 0,
            "stats": processing_stats,
        }


# Example usage and testing
if __name__ == "__main__":
    """
    Example usage of the enhanced preprocessing module.
    """

    def create_test_kolam():
        """Create a simple synthetic Kolam pattern for testing."""
        img = np.ones((400, 400, 3), dtype=np.uint8) * 255

        # Add dot grid (5x5 grid)
        for i in range(1, 6):
            for j in range(1, 6):
                center = (j * 60 + 40, i * 60 + 40)
                cv2.circle(img, center, 8, (0, 0, 0), -1)

        # Add connecting curves (simplified)
        pts = np.array(
            [[100, 100], [160, 100], [220, 160], [160, 220], [100, 160]], np.int32
        )
        cv2.polylines(img, [pts], True, (0, 0, 0), 3)

        # Add some noise based on material type
        noise = np.random.randint(-30, 30, img.shape[:2])
        for c in range(3):
            img[:, :, c] = np.clip(img[:, :, c].astype(int) + noise, 0, 255)

        return img

    # Initialize preprocessor with different configurations
    preprocessors = {
        "rice_flour": KolamPreprocessor(
            material_type=KolamMaterial.RICE_FLOUR, adaptive_params=True
        ),
        "digital": KolamPreprocessor(
            material_type=KolamMaterial.DIGITAL, adaptive_params=True
        ),
        "adaptive": KolamPreprocessor(
            material_type=KolamMaterial.UNKNOWN, adaptive_params=True
        ),
    }

    # Test with different configurations
    for config_name, preprocessor in preprocessors.items():
        print(f"\n=== Testing {config_name} configuration ===")

        # Create test image
        test_img = create_test_kolam()

        # Use temporary file with proper cleanup
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            temp_path = tmp_file.name
            cv2.imwrite(temp_path, cv2.cvtColor(test_img, cv2.COLOR_RGB2BGR))

        try:
            # Test preprocessing with quality metrics
            original, processed, metrics = preprocessor.preprocess_image(
                temp_path, visualize=(config_name == "adaptive")
            )

            print(f"✓ Preprocessing completed successfully!")
            print(f"  Original shape: {original.shape}")
            print(f"  Processed shape: {processed.shape}")
            print(f"  Material detected: {metrics['material_type']}")
            print(f"  Contrast improvement: {metrics['contrast_improvement']:.3f}")
            print(f"  Noise reduction: {metrics['noise_reduction']:.1f}")
            print(f"  Sharpness change: {metrics['sharpness_change']:.1f}")

            # Validate output quality
            if metrics["contrast_improvement"] > 0:
                print("  ✓ Contrast improved")
            if metrics["noise_reduction"] > 0:
                print("  ✓ Noise reduced")

            # Test backward compatibility method
            original2, processed2 = preprocessor.process(temp_path)
            print(f"  ✓ Backward compatibility method works")
            print(f"    Original shape: {original2.shape}")
            print(f"    Processed shape: {processed2.shape}")

        except Exception as e:
            print(f"✗ Test failed: {e}")
            import traceback

            traceback.print_exc()
        finally:
            # Clean up temporary file
            try:
                os.remove(temp_path)
            except:
                pass  # Ignore cleanup errors

    # Test batch processing
    print(f"\n=== Testing batch processing ===")
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            input_dir = os.path.join(temp_dir, "input")
            output_dir = os.path.join(temp_dir, "output")
            os.makedirs(input_dir)

            # Create multiple test images
            for i in range(3):
                test_img = create_test_kolam()
                # Add different noise levels
                noise_level = (i + 1) * 20
                noise = np.random.randint(-noise_level, noise_level, test_img.shape[:2])
                for c in range(3):
                    test_img[:, :, c] = np.clip(
                        test_img[:, :, c].astype(int) + noise, 0, 255
                    )

                img_path = os.path.join(input_dir, f"test_kolam_{i + 1}.png")
                cv2.imwrite(img_path, cv2.cvtColor(test_img, cv2.COLOR_RGB2BGR))

            # Progress callback for demonstration
            def progress_callback(current, total, filename):
                print(f"  Progress: {current}/{total} - Processing {filename}")

            # Test batch processing
            preprocessor = KolamPreprocessor(adaptive_params=True)
            results = preprocessor.batch_preprocess(
                input_dir, output_dir, progress_callback
            )

            print(f"✓ Batch processing completed!")
            print(f"  Processed: {results['processed']}")
            print(f"  Failed: {results['failed']}")
            print(f"  Success rate: {results['success_rate'] * 100:.1f}%")

            # Check if output files were created
            output_files = list(Path(output_dir).glob("*.png"))
            print(f"  Output files created: {len(output_files)}")

            # Check if report was created
            report_path = Path(output_dir) / "processing_report.txt"
            if report_path.exists():
                print(f"  ✓ Processing report created")
                with open(report_path, "r") as f:
                    print(f"  Report preview: {f.readline().strip()}")

    except Exception as e:
        print(f"✗ Batch processing test failed: {e}")
        import traceback

        traceback.print_exc()

    print(f"\n=== All tests completed ===")
    print("Enhanced preprocessing module is ready for integration with:")
    print("- dot_detector.py (for dot detection)")
    print("- line_segmenter.py (for line/curve analysis)")
    print("- pattern_grammar.py (for pattern rule extraction)")
    print("- kolam_generator.py (for new pattern generation)")
    print("- main.py (for complete pipeline)")
