from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pywt
from skimage.filters import gabor_kernel
from scipy import ndimage as ndi
from src.utils.io_utils import ensure_dir


def create_gabor_filter_bank(
    orientations: List[float] = [0, 45, 90, 135],
    frequencies: List[float] = [0.1, 0.3, 0.5],
    sigma_x: float = 1.0,
    sigma_y: float = 1.0
) -> List[np.ndarray]:
    """Create a bank of Gabor filters with different orientations and frequencies."""
    filter_bank = []
    
    for frequency in frequencies:
        for orientation in orientations:
            # Convert orientation to radians
            theta = np.deg2rad(orientation)
            
            # Create Gabor kernel
            kernel = gabor_kernel(
                frequency=frequency,
                theta=theta,
                sigma_x=sigma_x,
                sigma_y=sigma_y
            )
            
            filter_bank.append(kernel)
    
    return filter_bank


def apply_gabor_filter_bank(
    image: np.ndarray,
    filter_bank: List[np.ndarray],
    return_features: bool = True
) -> Tuple[List[np.ndarray], Optional[Dict[str, float]]]:
    """Apply Gabor filter bank to an image and optionally extract features."""
    if len(image.shape) == 3:
        # Convert to grayscale if needed
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # Normalize image
    gray = gray.astype(np.float32) / 255.0
    
    filtered_images = []
    features = {}
    
    for i, kernel in enumerate(filter_bank):
        # Apply filter
        real_part = ndi.convolve(gray, np.real(kernel), mode='wrap')
        imag_part = ndi.convolve(gray, np.imag(kernel), mode='wrap')
        
        # Compute magnitude
        magnitude = np.sqrt(real_part**2 + imag_part**2)
        filtered_images.append(magnitude)
        
        if return_features:
            # Extract statistical features from filtered response
            features[f'gabor_{i}_mean'] = np.mean(magnitude)
            features[f'gabor_{i}_std'] = np.std(magnitude)
            features[f'gabor_{i}_energy'] = np.sum(magnitude**2)
            features[f'gabor_{i}_entropy'] = -np.sum(magnitude * np.log2(magnitude + 1e-10))
    
    return filtered_images, features if return_features else None


def wavelet_denoise(
    image: np.ndarray,
    wavelet: str = 'db4',
    levels: int = 4,
    threshold_mode: str = 'soft',
    sigma: Optional[float] = None
) -> np.ndarray:
    """Denoise image using wavelet transform."""
    if len(image.shape) == 3:
        # Process each channel separately for color images
        denoised_channels = []
        for channel in range(image.shape[2]):
            denoised_channel = _wavelet_denoise_single_channel(
                image[:, :, channel], wavelet, levels, threshold_mode, sigma
            )
            denoised_channels.append(denoised_channel)
        
        return np.stack(denoised_channels, axis=2)
    else:
        # Grayscale image
        return _wavelet_denoise_single_channel(image, wavelet, levels, threshold_mode, sigma)


def _wavelet_denoise_single_channel(
    channel: np.ndarray,
    wavelet: str,
    levels: int,
    threshold_mode: str,
    sigma: Optional[float]
) -> np.ndarray:
    """Denoise a single channel using wavelet transform."""
    # Convert to float
    channel_float = channel.astype(np.float32)
    
    # Perform wavelet decomposition
    coeffs = pywt.wavedec2(channel_float, wavelet, levels=levels)
    
    # Estimate noise level if not provided
    if sigma is None:
        # Use median absolute deviation of finest detail coefficients
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    
    # Calculate threshold
    threshold = sigma * np.sqrt(2 * np.log(channel.size))
    
    # Apply thresholding to detail coefficients
    coeffs_thresh = list(coeffs)
    coeffs_thresh[1:] = [
        pywt.threshold(detail_coeffs, threshold, threshold_mode)
        for detail_coeffs in coeffs[1:]
    ]
    
    # Reconstruct the image
    denoised = pywt.waverec2(coeffs_thresh, wavelet)
    
    # Clip values to original range
    denoised = np.clip(denoised, channel.min(), channel.max())
    
    return denoised.astype(channel.dtype)


def multi_scale_clahe(
    image: np.ndarray,
    scales: List[int] = [64, 128, 224],
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> Dict[int, np.ndarray]:
    """Apply CLAHE at multiple scales."""
    if len(image.shape) == 3:
        # Convert to LAB color space for better results
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0]
    else:
        l_channel = image.copy()
    
    results = {}
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    for scale in scales:
        # Resize image to target scale
        if scale != max(image.shape[:2]):
            resized = cv2.resize(l_channel, (scale, scale), interpolation=cv2.INTER_AREA)
        else:
            resized = l_channel
        
        # Apply CLAHE
        enhanced = clahe.apply(resized)
        
        # Resize back to original size if needed
        if enhanced.shape != l_channel.shape:
            enhanced = cv2.resize(enhanced, (l_channel.shape[1], l_channel.shape[0]), 
                                interpolation=cv2.INTER_CUBIC)
        
        if len(image.shape) == 3:
            # Combine back with original a and b channels
            lab_enhanced = lab.copy()
            lab_enhanced[:, :, 0] = enhanced
            rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
            results[scale] = rgb_enhanced
        else:
            results[scale] = enhanced
    
    return results


def extract_gabor_features_from_image(
    image_path: Path,
    orientations: List[float] = [0, 45, 90, 135],
    frequencies: List[float] = [0.1, 0.3, 0.5]
) -> Dict[str, float]:
    """Extract Gabor features from a single image."""
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create filter bank
    filter_bank = create_gabor_filter_bank(orientations, frequencies)
    
    # Apply filters and extract features
    _, features = apply_gabor_filter_bank(image, filter_bank, return_features=True)
    
    return features


def visualize_gabor_responses(
    image: np.ndarray,
    filter_bank: List[np.ndarray],
    save_path: Optional[Path] = None
) -> None:
    """Visualize Gabor filter responses."""
    filtered_images, _ = apply_gabor_filter_bank(image, filter_bank, return_features=False)
    
    # Calculate grid size
    n_filters = len(filtered_images)
    n_cols = int(np.ceil(np.sqrt(n_filters)))
    n_rows = int(np.ceil(n_filters / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 12))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, filtered_img in enumerate(filtered_images):
        row = i // n_cols
        col = i % n_cols
        
        axes[row, col].imshow(filtered_img, cmap='gray')
        axes[row, col].set_title(f'Gabor Filter {i+1}')
        axes[row, col].axis('off')
    
    # Hide unused subplots
    for i in range(n_filters, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')
    
    plt.suptitle('Gabor Filter Responses', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        ensure_dir(save_path.parent)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def demonstrate_wavelet_denoising(
    image_path: Path,
    save_path: Optional[Path] = None,
    noise_level: float = 0.1
) -> None:
    """Demonstrate wavelet denoising on an image."""
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Add noise
    noise = np.random.normal(0, noise_level * 255, image.shape)
    noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)
    
    # Denoise
    denoised_image = wavelet_denoise(noisy_image)
    
    # Visualize results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(noisy_image)
    axes[1].set_title('Noisy Image')
    axes[1].axis('off')
    
    axes[2].imshow(denoised_image)
    axes[2].set_title('Denoised Image')
    axes[2].axis('off')
    
    plt.suptitle('Wavelet Denoising Demonstration', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        ensure_dir(save_path.parent)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def process_dataset_with_gabor_wavelet(
    input_dir: Path,
    output_dir: Path,
    apply_gabor: bool = True,
    apply_wavelet: bool = True,
    max_images: int = 50
) -> Dict[str, int]:
    """Process a dataset with Gabor filtering and wavelet denoising."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    
    # Find images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = [p for p in input_dir.rglob("*") if p.suffix.lower() in image_extensions]
    
    if max_images > 0:
        images = images[:max_images]
    
    processed_count = 0
    error_count = 0
    
    print(f"Processing {len(images)} images...")
    
    for img_path in images:
        try:
            # Load image
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            processed_image = image.copy()
            
            # Apply wavelet denoising
            if apply_wavelet:
                processed_image = wavelet_denoise(processed_image)
            
            # For Gabor, we'll just save the original since it's mainly for feature extraction
            # In a real application, you might apply specific Gabor filtering
            
            # Save processed image
            output_path = output_dir / f"{img_path.stem}_enhanced{img_path.suffix}"
            processed_rgb = cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), processed_rgb)
            
            processed_count += 1
            
            if processed_count % 10 == 0:
                print(f"Processed {processed_count}/{len(images)} images")
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            error_count += 1
    
    results = {
        'processed': processed_count,
        'errors': error_count,
        'total': len(images)
    }
    
    print(f"Processing complete. Processed: {processed_count}, Errors: {error_count}")
    
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Gabor and Wavelet preprocessing")
    parser.add_argument("--input-dir", type=Path, required=True, help="Input directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--demo-image", type=Path, help="Single image for demonstration")
    parser.add_argument("--max-images", type=int, default=50, help="Maximum images to process")
    parser.add_argument("--gabor", action="store_true", help="Apply Gabor filtering")
    parser.add_argument("--wavelet", action="store_true", help="Apply wavelet denoising")
    
    args = parser.parse_args()
    
    if args.demo_image:
        # Demonstration mode
        print(f"Running demonstration on {args.demo_image}")
        
        if args.gabor:
            # Load image
            image = cv2.imread(str(args.demo_image))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create filter bank and visualize
            filter_bank = create_gabor_filter_bank()
            visualize_gabor_responses(image, filter_bank, 
                                    args.output_dir / "gabor_demo.png")
        
        if args.wavelet:
            demonstrate_wavelet_denoising(args.demo_image,
                                        args.output_dir / "wavelet_demo.png")
    else:
        # Process dataset
        results = process_dataset_with_gabor_wavelet(
            args.input_dir,
            args.output_dir,
            args.gabor,
            args.wavelet,
            args.max_images
        )
        
        print(f"Results: {results}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())