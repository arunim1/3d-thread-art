"""
Debug script to understand what's happening in the fitness function
"""

import numpy as np
from PIL import Image, ImageDraw
from scratch import (
    generate_hooks_prism,
    pixelate,
    place_image,
    VOXELS_PER_INCH
)


def create_test_image():
    """Create a simple black square on white background"""
    img = Image.new('L', (200, 200), color=255)
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 150, 150], fill=0, outline=0)
    return img


def debug_image_values():
    """Debug what values we're actually working with"""
    print("="*60)
    print("DEBUGGING IMAGE VALUES")
    print("="*60)

    # Setup
    hooks = generate_hooks_prism(
        side_size1=8 * VOXELS_PER_INCH,
        side_size2=8 * VOXELS_PER_INCH,
        side_size3=8 * VOXELS_PER_INCH,
        min_dist_between_hooks=1.5 * VOXELS_PER_INCH
    )
    position = np.array([20, 15, 15]) * VOXELS_PER_INCH
    test_image = create_test_image()

    # Get pixelated hooks (no threads yet)
    empty_pixels = pixelate(hooks, position, plot=False)
    print(f"\n1. Empty pixelate output (just hooks, no threads):")
    print(f"   Shape: {empty_pixels.shape}")
    print(f"   Min: {empty_pixels.min():.4f}")
    print(f"   Max: {empty_pixels.max():.4f}")
    print(f"   Mean: {empty_pixels.mean():.4f}")
    print(f"   Dtype: {empty_pixels.dtype}")

    # With some fake threads
    fake_voxels = hooks[:20]  # Use some hooks as fake thread voxels
    with_threads = pixelate(hooks, position, plot=False, points_3d=fake_voxels)
    print(f"\n2. Pixelate with threads:")
    print(f"   Shape: {with_threads.shape}")
    print(f"   Min: {with_threads.min():.4f}")
    print(f"   Max: {with_threads.max():.4f}")
    print(f"   Mean: {with_threads.mean():.4f}")
    print(f"   Difference from empty: {(with_threads - empty_pixels).mean():.4f}")

    # Check placed image
    placed_image, bounds = place_image(hooks, position, test_image.copy())
    print(f"\n3. Placed target image:")
    print(f"   Shape: {placed_image.shape}")
    print(f"   Min: {placed_image.min():.4f}")
    print(f"   Max: {placed_image.max():.4f}")
    print(f"   Mean: {placed_image.mean():.4f}")
    print(f"   Dtype: {placed_image.dtype}")
    print(f"   Bounds: {bounds}")

    # Check if shapes match
    print(f"\n4. Shape compatibility:")
    print(f"   Pixelate shape: {empty_pixels.shape}")
    print(f"   Placed image shape: {placed_image.shape}")
    print(f"   Shapes match: {empty_pixels.shape == placed_image.shape}")

    # Compute loss manually
    y_start, y_end, x_start, x_end = bounds
    bounded_pixels = empty_pixels[y_start:y_end, x_start:x_end]
    bounded_target = placed_image[y_start:y_end, x_start:x_end]

    print(f"\n5. Within bounds:")
    print(f"   Bounded pixels shape: {bounded_pixels.shape}")
    print(f"   Bounded target shape: {bounded_target.shape}")
    print(f"   Pixels min/max: {bounded_pixels.min():.4f} / {bounded_pixels.max():.4f}")
    print(f"   Target min/max: {bounded_target.min():.4f} / {bounded_target.max():.4f}")

    # Check original test image before placement
    print(f"\n6. Original test image (PIL):")
    img_array = np.array(test_image)
    print(f"   Shape: {img_array.shape}")
    print(f"   Min: {img_array.min()}")
    print(f"   Max: {img_array.max()}")
    print(f"   Mean: {img_array.mean():.1f}")
    print(f"   Dtype: {img_array.dtype}")

    # Manual loss calculation
    print(f"\n7. Manual loss calculation:")
    print(f"   NOTE: In pixelate, threads are DARKER (lower values)")
    print(f"   NOTE: In target, black (0) = we want threads, white (255) = no threads")

    # Current loss (what the fitness function computes)
    current_loss = np.abs(bounded_pixels - bounded_target).mean()
    print(f"   Current loss (MAE): {current_loss:.4f}")

    # What should happen: adding threads in black areas should reduce loss
    # Black areas in target have value 0
    # We want pixelate to also have low values there (dark = threads)
    # So the difference should be small

    # Check: are target values normalized?
    print(f"\n8. Target image normalization:")
    print(f"   If original is 0-255, target should be too")
    print(f"   But pixelate is 0-1!")
    print(f"   This is the BUG - scales don't match!")

    # Demonstrate the scale mismatch
    print(f"\n9. SCALE MISMATCH DEMONSTRATION:")
    print(f"   Pixelate (with threads) range: [{with_threads.min():.3f}, {with_threads.max():.3f}]")
    print(f"   Target image range: [{placed_image.min():.1f}, {placed_image.max():.1f}]")
    print(f"   These are on COMPLETELY DIFFERENT SCALES!")
    print(f"   Loss will be dominated by scale difference, not by image match!")

    return empty_pixels, placed_image, bounds


if __name__ == "__main__":
    debug_image_values()
