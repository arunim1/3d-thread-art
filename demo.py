"""
Demo script for 3D Thread Art
Shows the complete pipeline working with simple test cases
"""

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from scratch import (
    generate_hooks_prism,
    build_through_voxels_dict,
    optimize,
    pixelate,
    place_image,
    VOXELS_PER_INCH,
    RESOLUTION
)
import os


def create_simple_test_image(size=200, shape='square'):
    """Create simple test images for validation"""
    img = Image.new('L', (size, size), color=255)  # White background
    draw = ImageDraw.Draw(img)

    if shape == 'square':
        # Black square in center
        margin = size // 4
        draw.rectangle(
            [margin, margin, size - margin, size - margin],
            fill=0,
            outline=0
        )
    elif shape == 'circle':
        # Black circle in center
        margin = size // 4
        draw.ellipse(
            [margin, margin, size - margin, size - margin],
            fill=0,
            outline=0
        )
    elif shape == 'cross':
        # Black cross
        thick = size // 8
        # Vertical bar
        draw.rectangle(
            [size//2 - thick//2, size//4, size//2 + thick//2, 3*size//4],
            fill=0
        )
        # Horizontal bar
        draw.rectangle(
            [size//4, size//2 - thick//2, 3*size//4, size//2 + thick//2],
            fill=0
        )
    elif shape == 'triangle':
        # Black triangle
        draw.polygon(
            [(size//2, size//4), (size//4, 3*size//4), (3*size//4, 3*size//4)],
            fill=0
        )

    return img


def visualize_result(hooks, position, target_image, result_voxels, title="Result", save_path=None):
    """Visualize the optimization result"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Target image
    target_array, bounds = place_image(hooks, position, target_image.copy())
    axes[0].imshow(target_array, cmap='gray', origin='lower')
    axes[0].set_title('Target Image (Placed)')
    axes[0].axis('off')

    # 2. Generated threads
    generated = pixelate(hooks, position, plot=False, points_3d=result_voxels)
    axes[1].imshow(generated, cmap='gray', origin='lower')
    axes[1].set_title('Generated Thread Art')
    axes[1].axis('off')

    # 3. Overlay
    axes[2].imshow(generated, cmap='gray', origin='lower', alpha=0.7)
    axes[2].imshow(target_array, cmap='Reds', origin='lower', alpha=0.3)
    axes[2].set_title('Overlay (Gray=Generated, Red=Target)')
    axes[2].axis('off')

    plt.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")

    plt.show()
    return fig


def plot_loss_curve(losses, title="Optimization Progress", save_path=None):
    """Plot the loss curve over optimization"""
    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title(title)
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.show()


def demo_single_angle_single_shape(shape='square', n_lines=50):
    """
    Demo 1: Single shape from single viewing angle
    This is the simplest test case
    """
    print(f"\n{'='*60}")
    print(f"DEMO 1: Single {shape} from single angle")
    print(f"{'='*60}\n")

    # Create smaller prism for faster testing
    print("Generating hooks on prism...")
    hooks = generate_hooks_prism(
        side_size1=8 * VOXELS_PER_INCH,
        side_size2=8 * VOXELS_PER_INCH,
        side_size3=8 * VOXELS_PER_INCH,
        min_dist_between_hooks=1.5 * VOXELS_PER_INCH
    )
    print(f"  Generated {len(hooks)} hooks")

    # Single viewing angle
    position = np.array([20, 15, 15]) * VOXELS_PER_INCH
    print(f"  Camera position: {position / VOXELS_PER_INCH}")

    # Create test image
    test_image = create_simple_test_image(size=200, shape=shape)
    print(f"  Created test image: {shape}")

    # Build voxel dictionary (this can take a moment)
    print("\nBuilding through-voxels dictionary...")
    voxel_dict = build_through_voxels_dict(hooks)
    print(f"  Dictionary contains {len(voxel_dict)} thread combinations")

    # Optimize
    print(f"\nOptimizing with {n_lines} lines...")
    all_hooks, all_voxels, losses = optimize(
        hooks, "black", [position], [test_image],
        voxel_dict, n_lines=n_lines
    )

    print(f"\n✓ Optimization complete!")
    print(f"  Total hooks used: {len(all_hooks)}")
    print(f"  Total voxels: {len(all_voxels)}")
    print(f"  Initial loss: {losses[0]:.4f}")
    print(f"  Final loss: {losses[-1]:.4f}")
    print(f"  Improvement: {(1 - losses[-1]/losses[0])*100:.1f}%")

    # Visualize
    os.makedirs('output', exist_ok=True)
    visualize_result(
        hooks, position, test_image, all_voxels,
        title=f"Single Angle: {shape.capitalize()}",
        save_path=f'output/demo1_{shape}.png'
    )

    plot_loss_curve(
        losses,
        title=f"Optimization Progress - {shape.capitalize()}",
        save_path=f'output/demo1_{shape}_loss.png'
    )

    return hooks, all_voxels, losses


def demo_single_angle_multiple_shapes():
    """
    Demo 2: Test multiple different shapes from the same angle
    """
    print(f"\n{'='*60}")
    print(f"DEMO 2: Multiple shapes from single angle")
    print(f"{'='*60}\n")

    shapes = ['square', 'circle', 'cross', 'triangle']
    results = {}

    for shape in shapes:
        print(f"\nTesting {shape}...")
        try:
            hooks, voxels, losses = demo_single_angle_single_shape(shape, n_lines=30)
            results[shape] = {
                'improvement': (1 - losses[-1]/losses[0]) * 100,
                'final_loss': losses[-1]
            }
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            results[shape] = {'error': str(e)}

    print(f"\n{'='*60}")
    print("SUMMARY OF RESULTS")
    print(f"{'='*60}")
    for shape, result in results.items():
        if 'error' in result:
            print(f"{shape:12s}: FAILED - {result['error']}")
        else:
            print(f"{shape:12s}: {result['improvement']:6.1f}% improvement, final loss: {result['final_loss']:.4f}")

    return results


def demo_two_angles_two_shapes(n_lines=100):
    """
    Demo 3: THE KEY FEATURE - Different images from different angles!
    """
    print(f"\n{'='*60}")
    print(f"DEMO 3: TWO DIFFERENT SHAPES FROM TWO ANGLES!")
    print(f"{'='*60}\n")

    # Create prism
    print("Generating hooks on prism...")
    hooks = generate_hooks_prism(
        side_size1=10 * VOXELS_PER_INCH,
        side_size2=10 * VOXELS_PER_INCH,
        side_size3=10 * VOXELS_PER_INCH,
        min_dist_between_hooks=1.2 * VOXELS_PER_INCH
    )
    print(f"  Generated {len(hooks)} hooks")

    # Two different viewing angles
    position1 = np.array([25, 15, 12]) * VOXELS_PER_INCH  # Front-right
    position2 = np.array([15, 25, 12]) * VOXELS_PER_INCH  # Front-left

    print(f"  Camera 1 position: {position1 / VOXELS_PER_INCH}")
    print(f"  Camera 2 position: {position2 / VOXELS_PER_INCH}")

    # Two different images
    image1 = create_simple_test_image(size=200, shape='square')
    image2 = create_simple_test_image(size=200, shape='circle')

    print("  Image 1: Square (from angle 1)")
    print("  Image 2: Circle (from angle 2)")

    # Build voxel dictionary
    print("\nBuilding through-voxels dictionary...")
    voxel_dict = build_through_voxels_dict(hooks)
    print(f"  Dictionary contains {len(voxel_dict)} thread combinations")

    # Optimize for BOTH angles simultaneously
    print(f"\nOptimizing for BOTH angles with {n_lines} lines...")
    print("  (This is the magic - joint optimization!)")

    all_hooks, all_voxels, losses = optimize(
        hooks, "black",
        [position1, position2],  # Two positions
        [image1, image2],         # Two images
        voxel_dict, n_lines=n_lines
    )

    print(f"\n✓ Multi-angle optimization complete!")
    print(f"  Total hooks used: {len(all_hooks)}")
    print(f"  Total voxels: {len(all_voxels)}")
    print(f"  Initial loss: {losses[0]:.4f}")
    print(f"  Final loss: {losses[-1]:.4f}")
    print(f"  Improvement: {(1 - losses[-1]/losses[0])*100:.1f}%")

    # Visualize from both angles
    os.makedirs('output', exist_ok=True)

    print("\nVisualizing from angle 1 (should show square)...")
    visualize_result(
        hooks, position1, image1, all_voxels,
        title="Two-Angle Demo: View from Angle 1 (Square Target)",
        save_path='output/demo3_angle1.png'
    )

    print("\nVisualizing from angle 2 (should show circle)...")
    visualize_result(
        hooks, position2, image2, all_voxels,
        title="Two-Angle Demo: View from Angle 2 (Circle Target)",
        save_path='output/demo3_angle2.png'
    )

    plot_loss_curve(
        losses,
        title="Two-Angle Optimization Progress",
        save_path='output/demo3_loss.png'
    )

    return hooks, all_voxels, losses


def main():
    """Run all demos"""
    print("\n" + "="*60)
    print(" 3D COMPUTATIONAL THREAD ART - DEMONSTRATION")
    print("="*60)

    print("\nThis demo will test the 3D thread art system with:")
    print("  1. Single shapes from a single angle (validation)")
    print("  2. Multiple shapes from a single angle (robustness)")
    print("  3. TWO DIFFERENT IMAGES FROM TWO ANGLES (the key feature!)")

    input("\nPress Enter to start Demo 1 (single shape, single angle)...")
    demo_single_angle_single_shape('square', n_lines=50)

    input("\nPress Enter to start Demo 2 (multiple shapes)...")
    demo_single_angle_multiple_shapes()

    input("\nPress Enter to start Demo 3 (THE BIG ONE - two angles!)...")
    demo_two_angles_two_shapes(n_lines=150)

    print("\n" + "="*60)
    print(" ALL DEMOS COMPLETE!")
    print(" Check the 'output/' directory for visualizations")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Quick test mode - just run demo 1
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        print("Quick test mode: Running single demo...")
        demo_single_angle_single_shape('square', n_lines=30)
    elif len(sys.argv) > 1 and sys.argv[1] == '--two-angle':
        print("Two-angle demo mode...")
        demo_two_angles_two_shapes(n_lines=100)
    else:
        main()
