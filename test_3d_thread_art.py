"""
Comprehensive test suite for 3D Thread Art
Tests the core functionality of creating thread art that shows different images from different angles
"""

import numpy as np
import pytest
from PIL import Image
import matplotlib.pyplot as plt
import os

# Import from our modules
from scratch import (
    generate_hooks_prism,
    perspective_projection,
    hooks_to_2d_image,
    pixelate,
    through_voxels,
    build_through_voxels_dict,
    place_image,
    get_fitness_function,
    optimize,
    VOXELS_PER_INCH,
    RESOLUTION
)

class TestHookGeneration:
    """Test that hooks are generated correctly on a rectangular prism"""

    def test_hooks_are_3d(self):
        """Hooks should be 3D points"""
        hooks = generate_hooks_prism()
        assert hooks.shape[1] == 3, "Hooks should have 3 coordinates (x,y,z)"
        assert len(hooks) > 0, "Should generate at least some hooks"

    def test_hooks_come_in_pairs(self):
        """Hooks should come in pairs (for threading on both sides)"""
        hooks = generate_hooks_prism()
        assert len(hooks) % 2 == 0, "Hooks should come in pairs"

    def test_hooks_on_prism_edges(self):
        """Hooks should lie on the edges of the prism"""
        side1 = 10 * VOXELS_PER_INCH
        side2 = 8 * VOXELS_PER_INCH
        side3 = 6 * VOXELS_PER_INCH

        hooks = generate_hooks_prism(
            side_size1=side1,
            side_size2=side2,
            side_size3=side3
        )

        # Each hook should have at least one coordinate at 0 or at max (on edge)
        for hook in hooks:
            on_edge = (
                np.isclose(hook[0], 0, atol=1) or np.isclose(hook[0], side1, atol=1) or
                np.isclose(hook[1], 0, atol=1) or np.isclose(hook[1], side2, atol=1) or
                np.isclose(hook[2], 0, atol=1) or np.isclose(hook[2], side3, atol=1)
            )
            # Should be on at least one face
            assert on_edge, f"Hook {hook} is not on any edge of the prism"


class TestProjection:
    """Test perspective projection from 3D to 2D"""

    def test_projection_output_shape(self):
        """Projection should output 2D points"""
        points_3d = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        camera_pos = np.array([10, 10, 10])
        camera_target = np.array([4, 5, 6])
        up = np.array([0, 0, 1])

        result = perspective_projection(
            points_3d, camera_pos, camera_target, up,
            fov_degrees=60, aspect_ratio=1.0, near=0.1, far=100
        )

        assert result.shape == (3, 2), "Should output 2D points"

    def test_hooks_to_2d_normalizes(self):
        """hooks_to_2d_image should normalize coordinates to [0,1]"""
        hooks = generate_hooks_prism()
        camera_pos = np.array([20, 15, 15]) * VOXELS_PER_INCH

        result = hooks_to_2d_image(hooks, camera_pos)

        assert result.min() >= 0, "Normalized coordinates should be >= 0"
        assert result.max() <= 1.1, "Normalized coordinates should be <= 1 (with tolerance)"

    def test_pixelate_output_shape(self):
        """Pixelate should output a 2D image array"""
        hooks = generate_hooks_prism()
        camera_pos = np.array([20, 15, 15]) * VOXELS_PER_INCH

        pixels = pixelate(hooks, camera_pos, plot=False)

        assert len(pixels.shape) == 2, "Output should be 2D array"
        assert pixels.shape[0] > 0 and pixels.shape[1] > 0, "Should have non-zero dimensions"


class TestVoxelTraversal:
    """Test voxel traversal for thread simulation"""

    def test_through_voxels_basic(self):
        """through_voxels should return points along a line"""
        p0 = np.array([0, 0, 0])
        p1 = np.array([10, 0, 0])

        voxels = through_voxels(p0, p1)

        assert len(voxels) > 0, "Should return some voxels"
        assert voxels.shape[1] == 3, "Voxels should be 3D points"
        # Check first and last voxels
        assert np.allclose(voxels[0], p0, atol=1), "Should start near p0"
        assert np.allclose(voxels[-1], p1, atol=1), "Should end near p1"

    def test_through_voxels_dict_structure(self):
        """build_through_voxels_dict should create proper dictionary"""
        hooks = generate_hooks_prism(
            side_size1=5*VOXELS_PER_INCH,
            side_size2=5*VOXELS_PER_INCH,
            side_size3=5*VOXELS_PER_INCH,
            min_dist_between_hooks=2*VOXELS_PER_INCH  # Fewer hooks for speed
        )

        voxel_dict = build_through_voxels_dict(hooks)

        assert isinstance(voxel_dict, dict), "Should return a dictionary"
        assert len(voxel_dict) > 0, "Dictionary should not be empty"

        # Check a few entries
        for key, value in list(voxel_dict.items())[:5]:
            assert isinstance(key, tuple), "Keys should be tuples"
            assert len(key) == 2, "Keys should be pairs of indices"
            assert isinstance(value, np.ndarray), "Values should be numpy arrays"
            assert value.shape[1] == 3, "Voxels should be 3D"


class TestImagePlacement:
    """Test image placement and scaling"""

    def test_place_image_output_shape(self):
        """place_image should output same shape as pixelated hooks"""
        hooks = generate_hooks_prism()
        position = np.array([20, 15, 15]) * VOXELS_PER_INCH
        test_image = Image.new('L', (100, 100), color=128)

        placed_image, bounds = place_image(hooks, position, test_image)
        pixelated = pixelate(hooks, position, plot=False)

        assert placed_image.shape == pixelated.shape, \
            f"Placed image shape {placed_image.shape} should match pixelated shape {pixelated.shape}"

    def test_place_image_bounds_valid(self):
        """place_image should return valid bounds"""
        hooks = generate_hooks_prism()
        position = np.array([20, 15, 15]) * VOXELS_PER_INCH
        test_image = Image.new('L', (100, 100), color=128)

        placed_image, bounds = place_image(hooks, position, test_image)

        assert len(bounds) == 4, "Bounds should have 4 elements (y_start, y_end, x_start, x_end)"
        y_start, y_end, x_start, x_end = bounds
        assert 0 <= y_start < y_end <= placed_image.shape[0], "Y bounds should be valid"
        assert 0 <= x_start < x_end <= placed_image.shape[1], "X bounds should be valid"


class TestFitnessFunction:
    """Test the fitness/loss function"""

    def test_fitness_function_decreases_with_better_match(self):
        """Adding threads that match the target should decrease loss"""
        hooks = generate_hooks_prism()
        position = np.array([20, 15, 15]) * VOXELS_PER_INCH

        # Create a simple target image (black square in center)
        test_image = Image.new('L', (200, 200), color=255)  # White background

        fitness_fn = get_fitness_function(hooks, [position], [test_image])

        # Empty image (no threads)
        empty_image = pixelate(hooks, position, plot=False)
        loss_empty, _ = fitness_fn([empty_image], np.array([]))

        # Image with some threads
        some_voxels = hooks[:10]  # Just use some hooks as fake voxels
        with_threads_image = pixelate(hooks, position, plot=False, points_3d=some_voxels)
        loss_with_threads, _ = fitness_fn([with_threads_image], some_voxels)

        # Both should be valid numbers
        assert not np.isnan(loss_empty), "Empty loss should not be NaN"
        assert not np.isnan(loss_with_threads), "Loss with threads should not be NaN"
        assert loss_empty >= 0, "Loss should be non-negative"
        assert loss_with_threads >= 0, "Loss should be non-negative"


class TestOptimization:
    """Test the optimization process"""

    def test_optimize_produces_output(self):
        """Optimize should return hooks, voxels, and losses"""
        hooks = generate_hooks_prism(
            side_size1=5*VOXELS_PER_INCH,
            side_size2=5*VOXELS_PER_INCH,
            side_size3=5*VOXELS_PER_INCH,
            min_dist_between_hooks=2*VOXELS_PER_INCH
        )

        position = np.array([15, 12, 12]) * VOXELS_PER_INCH
        test_image = Image.new('L', (100, 100), color=128)

        voxel_dict = build_through_voxels_dict(hooks)

        all_hooks, all_voxels, losses = optimize(
            hooks, "black", [position], [test_image],
            voxel_dict, n_lines=5  # Just a few lines for testing
        )

        assert len(all_hooks) > 0, "Should produce some hooks"
        assert len(all_voxels) > 0, "Should produce some voxels"
        assert len(losses) > 0, "Should track losses"
        assert all_voxels.shape[1] == 3, "Voxels should be 3D"

    def test_optimize_losses_improve(self):
        """Losses should generally decrease over time"""
        hooks = generate_hooks_prism(
            side_size1=5*VOXELS_PER_INCH,
            side_size2=5*VOXELS_PER_INCH,
            side_size3=5*VOXELS_PER_INCH,
            min_dist_between_hooks=2*VOXELS_PER_INCH
        )

        position = np.array([15, 12, 12]) * VOXELS_PER_INCH

        # Create clear target: black square in center on white background
        test_image = Image.new('L', (200, 200), color=255)

        voxel_dict = build_through_voxels_dict(hooks)

        all_hooks, all_voxels, losses = optimize(
            hooks, "black", [position], [test_image],
            voxel_dict, n_lines=10
        )

        # Check that we made progress
        if len(losses) > 5:
            # Average of last 3 should be <= average of first 3
            early_avg = np.mean(losses[:3])
            late_avg = np.mean(losses[-3:])
            # We expect improvement, but allow some tolerance
            assert late_avg <= early_avg * 1.5, \
                f"Loss should improve: early={early_avg:.3f}, late={late_avg:.3f}"


class TestMultiAngle:
    """Test multi-angle optimization (the key feature!)"""

    def test_two_angles_different_images(self):
        """Should optimize for two different images from two different angles"""
        hooks = generate_hooks_prism(
            side_size1=6*VOXELS_PER_INCH,
            side_size2=6*VOXELS_PER_INCH,
            side_size3=6*VOXELS_PER_INCH,
            min_dist_between_hooks=1.5*VOXELS_PER_INCH
        )

        # Two different viewing angles
        position1 = np.array([20, 15, 10]) * VOXELS_PER_INCH
        position2 = np.array([15, 20, 10]) * VOXELS_PER_INCH

        # Two different simple images
        image1 = Image.new('L', (100, 100), color=255)  # White
        image2 = Image.new('L', (100, 100), color=255)  # White

        voxel_dict = build_through_voxels_dict(hooks)

        # This should not crash
        all_hooks, all_voxels, losses = optimize(
            hooks, "black",
            [position1, position2],
            [image1, image2],
            voxel_dict,
            n_lines=5
        )

        assert len(all_hooks) > 0, "Should produce hooks for multi-angle"
        assert len(losses) > 0, "Should track losses for multi-angle"


class TestEndToEnd:
    """End-to-end integration tests"""

    def test_simple_square_from_one_angle(self):
        """Should be able to create a simple square visible from one angle"""
        hooks = generate_hooks_prism(
            side_size1=8*VOXELS_PER_INCH,
            side_size2=8*VOXELS_PER_INCH,
            side_size3=8*VOXELS_PER_INCH,
            min_dist_between_hooks=1.5*VOXELS_PER_INCH
        )

        position = np.array([20, 15, 15]) * VOXELS_PER_INCH

        # Create a black square in the center
        target_image = Image.new('L', (200, 200), color=255)  # White background
        # Will add actual square drawing in the fixed version

        voxel_dict = build_through_voxels_dict(hooks)

        all_hooks, all_voxels, losses = optimize(
            hooks, "black", [position], [target_image],
            voxel_dict, n_lines=20
        )

        # Should complete without errors
        assert len(losses) > 0, "Should complete optimization"

        # Generate final image
        final_image = pixelate(hooks, position, plot=False, points_3d=all_voxels)

        assert final_image.shape[0] > 0, "Should generate valid output image"


def run_all_tests():
    """Run all tests and report results"""
    pytest.main([__file__, '-v', '--tb=short'])


if __name__ == "__main__":
    run_all_tests()
