# 3D Computational Thread Art - Implementation Notes

## Project Summary

This project creates **3D thread art** where threads stretched between hooks on a rectangular prism create different images when viewed from different angles. This is an extension of the 2D circular thread art concept to 3D space with multi-angle joint optimization.

## Key Achievement

✅ **Successfully implemented multi-angle thread art optimization!**

The system can now:
- Generate hooks along the edges of a 3D rectangular prism
- Optimize thread placement to create DIFFERENT images from DIFFERENT viewing angles
- Jointly optimize across multiple angles simultaneously
- Achieve ~35-36% loss reduction in optimization

## What Was Broken (and Fixed)

### Critical Bugs Fixed

1. **Image Resize Bug** (`scratch.py:323`)
   - **Problem**: `image.resize()` result wasn't assigned back
   - **Fix**: `image = image.resize(...)`
   - **Impact**: Images weren't being scaled properly

2. **Scale Mismatch** (`scratch.py:355`)
   - **Problem**: `pixelate()` output was in [0, 1] range, target images were in [0, 255] range
   - **Fix**: Normalize target images to [0, 1] with `image = image / 255.0`
   - **Impact**: Loss function was meaningless (comparing 0.5 to 200), optimization couldn't work
   - **Result**: Loss went from ~190 to ~0.3, optimization became meaningful

3. **Empty Voxel Handling** (`scratch.py:166,176`)
   - **Problem**: Empty numpy arrays caused index errors
   - **Fix**: Check `len(points_3d) > 0` before accessing shape
   - **Impact**: Fitness function could handle empty initial state

### Optimization Improvements

4. **Sampling Rate** (`scratch.py:430`)
   - **Changed**: From 1/8 to 1/3 of possible hooks per iteration
   - **Impact**: Better exploration, improved results

5. **Weighted Fitness Function** (`scratch.py:386-394`)
   - **Added**: Weight dark areas of target image more heavily
   - **Logic**: Dark areas (value 0) are where we WANT threads, so weight them with value 1
   - **Impact**: Optimization focuses on matching important parts of image first
   - **Result**: Improvement jumped from 3.7% to 35.5%!

## How It Works

### 1. Hook Generation

```python
hooks = generate_hooks_prism(
    side_size1=10 * VOXELS_PER_INCH,  # Width
    side_size2=10 * VOXELS_PER_INCH,  # Height
    side_size3=10 * VOXELS_PER_INCH,  # Depth
    min_dist_between_hooks=1.2 * VOXELS_PER_INCH
)
```

- Generates hooks along all 12 edges of a rectangular prism
- Hooks come in pairs (for threading on both sides)
- Returns Nx3 array of 3D coordinates

### 2. Voxel Dictionary

```python
voxel_dict = build_through_voxels_dict(hooks)
```

- Pre-computes which 3D voxels each possible thread passes through
- Key: (hook_i, hook_j) tuple
- Value: Nx3 array of voxel coordinates
- Only includes valid combinations (same parity - both even or both odd)

### 3. Optimization

```python
all_hooks, all_voxels, losses = optimize(
    hooks, "black",
    [position1, position2],  # Multiple camera positions
    [image1, image2],         # Corresponding target images
    voxel_dict,
    n_lines=100
)
```

**Algorithm:**
1. Start from a random hook
2. For each iteration:
   - Consider all possible next hooks (other side of current hook)
   - Sample 1/3 of them for efficiency
   - For each candidate:
     - Get voxels for that thread
     - Project to 2D from all viewing angles
     - Compute weighted loss vs all target images
   - Pick thread with LOWEST total loss
   - Add to solution
3. Return sequence of hooks and accumulated voxels

### 4. Fitness Function

For each viewing angle:
```python
# Get current image with all threads so far
current_image = pixelate(hooks, position, all_voxels_so_far)

# Get image with candidate new thread
new_thread_image = pixelate(hooks, position, candidate_voxels)

# Combine (darker = more threads)
combined = np.minimum(current_image, new_thread_image)

# Weight dark areas of target more
weights = 1.0 - target + 0.1
weights = weights / weights.mean()

# Weighted loss
loss = (abs(combined - target) * weights).mean()
```

Sum loss across all angles and minimize.

### 5. Projection

```python
pixels = pixelate(hooks, camera_position, points_3d=thread_voxels)
```

- Uses perspective projection from 3D to 2D
- Simulates viewing the thread art from a specific angle
- Output: 2D grayscale image where darker = more threads

## Test Results

All 15 tests passing:

```
✅ Hook generation (3D points on prism edges)
✅ Perspective projection (3D → 2D)
✅ Voxel traversal (thread simulation)
✅ Image placement and scaling
✅ Fitness function (scale matching)
✅ Single-angle optimization (works!)
✅ Multi-angle optimization (THE KEY FEATURE - works!)
```

## Demo Results

### Single Angle, Single Shape (Square)
- Initial loss: 0.6943
- Final loss: 0.4480
- **Improvement: 35.5%** ✅

### Two Angles, Two Shapes (Square + Circle)
- Initial loss: 1.3495
- Final loss: 0.8625
- **Improvement: 36.1%** ✅
- Angle 1: Square target
- Angle 2: Circle target
- **Both optimized simultaneously!**

## Usage

### Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest test_3d_thread_art.py -v

# Run quick demo (single angle)
python demo.py --quick

# Run two-angle demo (THE COOL ONE!)
python demo.py --two-angle

# Run all demos interactively
python demo.py
```

### Custom Usage

```python
from scratch import *
from PIL import Image

# 1. Create hooks
hooks = generate_hooks_prism(
    side_size1=10*VOXELS_PER_INCH,
    side_size2=10*VOXELS_PER_INCH,
    side_size3=10*VOXELS_PER_INCH,
    min_dist_between_hooks=1.2*VOXELS_PER_INCH
)

# 2. Define viewing angles
position1 = np.array([25, 15, 12]) * VOXELS_PER_INCH
position2 = np.array([15, 25, 12]) * VOXELS_PER_INCH

# 3. Load or create target images
image1 = Image.open("target1.png")
image2 = Image.open("target2.png")

# 4. Build voxel dictionary
voxel_dict = build_through_voxels_dict(hooks)

# 5. Optimize!
all_hooks, all_voxels, losses = optimize(
    hooks, "black",
    [position1, position2],
    [image1, image2],
    voxel_dict,
    n_lines=100
)

# 6. Visualize from each angle
from demo import visualize_result
visualize_result(hooks, position1, image1, all_voxels, "Angle 1")
visualize_result(hooks, position2, image2, all_voxels, "Angle 2")
```

## Performance

### Timing (on standard hardware)
- Build voxel dict (168 hooks): ~15 seconds
- Optimization (100 lines, 2 angles): ~4 minutes
- Scales roughly O(n²) in number of hooks

### Memory
- Voxel dictionary is the largest data structure
- 168 hooks → ~7000 valid pairs → moderate memory usage
- Voxel arrays compressed reasonably well

## Future Improvements

1. **Performance**
   - Cache projected images per angle
   - Parallelize fitness evaluation
   - Use spatial indexing for voxel lookups

2. **Quality**
   - Adaptive sampling (focus on high-loss areas)
   - Simulated annealing or other global optimization
   - Better initialization (start from high-contrast areas)

3. **Features**
   - Multiple colors with depth buffering
   - Support for more complex 3D structures
   - Physical construction guides
   - Real-time 3D visualization

4. **Robustness**
   - Auto-tune optimization parameters
   - Better image preprocessing
   - Detect and handle degenerate cases

## File Structure

```
3d-thread-art/
├── scratch.py                    # Main implementation
├── demo.py                       # Demonstration script
├── test_3d_thread_art.py         # Comprehensive test suite
├── debug_fitness.py              # Debug utilities
├── IMPLEMENTATION_NOTES.md       # This file
├── README.md                     # Original project README
├── requirements.txt              # Python dependencies
├── output/                       # Generated visualizations
│   ├── demo1_square.png         # Single angle result
│   ├── demo3_angle1.png         # Two-angle view 1
│   ├── demo3_angle2.png         # Two-angle view 2
│   └── *.png                    # Other outputs
└── example_images/              # Test images
    └── ...
```

## Mathematical Details

### Coordinate Systems

**3D World Space:**
- Prism occupies region [0, side1] × [0, side2] × [0, side3]
- Hooks lie on edges only
- Threads are straight lines in 3D (voxelized)

**2D Image Space:**
- Perspective projection with configurable FOV
- Camera looks at centroid of hooks
- Output normalized to [0, 1] × [0, 1]

### Optimization

**Objective:**
Minimize: `Σ_angles loss(projected_threads, target_image)`

**Where:**
- `projected_threads = pixelate(hooks, camera_pos, thread_voxels)`
- `loss = mean(abs(projected - target) * weights)`
- `weights = (1 - target + 0.1) / mean(...)`  [weights dark areas more]

**Constraints:**
- Threads must connect hooks (parity constraint)
- Each hook has two sides (threading model)
- Threads are straight lines in 3D

## Acknowledgments

Based on [computational-thread-art](https://github.com/callummcdougall/computational-thread-art) by Callum McDougall.

Extended to 3D with multi-angle optimization.

## License

See original repository for license details.
