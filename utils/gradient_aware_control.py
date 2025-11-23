import torch
import torch.nn.functional as F


def compute_gradient_map(error_map: torch.Tensor) -> torch.Tensor:
    """
    Computes gradient magnitude map from the absolute rendering error |gt - rendered|.
    """
    if error_map.dim() == 3 and error_map.shape[0] == 3:
        gray = 0.2989 * error_map[0] + 0.5870 * error_map[1] + 0.1140 * error_map[2]
    else:
        gray = error_map.squeeze()

    gray = gray.unsqueeze(0).unsqueeze(0)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=error_map.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=error_map.device).view(1, 1, 3, 3)

    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-12).squeeze()
    return grad_mag


def _project_points(gaussians, camera, indices):
    xyz = gaussians.get_xyz[indices]
    ones = torch.ones((xyz.shape[0], 1), device=xyz.device)
    hom = torch.cat([xyz, ones], dim=1)
    proj = hom @ camera.world_view_transform.T
    proj = proj @ camera.projection_matrix.T
    proj = proj[:, :3] / proj[:, 3:4].clamp(min=1e-8)

    pixel_x = ((proj[:, 0] + 1.0) * 0.5 * camera.image_width)
    pixel_y = ((proj[:, 1] + 1.0) * 0.5 * camera.image_height)
    pixel_x = pixel_x.clamp(0, camera.image_width - 1).long()
    pixel_y = pixel_y.clamp(0, camera.image_height - 1).long()
    return pixel_x, pixel_y


def _kth_percentile(values, percentile):
    if values.numel() == 0:
        return torch.tensor(0.0, device=values.device)
    percentile = float(torch.clamp(torch.tensor(percentile, device=values.device), 0.0, 1.0))
    flat = values.reshape(-1)
    if flat.numel() == 1:
        return flat[0]
    k = max(1, int(percentile * (flat.numel() - 1)) + 1)
    return torch.kthvalue(flat, k).values


def gradient_aware_pruning(gaussians, grad_importance, gamma_iter, camera, max_points=5000):
    """
    Combines opacity and gradient importance to decide which Gaussians to keep.
    Only a random subset is examined per iteration for robustness.
    """
    num_gaussians = gaussians.get_xyz.shape[0]
    device = gaussians.get_xyz.device
    if num_gaussians == 0:
        return torch.ones(0, dtype=torch.bool, device=device)

    sample_size = min(max_points, num_gaussians)
    sample_idx = torch.randperm(num_gaussians, device=device)[:sample_size]

    opacities = gaussians.get_opacity.squeeze(-1)[sample_idx]
    px, py = _project_points(gaussians, camera, sample_idx)
    grad_vals = grad_importance[py, px]

    q_opacity = _kth_percentile(opacities, gamma_iter)
    q_gradient = _kth_percentile(grad_vals, gamma_iter)

    keep_sample = (opacities >= q_opacity) | (grad_vals >= q_gradient)
    keep_mask = torch.ones(num_gaussians, dtype=torch.bool, device=device)
    keep_mask[sample_idx] = keep_sample
    return keep_mask


def gradient_aware_density_control(
    gaussians,
    camera,
    grad_importance,
    position_grad_threshold=0.0002,
    importance_threshold=0.1,
    strategy_thresholds=(0.3, 0.6),
    scene_extent=1.0,
    radii=None,
    max_points=5000,
):
    """
    Applies importance-stratified densification using gradient importance.
    """
    num_gaussians = gaussians.get_xyz.shape[0]
    if num_gaussians == 0:
        return

    position_grads = gaussians.xyz_gradient_accum / torch.clamp(gaussians.denom, min=1e-8)
    position_grads[position_grads.isnan()] = 0.0
    position_grads_flat = position_grads.squeeze(-1)

    sample_size = min(max_points, num_gaussians)
    sample_idx = torch.randperm(num_gaussians, device=position_grads_flat.device)[:sample_size]
    px, py = _project_points(gaussians, camera, sample_idx)
    importance_vals = grad_importance[py, px]
    sample_grads = position_grads_flat[sample_idx]

    high_thresh, medium_thresh = float(strategy_thresholds[1]), float(strategy_thresholds[0])

    high_mask_sample = (sample_grads > position_grad_threshold) & (importance_vals > high_thresh)
    medium_mask_sample = (sample_grads > position_grad_threshold) & (importance_vals > medium_thresh) & (~high_mask_sample)
    low_mask_sample = (
        (sample_grads > position_grad_threshold)
        & (importance_vals > importance_threshold)
        & (~high_mask_sample)
        & (~medium_mask_sample)
    )

    mask_high = torch.zeros(num_gaussians, dtype=torch.bool, device=position_grads_flat.device)
    mask_medium = torch.zeros_like(mask_high)
    mask_low = torch.zeros_like(mask_high)
    mask_high[sample_idx[high_mask_sample]] = True
    mask_medium[sample_idx[medium_mask_sample]] = True
    mask_low[sample_idx[low_mask_sample]] = True

    if radii is not None:
        gaussians.tmp_radii = radii
    else:
        if getattr(gaussians, "tmp_radii", None) is None or gaussians.tmp_radii.shape[0] != num_gaussians:
            gaussians.tmp_radii = torch.zeros(num_gaussians, device=position_grads_flat.device)

    def _apply(grads_source, mask, mode, threshold_factor, split_N=2):
        if not mask.any():
            return
        grads = grads_source.clone()
        grads[~mask] = 0.0
        if mode == "split":
            gaussians.densify_and_split(grads, position_grad_threshold * threshold_factor, scene_extent, N=split_N)
        else:
            gaussians.densify_and_clone(grads, position_grad_threshold * threshold_factor, scene_extent)

    _apply(position_grads, mask_high, "split", 0.5, split_N=3)
    _apply(position_grads, mask_medium, "clone", 1.0)
    _apply(position_grads, mask_low, "split", 2.0, split_N=2)


def get_iterative_gamma(iteration, max_iterations, gamma_target=0.8):
    """
    Schedules gamma from 0 -> gamma_target using iterative pruning schedule.
    """
    if max_iterations <= 0:
        return gamma_target
    progress = max(1.0, float(iteration))
    ratio = min(progress / float(max_iterations), 0.999)
    if ratio <= 0:
        return gamma_target
    return 1.0 - (1.0 - gamma_target) ** (1.0 / ratio)

