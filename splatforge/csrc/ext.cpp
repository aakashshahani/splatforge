#include <torch/extension.h>

std::vector<torch::Tensor> rasterize_forward(torch::Tensor means2d, torch::Tensor conics,
                                             torch::Tensor colors, torch::Tensor opacities,
                                             torch::Tensor depths, torch::Tensor radii,
                                             int64_t width, int64_t height, torch::Tensor bg);

std::vector<torch::Tensor> rasterize_backward(
    torch::Tensor means2d, torch::Tensor conics, torch::Tensor colors, torch::Tensor opacities,
    torch::Tensor depths, torch::Tensor bg, torch::Tensor point_list, torch::Tensor ranges,
    torch::Tensor final_T, torch::Tensor n_contrib, int64_t width, int64_t height,
    torch::Tensor g_rgb, torch::Tensor g_alpha, torch::Tensor g_depth);

std::vector<torch::Tensor> preprocess_forward(torch::Tensor means, torch::Tensor scales,
                                              torch::Tensor quats, torch::Tensor sh,
                                              torch::Tensor R, torch::Tensor t, torch::Tensor pos,
                                              double fx, double fy, double cx, double cy,
                                              int64_t width, int64_t height, int64_t degree);

std::vector<torch::Tensor> preprocess_backward(
    torch::Tensor means, torch::Tensor scales, torch::Tensor quats, torch::Tensor sh,
    torch::Tensor R, torch::Tensor t, torch::Tensor pos, double fx, double fy, double cx,
    double cy, int64_t width, int64_t height, int64_t degree, torch::Tensor radii,
    torch::Tensor clamped, torch::Tensor g_means2d, torch::Tensor g_conics,
    torch::Tensor g_depths, torch::Tensor g_colors);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_forward", &rasterize_forward, "splat rasterizer, forward");
  m.def("rasterize_backward", &rasterize_backward, "splat rasterizer, backward");
  m.def("preprocess_forward", &preprocess_forward, "project + color splats, forward");
  m.def("preprocess_backward", &preprocess_backward, "project + color splats, backward");
}
