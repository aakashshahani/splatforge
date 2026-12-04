# Deriving the backward pass

This is the math behind `splatforge/csrc/rasterize.cu` and `splatforge/csrc/preprocess.cu`.
Every formula here is checked numerically: the CUDA gradients match PyTorch autograd on
the reference renderer (`render_ref.py`) to about 1e-6, and the reference is gradchecked
against finite differences in float64.

## 1. Blending

For one pixel, the splats that touch its tile are sorted front to back, $i = 1 \dots K$.
Splat $i$ has a screen-space mean $\mu_i$, a conic (inverse 2D covariance)
$Q_i = \begin{pmatrix} a & b \\ b & c \end{pmatrix}$, an opacity $o_i$, a color
$\mathbf{c}_i$ and a view depth $z_i$. With $\mathbf{d} = \mathbf{p} - \mu_i$ the offset
from the pixel center,

$$
\begin{aligned}
\text{power}_i &= -\tfrac12 \left(a\,d_x^2 + c\,d_y^2\right) - b\,d_x d_y, \qquad G_i = e^{\text{power}_i} \\
\alpha_i &= \min(0.99,\; o_i G_i) \\
T_i &= \prod_{j<i} (1 - \alpha_j) \\
C &= \sum_i \alpha_i T_i \, \mathbf{c}_i + T_{K+1} \, \mathbf{b}
\end{aligned}
$$

where $\mathbf{b}$ is the background. Splats with $\alpha_i < 1/255$ are skipped, and
blending stops before the splat that would push $T$ below $10^{-4}$. The renderer also
outputs accumulated alpha $A = 1 - T_{K+1}$ and depth $D = \sum_i \alpha_i T_i z_i$.

It helps to treat all three as one blend of a per-splat feature
$\mathbf{f}_i = (\mathbf{c}_i, 1, z_i)$ over a background $\mathbf{f}_\text{bg} = (\mathbf{b}, 0, 0)$.

## 2. Gradient with respect to the feature

Each output is linear in each splat's feature:

$$\frac{\partial F}{\partial \mathbf{f}_i} = \alpha_i T_i = w_i$$

so the color and depth gradients are $w_i$ times the upstream gradient. (This identity is also
what makes training-free feature lifting work; see `semantic.lift`.)

## 3. Gradient with respect to alpha

$\alpha_i$ appears in its own term and inside $T_j$ for every $j > i$. Define the "color
behind" splat $i$, as seen from just in front of it:

$$\mathbf{S}_i = \sum_{j>i} \alpha_j \Big(\prod_{i<k<j} (1-\alpha_k)\Big) \mathbf{f}_j + \Big(\prod_{k>i}(1-\alpha_k)\Big)\mathbf{f}_\text{bg}$$

Then $F = \sum_{j<i}(\dots) + T_i\left[\alpha_i \mathbf{f}_i + (1-\alpha_i)\mathbf{S}_i\right]$,
and since neither the prefix nor $\mathbf{S}_i$ depends on $\alpha_i$,

$$\frac{\partial F}{\partial \alpha_i} = T_i\,(\mathbf{f}_i - \mathbf{S}_i).$$

$\mathbf{S}_i$ obeys a backward recursion, which is why the kernel walks each pixel's list
from back to front:

$$\mathbf{S}_K = \mathbf{f}_\text{bg}, \qquad \mathbf{S}_{i} = \alpha_{i+1}\mathbf{f}_{i+1} + (1-\alpha_{i+1})\,\mathbf{S}_{i+1}$$

(only over splats that actually contributed). The forward pass stores just $T_{K+1}$ and
the index of the last contributor per pixel. Going backwards, the kernel recovers each
$T_i = T_{i+1} / (1 - \alpha_i)$ by division, which is safe because $\alpha \le 0.99$. So
nothing per-splat-per-pixel is ever stored.

## 4. Through the Gaussian

With the clamp, $\partial\alpha/\partial(o G) = 1$ if $o G \le 0.99$ and $0$ otherwise
(the true derivative of $\min$; the reference renderer uses autograd, so the kernel has to
agree with it). When unclamped:

$$
\frac{\partial \alpha}{\partial o} = G, \qquad
\frac{\partial \alpha}{\partial\,\text{power}} = o\,G
$$

and from the quadratic form, with $\mathbf{d} = \mathbf{p} - \mu$:

$$
\frac{\partial\,\text{power}}{\partial \mu_x} = a\,d_x + b\,d_y, \quad
\frac{\partial\,\text{power}}{\partial \mu_y} = c\,d_y + b\,d_x, \quad
\frac{\partial\,\text{power}}{\partial (a, b, c)} = \left(-\tfrac12 d_x^2,\; -d_x d_y,\; -\tfrac12 d_y^2\right)
$$

All 32 lanes of a warp process the same splat at the same time, so these per-pixel
contributions are summed across the warp with shuffles and written with one set of
atomics per warp.

## 5. From the conic back to 3D

The 2D covariance is $\Sigma' = T \Sigma T^\top + 0.3 I$ with $T = J W$: $W$ the
world-to-camera rotation and $J$ the Jacobian of perspective projection at the splat's
camera-space mean $(x, y, z)$:

$$J = \begin{pmatrix} f_x/z & 0 & -f_x t_x/z^2 \\ 0 & f_y/z & -f_y t_y/z^2 \end{pmatrix}$$

where $t_x = \operatorname{clamp}(x/z, \pm 1.3\tan\tfrac{\text{fov}_x}{2})\, z$ (and likewise
$t_y$) keeps splats far outside the frustum from blowing up.

**Conic.** $Q = \Sigma'^{-1}$, i.e. $(A, B, C) = (c, -b, a)/\det$ for
$\Sigma' = \begin{pmatrix} a & b\\ b & c\end{pmatrix}$, $\det = ac - b^2$. Differentiating,

$$
\begin{aligned}
\partial L/\partial a &= \left(-g_A c^2 + g_B\, b c - g_C\, b^2\right)/\det^2 \\
\partial L/\partial b &= \left(2 g_A\, b c - g_B (ac + b^2) + 2 g_C\, a b\right)/\det^2 \\
\partial L/\partial c &= \left(-g_A b^2 + g_B\, a b - g_C a^2\right)/\det^2
\end{aligned}
$$

The reference reads only the $[0][1]$ entry of the symmetric matrix, so the upstream
gradient on $\Sigma'$ is $G = \begin{pmatrix} \partial_a & \partial_b \\ 0 & \partial_c \end{pmatrix}$.

**Covariance chain.** For $\Sigma' = T\Sigma T^\top$:

$$\frac{\partial L}{\partial \Sigma} = T^\top G\, T, \qquad \frac{\partial L}{\partial T} = (G + G^\top)\, T \Sigma$$

then $\partial L/\partial J = (\partial L/\partial T)\, W^\top$, and from $J$ to the
camera-space mean. Through the clamp: when $x/z$ is inside the limit, $t_x = x$ and the
gradient flows to $x$; when clamped, $t_x = L z$ and it flows to $z$ instead.

**Scale and rotation.** $\Sigma = M M^\top$ with $M = R(q)\,\operatorname{diag}(s)$:

$$\frac{\partial L}{\partial M} = \left(\frac{\partial L}{\partial \Sigma} + \frac{\partial L}{\partial \Sigma}^{\!\top}\right) M, \qquad
\frac{\partial L}{\partial s_k} = \sum_r \frac{\partial L}{\partial M_{rk}} R_{rk}, \qquad
\frac{\partial L}{\partial R_{rk}} = \frac{\partial L}{\partial M_{rk}} s_k$$

and through $R$ of the normalized quaternion $\hat q = q / \lVert q \rVert$, finishing with
$\partial L/\partial q = (\mathbf{g} - \hat q\,(\hat q \cdot \mathbf{g}))/\lVert q \rVert$.

## 6. Color

View-dependent color is $\mathbf{c} = \max\!\left(0,\, \sum_k Y_k(\hat{\mathbf{v}})\, \mathbf{h}_k + 0.5\right)$
with real spherical harmonics $Y_k$ up to degree 3 and $\hat{\mathbf{v}}$ the unit
direction from the camera to the splat. The coefficient gradients are $Y_k$ times the
color gradient (zero where the color was clamped). The direction gradient uses the
analytic partials of each $Y_k$, then goes through the normalization
$\partial\hat{\mathbf v}/\partial\mathbf{v} = (I - \hat{\mathbf v}\hat{\mathbf v}^\top)/\lVert\mathbf v\rVert$
into the splat's mean.
