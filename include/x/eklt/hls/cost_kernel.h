#pragma once

// Cost function of the EKLT optimizer (ErrorRotation, equation (7) of the paper) with hand-written derivatives, in the
// form that Vitis HLS synthesizes: fixed sizes, plain arrays, no Ceres, OpenCV or Eigen, no dynamic memory.
//
// Same two passes and formulas as ErrorRotationAnalytic (src/x/eklt/error_analytic.cpp), and the same bicubic
// interpolation as ceres::BiCubicInterpolator (Ceres 1.14), computed in another order (see hermiteWeights) and on a
// window of the template gradient around the feature instead of the whole image.
//
// T is the number type: float in EKLT-VIO (EKLT_COST=kernel) and for HLS, double only to check that the code gives
// the same numbers as the original. Both come from this one source text, so they can only differ in precision.

#include <cmath>

namespace x {
namespace kernel {

constexpr int kPatchSize = 19;                       // EKLT patch, eklt_patch_size
constexpr int kHalfSize = (kPatchSize - 1) / 2;
constexpr int kNumPixels = kPatchSize * kPatchSize;  // = number of residuals
constexpr int kNumParams = 4;                        // theta, tx, ty, phi
constexpr int kWindowSize = 48;                      // template gradient window, kWindowSize x kWindowSize x (Ix, Iy)

// Number of partial sums of each sum P_k of pass 1, equal to the latency of a float addition in the HLS kernel (8 cycles
// at 5 ns). A sum S += x carried from one pixel to the next makes each pixel wait for the addition of the previous one,
// so the pipeline could start a pixel only every 8 cycles. With 8 partial sums, a partial sum is added to only every
// 8th pixel, by then its previous addition is finished, and a pixel can start every cycle.
constexpr int kNumPartialSums = 8;

// Number of partial sums of S. S is accumulated in a small memory rather than in registers (see pass 1), and reading
// the partial sum, adding to it and writing it back takes about 10 cycles: with 8 partial sums a pixel could start
// only every 2 cycles, with 16 every cycle. A power of 2, so that i mod kNumPartialSumsS is i & (kNumPartialSumsS - 1).
constexpr int kNumPartialSumsS = 16;

// Adds x to the oldest partial sum, the last one, and puts the result first: a partial sum is added to again only
// kNumPartialSums calls later. Every index is a constant, so HLS sees the distance without a directive. Used for the
// sums P_k. For S, HLS turns the copies into additions of 0, so S uses part[i mod 16] and a dependence directive.
template <typename T>
inline void accumulate(T part[kNumPartialSums], T x) {
  const T sum = part[kNumPartialSums - 1] + x;
  for (int l = kNumPartialSums - 1; l > 0; --l)
    part[l] = part[l - 1];
  part[0] = sum;
}

// Sum of the partial sums, as a tree of 3 levels of additions.
template <typename T>
inline T reduce(const T part[kNumPartialSums]) {
  static_assert(kNumPartialSums == 8, "reduce() is written for 8 partial sums");
  return ((part[0] + part[4]) + (part[2] + part[6])) + ((part[1] + part[5]) + (part[3] + part[7]));
}

// Sum of the partial sums of S, as a tree of 4 levels of additions.
template <typename T>
inline T reduceS(const T part[kNumPartialSumsS]) {
  static_assert(kNumPartialSumsS == 2 * kNumPartialSums, "reduceS() is written for twice kNumPartialSums");
  return reduce(part) + reduce(part + kNumPartialSums);
}

// The cubic of ceres::CubicHermiteSpline through p1 at s = 0 and p2 at s = 1, with the slopes (p2 - p0) / 2 and
// (p3 - p1) / 2 there, written as weighted sums of the 4 values: f(s) = sum_j w_j(s) p_j, df/ds = sum_j dw_j(s) p_j.
// Ceres computes the coefficients of the polynomial from the 4 values, then evaluates it: about 15 multiplications per
// cubic, and bicubic() evaluates 12 cubics at only two values of s. The weights depend on s alone, so they are computed
// once per s, and each cubic is then a dot product of 4 terms. Same cubic, other rounding than Ceres.
//   w_0 = (-s^3 + 2 s^2 - s) / 2      dw_0 = (-3 s^2 + 4 s - 1) / 2
//   w_1 = (3 s^3 - 5 s^2 + 2) / 2     dw_1 = (9 s^2 - 10 s) / 2
//   w_2 = (-3 s^3 + 4 s^2 + s) / 2    dw_2 = (-9 s^2 + 8 s + 1) / 2
//   w_3 = (s^3 - s^2) / 2             dw_3 = (3 s^2 - 2 s) / 2
template <typename T>
inline void hermiteWeights(T s, T w[4], T dw[4]) {
  const T s2 = s * s;
  const T h1 = T(0.5) * s, h2 = T(0.5) * s2, h3 = T(0.5) * s2 * s;  // s / 2, s^2 / 2, s^3 / 2
  w[0] = (s2 - h3) - h1;
  w[1] = (T(3.0) * h3 - T(5.0) * h2) + T(1.0);
  w[2] = (T(4.0) * h2 - T(3.0) * h3) + h1;
  w[3] = h3 - h2;
  dw[0] = (T(2.0) * s - T(3.0) * h2) - T(0.5);
  dw[1] = T(9.0) * h2 - T(5.0) * s;
  dw[2] = (T(4.0) * s - T(9.0) * h2) + T(0.5);
  dw[3] = T(3.0) * h2 - s;
}

// sum_j w_j p_j, as a tree of additions
template <typename T>
inline T dot4(const T w[4], T p0, T p1, T p2, T p3) {
  return (w[0] * p0 + w[1] * p1) + (w[2] * p2 + w[3] * p3);
}

// first row or column of the 4x4 cells, clamped so that the 4 cells stay inside the window
inline int clampBlockStart(int i) { return i < 0 ? 0 : (i > kWindowSize - 4 ? kWindowSize - 4 : i); }

// The value among v0 .. v3 that the run-time index s (0 .. 3) selects: a 4-input multiplexer.
template <typename T>
inline T select4(int s, T v0, T v1, T v2, T v3) {
  return s == 0 ? v0 : (s == 1 ? v1 : (s == 2 ? v2 : v3));
}

// ceres::BiCubicInterpolator::Evaluate(r, c) on the window. r, c: image row and column of the point. window[0][0] is
// the image cell (row0, col0). Returns the gradient f = (Ix, Iy) at the point and its slopes along the rows (dfdr) and
// the columns (dfdc). The fraction inside the cell comes from the image coordinates, as in Ceres, the window only
// shifts the indexes. Returns false if the 4x4 cells around the point are not all inside the window: the values then
// come from the 4x4 cells at the window edge, not from the image.
//
// The 4x4 cells are read by bank of the HLS kernel, whose window is split cyclically by 4 along the rows and the
// columns: bank (br, bc) holds the cells whose row mod 4 = br and column mod 4 = bc. 4 consecutive rows hold each row
// bank once, so each bank holds exactly one of the 16 cells. The loops go over the banks (br, bc), constants once
// unrolled, and read row 4 * ar + br, column 4 * ac + bc, which HLS maps to bank (br, bc) at address (ar, ac). Each
// bank is then read once per call. Looping over the rows of the block instead, as Ceres does, gives rows whose bank is
// known only at run time, and every read goes to all the banks. The values are then put back in the order of the
// block: row j of the block is in bank (first row + j) mod 4.
template <typename T>
inline bool bicubic(const T window[kWindowSize][kWindowSize][2], int row0, int col0, T r, T c,
                    T f[2], T dfdr[2], T dfdc[2]) {
  const int row = static_cast<int>(std::floor(r));
  const int col = static_cast<int>(std::floor(c));
  const T sr = r - T(row), sc = c - T(col);

  // the 4x4 cells: rows row-1 .. row+2, columns col-1 .. col+2, in window indexes
  const int wr = row - row0, wc = col - col0;
  const bool inside = wr - 1 >= 0 && wr + 2 <= kWindowSize - 1 && wc - 1 >= 0 && wc + 2 <= kWindowSize - 1;
  const int r_first = clampBlockStart(wr - 1), c_first = clampBlockStart(wc - 1);

  // read by bank: the cell of bank (br, bc) is at row 4 * ar + br, column 4 * ac + bc, with ar = (r_first + 3 - br) / 4
  // (r_first >= 0, so >> 2 is the division)
  T bank[4][4][2];
  for (int br = 0; br < 4; ++br) {
    const int ar = (r_first + 3 - br) >> 2;
    for (int bc = 0; bc < 4; ++bc) {
      const int ac = (c_first + 3 - bc) >> 2;
      for (int k = 0; k < 2; ++k)
        bank[br][bc][k] = window[4 * ar + br][4 * ac + bc][k];
    }
  }

  // back in the order of the block, columns first, then rows: column m of the block is in column bank
  // (c_first + m) mod 4, row j in row bank (r_first + j) mod 4
  T by_col[4][4][2];  // [row bank][column of the block][k]
  for (int m = 0; m < 4; ++m) {
    const int bc = (c_first + m) & 3;
    for (int br = 0; br < 4; ++br)
      for (int k = 0; k < 2; ++k)
        by_col[br][m][k] = select4(bc, bank[br][0][k], bank[br][1][k], bank[br][2][k], bank[br][3][k]);
  }
  T cell[4][4][2];  // [row of the block][column of the block][k]
  for (int j = 0; j < 4; ++j) {
    const int br = (r_first + j) & 3;
    for (int m = 0; m < 4; ++m)
      for (int k = 0; k < 2; ++k)
        cell[j][m][k] = select4(br, by_col[0][m][k], by_col[1][m][k], by_col[2][m][k], by_col[3][m][k]);
  }

  // weights of the cubic along the columns (at sc) and across the rows (at sr)
  T w_col[4], dw_col[4], w_row[4], dw_row[4];
  hermiteWeights(sc, w_col, dw_col);
  hermiteWeights(sr, w_row, dw_row);

  // along each of the 4 rows: value and slope along the columns at sc
  T f_row[4][2], dfdc_row[4][2];
  for (int j = 0; j < 4; ++j)
    for (int k = 0; k < 2; ++k) {
      f_row[j][k] = dot4(w_col, cell[j][0][k], cell[j][1][k], cell[j][2][k], cell[j][3][k]);
      dfdc_row[j][k] = dot4(dw_col, cell[j][0][k], cell[j][1][k], cell[j][2][k], cell[j][3][k]);
    }

  // across the rows at sr: the value and the slope along the rows, then the slope along the columns
  for (int k = 0; k < 2; ++k) {
    f[k] = dot4(w_row, f_row[0][k], f_row[1][k], f_row[2][k], f_row[3][k]);
    dfdr[k] = dot4(dw_row, f_row[0][k], f_row[1][k], f_row[2][k], f_row[3][k]);
    dfdc[k] = dot4(w_row, dfdc_row[0][k], dfdc_row[1][k], dfdc_row[2][k], dfdc_row[3][k]);
  }
  return inside;
}

// The cost function. Inputs:
//   window       template gradient (Ix, Iy) around the feature, window[0][0] = image cell (row0, col0)
//   event_term   e_i / |e|, the normalized event frame, row major (y, x)
//   origin_x/_y  image position of patch pixel (0, 0): patch center - kHalfSize
//   theta .. phi the parameters
// Outputs: residuals r_i, and if with_jacobian the Jacobian J[i] = d r_i / d(theta, tx, ty, phi).
// Returns the number of pixels whose 4x4 interpolation cells were not all inside the window (must stay 0).
//
// For pixel i, with q the position where the template gradient g is read, v = (cos phi, sin phi) and a = g . v:
//   r_i  = a_i / sqrt(S) + e_i / |e|,           S = 1e-3 + sum_j a_j^2
//   J_ik = (da_i/dk - a_i * P_k / S) / sqrt(S),  P_k = sum_j a_j * da_j/dk
// S and the four sums P_k need every pixel, hence two passes over the patch. Each sum is accumulated as
// kNumPartialSums partial sums, added together at the end of pass 1, so its rounding differs from a sum in pixel order.
// The pixel loop of pass 1 carries a label for the HLS directives, which no goto uses: hence the pragmas against
// -Wunused-label.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-label"
template <typename T>
int costKernel(const T window[kWindowSize][kWindowSize][2], int row0, int col0, const T event_term[kNumPixels],
               T origin_x, T origin_y, T theta, T tx, T ty, T phi, bool with_jacobian, T residuals[kNumPixels],
               T jacobian[kNumPixels][kNumParams]) {
  // motion direction v and rotation R(theta) = [a0 a1, a2 a3], named as in ErrorRotation::warp
  const T vx = std::cos(phi), vy = std::sin(phi);
  const T a0 = std::cos(theta), a1 = -std::sin(theta);
  const T a2 = -a1, a3 = a0;
  const T ox = origin_x, oy = origin_y;

  // results of pass 1, kept for pass 2: a_i and its derivatives
  T a_pix[kNumPixels];
  T da_pix[kNumPixels][kNumParams];

  // Pass 1: a_i and its derivatives, partial sums of S and P_k
  T S_part[kNumPartialSumsS];             // of a_j^2
  T P_part[kNumParams][kNumPartialSums];  // of a_j * d a_j / d(theta, tx, ty, phi)
  for (int l = 0; l < kNumPartialSumsS; ++l)
    S_part[l] = T(0);
  for (int l = 0; l < kNumPartialSums; ++l)
    for (int k = 0; k < kNumParams; ++k)
      P_part[k][l] = T(0);
  int outside = 0;
  for (int y = 0; y < kPatchSize; ++y) {
  pass1:  // label of the loop for the HLS directives
    for (int x = 0; x < kPatchSize; ++x) {
      const int i = x + kPatchSize * y;

      // q = R(theta) u + t, the same expression as in ErrorRotation::warp
      const T x_p = a0 * T(x) + a1 * T(y) + a0 * ox + a1 * oy + tx;
      const T y_p = a2 * T(x) + a3 * T(y) + a2 * ox + a3 * oy + ty;

      // template gradient g = (Ix, Iy) at q, and its slopes along the rows (y) and the columns (x)
      T g[2], g_y[2], g_x[2];
      if (!bicubic(window, row0, col0, y_p, x_p, g, g_y, g_x))
        ++outside;

      const T a = g[0] * vx + g[1] * vy;
      a_pix[i] = a;
      // pixel i adds to partial sum i mod 16, which pixel i + 16 adds to next. S_part stays a memory in HLS, with the
      // directive dependence (inter, RAW, distance 16) on S_part, which tells the tool this distance. Not a shift
      // register as for P_part: HLS turns the copies of a shift register of S_part into additions of 0, each as long as
      // the addition that the split avoids. Nor registers: split into registers, S_part no longer exists as a variable,
      // the directive no longer applies, and every register looks read and written at every pixel (distance 1).
      S_part[i & (kNumPartialSumsS - 1)] += a * a;
      if (!with_jacobian)
        continue;

      // how a changes when q moves one pixel right (a_x) or down (a_y)
      const T a_x = g_x[0] * vx + g_x[1] * vy;
      const T a_y = g_y[0] * vx + g_y[1] * vy;
      da_pix[i][0] = -(y_p - ty) * a_x + (x_p - tx) * a_y;  // theta: dq/dtheta = (-(q_y - t_y), q_x - t_x)
      da_pix[i][1] = a_x;                                   // tx
      da_pix[i][2] = a_y;                                   // ty
      da_pix[i][3] = -g[0] * vy + g[1] * vx;                // phi: g . (-sin phi, cos phi)
      for (int k = 0; k < kNumParams; ++k)
        accumulate(P_part[k], a * da_pix[i][k]);
    }
  }
  const T S = T(1e-3) + reduceS(S_part);
  T P[kNumParams];
  for (int k = 0; k < kNumParams; ++k)
    P[k] = reduce(P_part[k]);

  // Pass 2: normalize. r_i = a_i / sqrt(S) + e_i / |e|, J_ik = (da_i/dk - a_i * P_k / S) / sqrt(S)
  const T inv_sqrt_S = T(1.0) / std::sqrt(S);
  T P_by_S[kNumParams];
  for (int k = 0; k < kNumParams; ++k)
    P_by_S[k] = P[k] / S;

  for (int i = 0; i < kNumPixels; ++i) {
    const T a = a_pix[i];
    if (with_jacobian)
      for (int k = 0; k < kNumParams; ++k)
        jacobian[i][k] = (da_pix[i][k] - a * P_by_S[k]) * inv_sqrt_S;
    residuals[i] = a * inv_sqrt_S + event_term[i];
  }
  return outside;
}
#pragma GCC diagnostic pop

}  // namespace kernel
}  // namespace x
