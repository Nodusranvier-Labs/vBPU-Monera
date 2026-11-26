#pragma once

// Fallback macro jika traits.hpp belum di-include
#ifndef VBPU_HD
  #if defined(__CUDACC__)
    #define VBPU_HD __host__ __device__
  #else
    #define VBPU_HD
  #endif
#endif

#ifndef VBPU_INLINE
  #define VBPU_INLINE inline
#endif

namespace vbpu::units::snce {

// Amplop switching C^2 (Quintic) pada zona [r_on, r_c]:
//   u = (r - r_on) * inv_dr,  dengan inv_dr = 1 / (r_c - r_on)
//   S(u)     = 1 - u^3 * (10 - 15*u + 6*u^2)
//   dS/dr    = -30 * u^2 * (1 - u)^2 * inv_dr
template <typename Real>
VBPU_HD VBPU_INLINE void quintic_switch(
    Real r, Real r_on, Real inv_dr, Real& s, Real& ds_dr) {
  if (r <= r_on) {
    s = Real(1);
    ds_dr = Real(0);
    return;
  }

  const Real u = (r - r_on) * inv_dr;
  if (u >= Real(1)) {
    s = Real(0);
    ds_dr = Real(0);
    return;
  }

  const Real u2 = u * u;
  const Real u3 = u2 * u;
  const Real one_minus_u = Real(1) - u;

  s = Real(1) - u3 * (Real(10) - Real(15) * u + Real(6) * u2);
  ds_dr = Real(-30) * u2 * one_minus_u * one_minus_u * inv_dr;
}

// Kernel lunak mirip Gaussian dengan dukungan kompak (C^3, nol eksak di r_c):
//   g(r)  = (1 - r^2 / r_c^2)^4
//   coeff = (1/r) * dg/dr = -8 * inv_rc2 * w^3
// Bebas sqrt() dan exp(); cocok untuk pipa Bio-ALU & HLS.
template <typename Real>
VBPU_HD VBPU_INLINE void gauss_compact4(
    Real r2, Real inv_rc2, Real& g, Real& coeff) {
  Real w = Real(1) - r2 * inv_rc2;
  w = (w < Real(0)) ? Real(0) : w;

  const Real w2 = w * w;
  const Real w3 = w2 * w;
  g = w2 * w2;
  coeff = Real(-8) * inv_rc2 * w3;
}

}  // namespace vbpu::units::snce
