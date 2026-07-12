#pragma once

#include "field/curves/curve_config.cuh"

namespace msm {

using scalar_t    = libff::scalar_t;
using point_t     = libff::projective_t;
using affine_t    = libff::affine_t;
using field_t     = libff::point_field_t;

static constexpr int WINDOW_SIZE = 16;
static constexpr int NUM_WINDOWS = (scalar_t::NBITS + WINDOW_SIZE - 1) / WINDOW_SIZE;

} // namespace msm
