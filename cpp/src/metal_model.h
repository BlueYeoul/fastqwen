#pragma once
#include <memory>
#include <string>

#include "model.h"

namespace fq {

// GPU engine: the same Metal kernels as the Swift engine (metal/kernels.metal), driven from Objective-C++.
// Weights stay in the mmap'd shards and are wrapped as no-copy MTLBuffers (unified memory).
std::unique_ptr<Engine> make_metal_engine(const std::string& dir, const Options& opt);
bool metal_available();

}  // namespace fq
