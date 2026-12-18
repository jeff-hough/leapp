// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "leapp/native/export.h"
#include <algorithm>
#include <cstring>

namespace poc {
using namespace lrt;
using namespace lrt::native;

// Handle both runtime-allocated results and caller-supplied fixed output
// storage.
inline Status publish(size_t index, DLTensor tensor,
                      std::span<const OutputBinding> bindings,
                      Transfers &transfers, DynamicOutputs *result) {
  BorrowedTensor source(tensor);
  auto it =
      std::find_if(bindings.begin(), bindings.end(),
                   [index](const auto &b) { return b.position == index; });
  if (it != bindings.end()) {
    const auto &dst = it->tensor;
    if (dst.descriptor().device.device_type != kDLCPU ||
        dst.dtype() != source.dtype() ||
        !std::ranges::equal(dst.shape(), source.shape()))
      return {ErrorCode::kInvalidArgument, "step", "incompatible destination"};
    std::memcpy(dst.data(), source.data(), source.bytes());
    result->emplace_back(std::nullopt);
    return {};
  }
  OwnedTensor owned;
  auto status = transfers.copy(source, &owned);
  if (status.ok())
    result->emplace_back(std::move(owned));
  return status;
}
} // namespace poc
