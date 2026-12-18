// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "leapp/native/backend_plugin.h"
#include <cmath>

namespace lrt::native {
// POC transport over v1: hosts append a float64[3] port to tick-aware nodes.
struct TickContext {
  double time, dt;
};
inline bool has_tick_port(const LoadContext &ctx) {
  return ctx.device == -1 && !ctx.inputs.empty() &&
         ctx.inputs.back().name == "leapp_tick" &&
         ctx.inputs.back().dtype == DataType::kFloat64 &&
         ctx.inputs.back().shape == std::vector<int64_t>{3};
}

class TickedNode : public BackendPlugin {
public:
  virtual Status reset(TickContext, std::span<const BorrowedTensor>) {
    return {};
  }
  virtual Status step(TickContext, std::span<const BorrowedTensor>,
                      std::span<const OutputBinding>, Transfers &,
                      DynamicOutputs *) = 0;

  Status run_dynamic(std::span<const BorrowedTensor> inputs,
                     std::span<const OutputBinding> outputs,
                     Transfers &transfers, DynamicOutputs *result) final {
    const auto *fields = static_cast<const double *>(inputs.back().data());
    TickContext tick{fields[0], fields[1]};
    if (!std::isfinite(tick.time) || !std::isfinite(tick.dt) || tick.dt < 0 ||
        (fields[2] != 0 && fields[2] != 1))
      return {ErrorCode::kInvalidArgument, "tick",
              "invalid clock or reset flag"};
    auto data = inputs.first(inputs.size() - 1);
    if (fields[2]) {
      auto status = reset(tick, data);
      if (!status.ok())
        return status;
    }
    return step(tick, data, outputs, transfers, result);
  }
};
} // namespace lrt::native
