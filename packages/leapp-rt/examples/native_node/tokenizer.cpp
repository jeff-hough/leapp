// SPDX-License-Identifier: Apache-2.0
#include "publish.h"
#include <filesystem>
#include <fstream>
#include <iterator>

#include "tokenizer_ffi.h"
using namespace poc;
class TextNode final : public BackendPlugin {
public:
  TextNode(std::string config, bool special)
      : config_(std::move(config)), special_(special) {}
  Status new_session(std::unique_ptr<BackendPlugin> *peer) const override {
    *peer = std::make_unique<TextNode>(*this);
    return {};
  }
  Status run_dynamic(std::span<const BorrowedTensor> in,
                     std::span<const OutputBinding> out, Transfers &transfers,
                     DynamicOutputs *result) override {
    if (in.size() != 2 || in[0].dtype() != DataType::kUint8 ||
        in[1].dtype() != DataType::kInt64 ||
        in[0].descriptor().device.device_type != kDLCPU ||
        in[1].descriptor().device.device_type != kDLCPU ||
        in[0].shape().size() != 2 || in[1].shape().size() != 1 ||
        in[0].shape()[0] < 1 || in[0].shape()[0] != in[1].shape()[0])
      return {ErrorCode::kInvalidArgument, "encode",
              "expected UTF-8 bytes [batch,width] and lengths [batch]"};
    std::unique_ptr<TokenBatch, decltype(&leapp_token_batch_destroy)> batch(
        leapp_tokenize_config(reinterpret_cast<const uint8_t *>(config_.data()),
                              config_.size(),
                              static_cast<const uint8_t *>(in[0].data()),
                              static_cast<const int64_t *>(in[1].data()),
                              in[0].shape()[0], in[0].shape()[1], special_),
        leapp_token_batch_destroy);
    if (!batch)
      return {ErrorCode::kInvalidArgument, "encode", leapp_text_error()};
    int64_t shape[]{batch->rows, batch->width};
    for (int i = 0; i < 3; ++i) {
      DLTensor tensor{
          const_cast<int64_t *>(batch->data + i * shape[0] * shape[1]),
          {kDLCPU, 0},
          2,
          {kDLInt, 64, 1},
          shape,
          nullptr,
          0};
      auto status = publish(i, tensor, out, transfers, result);
      if (!status.ok())
        return status;
    }
    return {};
  }

private:
  std::string config_;
  bool special_;
};
Status load(const LoadContext &ctx, std::unique_ptr<BackendPlugin> *node) {
  auto dir = std::filesystem::path(ctx.model_path).parent_path() / "config";
  std::ifstream json(dir / "tokenizer.json"), options(dir / "special.txt");
  bool special = false;
  if (ctx.device != -1 || ctx.outputs.size() != 3 || !json ||
      !(options >> special))
    return {ErrorCode::kInvalidArgument, "load",
            "expected CPU tokenizer with configuration and three outputs"};
  *node = std::make_unique<TextNode>(
      std::string(std::istreambuf_iterator<char>(json), {}), special);
  return {};
}
LEAPP_NATIVE_BACKEND(node, load)
