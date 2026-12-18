// SPDX-License-Identifier: Apache-2.0
#include <leapp/runtime.h>
#include <onnxruntime_c_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
void check(lrt::Status s) {
  if (!s.ok()) throw std::runtime_error(s.phase() + ": " + s.message());
}

struct Buffers {
  int64_t length;
  std::array<int64_t, 2> byte_shape, token_shape;
  int64_t one = 1;
  std::string text;
  std::array<std::vector<int64_t>, 3> result;
  std::array<DLTensor, 5> tensor;
  std::array<lrt::NamedTensor, 2> inputs;
  std::array<lrt::NamedTensor, 3> outputs;
  explicit Buffers(int n) {
    for (int i = 0; i < n; ++i) {
      if (i) text += ' ';
      text += i % 2 ? "world" : "hello";
    }
    length = static_cast<int64_t>(text.size());
    byte_shape = {1, length};
    token_shape = {1, n};
    tensor[0] = {text.data(), {kDLCPU,0}, 2, {kDLUInt,8,1}, byte_shape.data(), nullptr, 0};
    tensor[1] = {&length, {kDLCPU,0}, 1, {kDLInt,64,1}, &one, nullptr, 0};
    inputs = {{{"text/data", &tensor[0]}, {"text/lengths", &tensor[1]}}};
    constexpr const char* names[]{"text/ids","text/mask","text/types"};
    for (size_t i = 0; i < 3; ++i) {
      result[i].resize(n);
      tensor[2+i] = {result[i].data(), {kDLCPU,0}, 2, {kDLInt,64,1}, token_shape.data(), nullptr, 0};
      outputs[i] = {names[i], &tensor[i+2]};
    }
  }
  void verify() const {
    for (size_t i=0; i<result[0].size(); ++i)
      if (result[0][i] != 1 + int(i%2) || result[1][i] != 1 || result[2][i] != 0)
        throw std::runtime_error("wrong tokenizer output");
  }
};

struct DirectOrt {
  const OrtApi* api;
  OrtEnv* env{};
  OrtSessionOptions* opts{};
  OrtSession* session{};
  OrtMemoryInfo* mem{};
  OrtValue* values[5]{};
  const OrtValue* inputs[2]{};
  const char* input_names[2]{"data","lengths"};
  const char* output_names[3]{"ids","mask","types"};
  void check(OrtStatus* s) {
    if (!s) return;
    std::string message = api->GetErrorMessage(s);
    api->ReleaseStatus(s);
    throw std::runtime_error(message);
  }
  DirectOrt(const fs::path& model, const char* kernel, Buffers& b) {
    void* lib = dlopen(std::getenv("ORT_DYLIB_PATH"), RTLD_NOW|RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    auto base = reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(lib,"OrtGetApiBase"));
    if (!base) throw std::runtime_error(dlerror());
    api = base()->GetApi(ORT_API_VERSION);
    check(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING,"bench",&env));
    check(api->CreateSessionOptions(&opts));
    check(api->SetIntraOpNumThreads(opts,1));
    check(api->SetInterOpNumThreads(opts,1));
    check(api->RegisterCustomOpsLibrary_V2(opts,kernel));
    check(api->CreateSession(env,model.c_str(),opts,&session));
    check(api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mem));
    for (int i=0; i<5; ++i) {
      const auto& t = b.tensor[i];
      auto bytes = i == 0 ? b.text.size() : (i == 1 ? 1 : b.token_shape[1])*sizeof(int64_t);
      check(api->CreateTensorWithDataAsOrtValue(mem,t.data,bytes,t.shape,t.ndim,
            i == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,&values[i]));
    }
    inputs[0]=values[0]; inputs[1]=values[1];
  }
  void run() { check(api->Run(session,nullptr,input_names,inputs,2,output_names,3,values+2)); }
  ~DirectOrt() {
    for(auto v:values) api->ReleaseValue(v);
    api->ReleaseMemoryInfo(mem); api->ReleaseSession(session);
    api->ReleaseSessionOptions(opts); api->ReleaseEnv(env);
  }
};

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: latency BUNDLE_DIR TOKENIZER_DSO");
  fs::path dir=argv[1];
  for (int tokens : {2,32,256}) {
    Buffers b(tokens);
    DirectOrt direct(dir/"text.onnx",argv[2],b);
    lrt::Session sessions[2];
    for(int i=0;i<2;++i) {
      lrt::Bundle bundle;
      check(lrt::Bundle::Open(dir/(i ? "native_plugin.yaml" : "onnx.yaml"),&bundle));
      lrt::SessionOptions options;
      if (!i) options.options["ort.intra_threads"]="1";
      check(lrt::Session::Open(bundle,options,&sessions[i]));
    }
    lrt::RunResult result;
    std::array<std::function<void()>,3> run{
      [&]{direct.run();}, [&]{check(sessions[0].Run(b.inputs,&result,b.outputs));},
      [&]{check(sessions[1].Run(b.inputs,&result,b.outputs));}};
    for(auto& call:run) {
      for(auto& output:b.result) std::fill(output.begin(),output.end(),-1);
      call(); b.verify();
      for(int warm=0;warm<200;++warm) call();
    }
    const int iterations=tokens==256 ? 150 : 1000;
    for(int round=0;round<18;++round) {
      for(int k=0;k<3;++k) {
        const int path=(round+k)%3;
        const auto start=Clock::now();
        for(int i=0;i<iterations;++i) run[path]();
        const auto stop=Clock::now();
        b.verify();
        std::cout<<tokens<<','<<round<<','<<path<<','
                 <<std::chrono::duration<double,std::micro>(stop-start).count()/iterations<<'\n';
      }
    }
  }
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
