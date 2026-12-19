// src/program/segment_prefill.cpp - K-Strata P1.2 probe: one range's chunk-major prefill, with the rows of a
// predecessor taken from a host buffer instead of a Prefill object (and handed to the next range the same way).
//
//   segment_prefill_probe --pack DIR --native-dense-gguf FILE --ple-gguf FILE --cut 20 --chunk 4 --n 5
//   (--cut 0 = the whole model in one range; a cut K = [0,K) + [K,40)).
//
// The expert source is FileExpertSource (GGUF shards); the expert cache and host-residency table are null
// (no resident slots).  STRATA_PREFILL_LAYER_MAJOR and STRATA_PREFILL_CPU_SHARE are forced to 0 here.
#include "strata/program/segment.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace core = strata::core;

static void usage() {
    std::fprintf(stderr, "usage: segment_prefill_probe --pack DIR --native-dense-gguf FILE --ple-gguf FILE "
                         "--cut K [--chunk N] [--tokens a,b,c] [--n N] [--dump FILE] [--device N]\n");
}

static unsigned long long fnv1a(const void* data, size_t bytes) {
    const unsigned char* p = (const unsigned char*) data;
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

int main(int argc, char** argv) {
    strata::program::SegmentOptions base;
    int64_t cut = -1;
    int64_t chunk = 512;
    int64_t want_n = 0;
    std::string dump;
    std::vector<int64_t> tokens;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--pack") base.pack = next();
        else if (a == "--native-dense-gguf") base.native_dense_gguf = next();
        else if (a == "--ple-gguf") base.ple_gguf = next();
        else if (a == "--device") base.device = std::atoi(next());
        else if (a == "--chunk") chunk = std::atoll(next());
        else if (a == "--cut") cut = std::atoll(next());
        else if (a == "--n") want_n = std::atoll(next());
        else if (a == "--dump") dump = next();
        else if (a == "--tokens") {
            std::string s = next();
            size_t at = 0;
            while (at <= s.size()) {
                size_t e = s.find(',', at);
                if (e == std::string::npos) e = s.size();
                const std::string one = s.substr(at, e - at);
                if (!one.empty()) tokens.push_back(std::strtoll(one.c_str(), nullptr, 10));
                at = e + 1;
            }
        } else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "segment_prefill_probe: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (base.pack.empty() || base.native_dense_gguf.empty() || base.ple_gguf.empty() || cut < 0 || chunk <= 0) {
        usage();
        return 2;
    }
    if (tokens.empty()) tokens = {785, 2701, 9030, 525, 504};   // the audit's five fixed ids
    const int64_t n = want_n > 0 ? want_n : (int64_t) tokens.size();
    if (n <= 0) { std::fprintf(stderr, "segment_prefill_probe: empty prompt\n"); return 2; }
    std::vector<int64_t> ids((size_t) n);
    for (int64_t i = 0; i < n; ++i) ids[(size_t) i] = tokens[(size_t) (i % (int64_t) tokens.size())];

    // Deterministic, cache-less chunk-major path (the audit's fixed settings).
#if defined(_WIN32)
    _putenv_s("STRATA_PREFILL_LAYER_MAJOR", "0");
    _putenv_s("STRATA_PREFILL_CPU_SHARE", "0");
#else
    setenv("STRATA_PREFILL_LAYER_MAJOR", "0", 1);
    setenv("STRATA_PREFILL_CPU_SHARE", "0", 1);
#endif

    const core::ModelGeometry& g = core::kCompiledGeometry;
    const int64_t D = (int64_t) g.hc * g.n_embd;   // floats per residual row
    std::vector<float> out((size_t) (n * D), 0.0f);

    strata::program::LayerSegment head, tail;
    std::string err;
    base.layer_begin = 0;
    base.layer_end = cut == 0 ? g.n_layers : cut;
    if (!head.open(base, err)) {
        std::printf("{\"event\":\"prefill\",\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
        return 1;
    }
    const bool split = cut != 0;
    if (split) {
        strata::program::SegmentOptions to = base;
        to.layer_begin = cut;
        to.layer_end = -1;
        if (!tail.open(to, err)) { std::printf("tail open: %s\n", err.c_str()); return 1; }
    }
    if (!head.open_experts(err)) { std::printf("experts: %s\n", err.c_str()); return 1; }
    strata::core::FileExpertSource* src = head.experts();

    strata::prefill::Prefill first, second;
    if (split) {
        second.set_stage(cut, -1, nullptr);
        // The callback hands the host rows of one chunk to the tail: no Prefill object points at another.
        first.set_external_handoff([&](const float* rows, int64_t count, int64_t pos0, std::string& e) {
            second.set_external_rows(rows);
            return second.run(ids.data() + pos0, count, pos0, e);
        });
    }
    first.set_stage(0, cut == 0 ? -1 : cut, nullptr);
    auto init_pf = [&](strata::prefill::Prefill& p, strata::program::LayerSegment& s) {
        return p.init(s.weights(), s.geometry(), s.session(), src, nullptr, nullptr, chunk, s.stream(), err);
    };
    if (!init_pf(first, head) || (split && !init_pf(second, tail))) {
        std::printf("prefill init: %s\n", err.c_str());
        return 1;
    }
    strata::prefill::Prefill& last = split ? second : first;
    last.on_chunk = [&](const float* R, int64_t T, int64_t pos0, std::string& e) {
        if (pos0 < 0 || T <= 0 || pos0 + T > n) { e = "on_chunk: position out of range"; return false; }
        if (cudaMemcpy(out.data() + pos0 * D, R, (size_t) (T * D) * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            e = "on_chunk: copy failed";
            return false;
        }
        return true;
    };

    if (!first.run(ids.data(), n, 0, err)) {
        std::printf("prefill run: %s\n", err.c_str());
        return 1;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("prefill sync failed\n"); return 1; }

    if (!dump.empty()) {
        std::FILE* f = std::fopen(dump.c_str(), "wb");
        if (f == nullptr || std::fwrite(out.data(), sizeof(float), out.size(), f) != out.size()) {
            std::printf("cannot write %s\n", dump.c_str());
            if (f) std::fclose(f);
            return 1;
        }
        std::fclose(f);
    }
    std::printf("{\"event\":\"prefill\",\"ok\":true,\"cut\":%lld,\"chunk\":%lld,\"n\":%lld,\"hlen\":%llu}\n",
                (long long) cut, (long long) chunk, (long long) n,
                (unsigned long long) fnv1a(out.data(), out.size() * sizeof(float)));
    std::fflush(stdout);
    return 0;
}
