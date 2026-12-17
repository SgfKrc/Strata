// src/program/segment_open.cpp - P1.1 probe: open one layer range, print what it holds, close it.
//
// Example (the P0 pack and trunk):
//   segment_open_probe --pack D:/qwen4/qlh-strata-p0/pack --native-dense-gguf D:/qwen4/qlh-strata-p0/trunk.gguf \
//       --layers 20:40
#include "strata/program/segment.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void usage() {
    std::fprintf(stderr, "usage: segment_open_probe --pack DIR --native-dense-gguf FILE --layers LB:LE "
                         "[--native-head-gguf FILE] [--ple-gguf FILE] [--device N] [--context N] [--handoff-rows N]\n");
}

int main(int argc, char** argv) {
    strata::program::SegmentOptions o;
    bool have_layers = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--pack") o.pack = next();
        else if (a == "--native-dense-gguf") o.native_dense_gguf = next();
        else if (a == "--native-head-gguf") o.native_head_gguf = next();
        else if (a == "--ple-gguf") o.ple_gguf = next();
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--context") o.max_context = std::atoll(next());
        else if (a == "--handoff-rows") o.handoff_rows = std::atoll(next());
        else if (a == "--layers") {
            const char* v = next();
            char* endp = nullptr;
            o.layer_begin = std::strtoll(v, &endp, 10);
            if (endp == v || *endp != ':') { usage(); return 2; }
            o.layer_end = std::strtoll(endp + 1, &endp, 10);
            if (*endp != '\0') { usage(); return 2; }
            have_layers = true;
        } else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "segment_open_probe: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (o.pack.empty() || o.native_dense_gguf.empty() || !have_layers) { usage(); return 2; }

    strata::program::LayerSegment seg;
    std::string err;
    const bool ok = seg.open(o, err);
    if (!ok) {
        std::printf("{\"event\":\"open\",\"ok\":false,\"error\":\"%s\"}\n", err.c_str());
        seg.close();
        return 1;
    }
    const auto& s = seg.stats();
    std::printf("{\"event\":\"open\",\"ok\":true,\"layer_begin\":%lld,\"layer_end\":%lld,\"weights_bytes\":%llu,"
                "\"dense_bytes\":%llu,\"head_bytes\":%llu,\"session_bytes\":%llu,\"handoff_bytes\":%llu,\"ple_table_bytes\":%llu,"
                "\"device_free_before\":%llu,\"device_free_after_open\":%llu,\"handoff_rows\":%lld,\"handoff_floats_per_row\":%lld}\n",
                (long long) seg.layer_begin(), (long long) seg.layer_end(),
                (unsigned long long) s.weights_bytes, (unsigned long long) s.dense_bytes,
                (unsigned long long) s.head_bytes, (unsigned long long) s.session_bytes,
                (unsigned long long) s.handoff_bytes, (unsigned long long) s.ple_table_bytes,
                (unsigned long long) s.device_free_before,
                (unsigned long long) s.device_free_after_open, (long long) seg.handoff().rows(),
                (long long) seg.handoff().floats_per_row());
    seg.close();
    std::printf("{\"event\":\"close\",\"ok\":%s,\"device_free_after_close\":%llu}\n",
                seg.is_open() ? "false" : "true", (unsigned long long) seg.stats().device_free_after_close);
    return 0;
}
