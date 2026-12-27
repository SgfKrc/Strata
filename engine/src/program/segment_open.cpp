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

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
static unsigned long long probe_working_set() {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return 0;
    return (unsigned long long) pmc.WorkingSetSize;
}
#else
static unsigned long long probe_working_set() { return 0; }
#endif

static std::string json_escape(const std::string& s) {
    std::string out;
    for (const unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c); out += b; }
            else out += (char) c;
        }
    }
    return out;
}

static void usage() {
    std::fprintf(stderr, "usage: segment_open_probe --pack DIR --native-dense-gguf FILE --layers LB:LE "
                         "[--native-head-gguf FILE] [--ple-gguf FILE] [--device N] [--context N] [--handoff-rows N] "
                         "[--cycles N] [--fail-first | --fail-session-first]\n");
}

int main(int argc, char** argv) {
    strata::program::SegmentOptions o;
    bool have_layers = false;
    int cycles = 1;
    bool fail_first = false, fail_session = false;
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
        else if (a == "--cycles") cycles = std::atoi(next());
        else if (a == "--fail-first") fail_first = true;
        else if (a == "--fail-session-first") fail_session = true;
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
    if (o.pack.empty() || o.native_dense_gguf.empty() || !have_layers || (fail_session && fail_first) || cycles < 1) {
        usage(); return 2;
    }

    strata::program::LayerSegment seg;
    std::string err;
    if (fail_first || fail_session) {
        strata::program::SegmentOptions bad = o;
        if (fail_session) bad.session_budget_bytes = 0;
        else bad.ple_gguf = "missing-table.gguf";
        std::string ferr;
        const bool ok = seg.open(bad, ferr);
        std::printf("{\"event\":\"fail_first\",\"ok\":%s,\"error\":\"%s\",\"working_set_bytes\":%llu}\n",
                    ok ? "true" : "false", json_escape(ferr).c_str(), probe_working_set());
        if (ok || seg.is_open() || seg.handoff().valid() || seg.stats().session_bytes ||
            (fail_session && !ferr.ends_with("does not fit the session budget"))) return 1;
    }
    for (int cycle = 1; cycle <= cycles; ++cycle) {
    err.clear();
    const bool ok = seg.open(o, err);
    if (!ok) {
        std::printf("{\"event\":\"open\",\"ok\":false,\"cycle\":%d,\"error\":\"%s\"}\n", cycle, json_escape(err).c_str());
        seg.close();
        return 1;
    }
    const auto& s = seg.stats();
    std::printf("{\"event\":\"open\",\"ok\":true,\"cycle\":%d,\"layer_begin\":%lld,\"layer_end\":%lld,\"weights_bytes\":%llu,"
                "\"dense_bytes\":%llu,\"head_bytes\":%llu,\"session_bytes\":%llu,\"handoff_bytes\":%llu,\"ple_table_bytes\":%llu,"
                "\"embed_bytes\":%llu,\"embed_in_vram\":%s,\"ple_workspace_bytes\":%llu,\"host_pinned_bytes\":%llu,"
                "\"device_free_before\":%llu,\"device_free_after_open\":%llu,\"handoff_rows\":%lld,\"handoff_floats_per_row\":%lld}\n",
                cycle, (long long) seg.layer_begin(), (long long) seg.layer_end(),
                (unsigned long long) s.weights_bytes, (unsigned long long) s.dense_bytes,
                (unsigned long long) s.head_bytes, (unsigned long long) s.session_bytes,
                (unsigned long long) s.handoff_bytes, (unsigned long long) s.ple_table_bytes,
                (unsigned long long) s.embed_bytes, s.embed_in_vram ? "true" : "false",
                (unsigned long long) s.ple_workspace_bytes, (unsigned long long) s.host_pinned_bytes,
                (unsigned long long) s.device_free_before,
                (unsigned long long) s.device_free_after_open, (long long) seg.handoff().rows(),
                (long long) seg.handoff().floats_per_row());
    seg.close();
    std::printf("{\"event\":\"close\",\"ok\":%s,\"cycle\":%d,\"device_free_after_close\":%llu,\"working_set_bytes\":%llu}\n",
                seg.is_open() ? "false" : "true", cycle, (unsigned long long) seg.stats().device_free_after_close,
                probe_working_set());
    }
    return 0;
}
