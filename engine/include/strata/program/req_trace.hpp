// include/strata/program/req_trace.hpp - K-Strata P1.1: per-request and per-window diagnostic trace.
//
// Opt-in with STRATA_REQ_TRACE=<path> (append; "1" = stderr).  One JSON line per record: req_begin,
// window, req_end.  A counter is a delta since the request's previous record (for req_end: since the last
// window).  When the variable is unset nothing is opened and no sample is taken.
//
// The OS counters are process-wide, not per thread: page_faults is PageFaultCount on Windows (soft AND hard
// faults) or the major-fault field on Linux; read_bytes is the process's read transfer (cached and device).
// They are therefore a same-process clue, not a disk or a per-layer measurement.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX 1   // windows.h's min/max macros break the std:: headers included after this one
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace strata::program {

struct OsTraceSample {
    uint64_t page_faults = 0;
    uint64_t read_bytes = 0;
    uint64_t write_bytes = 0;
    uint64_t rss_bytes = 0;
};

inline OsTraceSample os_trace_sample() {
    OsTraceSample s;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        s.page_faults = pmc.PageFaultCount;
        s.rss_bytes = pmc.WorkingSetSize;
    }
    IO_COUNTERS io{};
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) {
        s.read_bytes = io.ReadTransferCount;
        s.write_bytes = io.WriteTransferCount;
    }
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        if (const char* p = std::strrchr(buf, ')')) {
            unsigned long long minflt = 0, cminflt = 0, majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %llu %llu %llu", &minflt, &cminflt, &majflt) == 3)
                s.page_faults = majflt;
        }
    }
    if (std::FILE* f = std::fopen("/proc/self/io", "r")) {
        char key[64];
        unsigned long long v;
        while (std::fscanf(f, "%63[^:]: %llu\n", key, &v) == 2) {
            if (std::strcmp(key, "read_bytes") == 0) s.read_bytes = v;
            else if (std::strcmp(key, "write_bytes") == 0) s.write_bytes = v;
        }
        std::fclose(f);
    }
#endif
    return s;
}

class ReqTrace {
public:
    static ReqTrace& get() {
        static ReqTrace t;
        return t;
    }

    bool on() {
        if (!init_) {
            init_ = true;
            const char* p = std::getenv("STRATA_REQ_TRACE");
            if (p != nullptr && p[0] != '\0') {
                f_ = std::strcmp(p, "1") == 0 ? stderr : std::fopen(p, "a");
                if (f_ == nullptr) std::fprintf(stderr, "strata: STRATA_REQ_TRACE: cannot open %s\n", p);
            }
        }
        return f_ != nullptr;
    }

    void request_start(int64_t prompt, int64_t max_new, double wait, double pool, double host, double commit,
                       int64_t hits, int64_t misses, int64_t pcie) {
        if (!on()) return;
        ++req_;
        win_ = 0;
        wait_ = wait; pool_ = pool; host_ = host; commit_ = commit;
        hits_ = hits; misses_ = misses; pcie_ = pcie;
        os_ = os_trace_sample();
        started_ = true;
        std::fprintf(f_, "{\"event\":\"req_begin\",\"req\":%lld,\"prompt\":%lld,\"max_new\":%lld}\n",
                     (long long) req_, (long long) prompt, (long long) max_new);
        std::fflush(f_);
    }

    void window(int64_t T, int64_t pos, double run_ms, double post_ms, double draft_ms,
                double wait, double pool, double host, double commit,
                int64_t hits, int64_t misses, int64_t pcie) {
        if (f_ == nullptr || !started_) return;
        ++win_;
        const OsTraceSample now = os_trace_sample();
        std::fprintf(f_,
            "{\"event\":\"window\",\"req\":%lld,\"seq\":%lld,\"T\":%lld,\"pos\":%lld,\"wall_ms\":%.3f,"
            "\"post_ms\":%.3f,\"draft_ms\":%.3f,\"ver_wait_ms\":%.3f,\"ver_pool_ms\":%.3f,\"ver_host_ms\":%.3f,"
            "\"ver_commit_ms\":%.3f,\"cache_hits\":%lld,\"multi_misses\":%lld,\"pcie_experts\":%lld,"
            "\"page_faults\":%llu,\"io_read_bytes\":%llu,\"rss_bytes\":%llu}\n",
            (long long) req_, (long long) win_, (long long) T, (long long) pos, run_ms, post_ms, draft_ms,
            wait - wait_, pool - pool_, host - host_, commit - commit_,
            (long long) (hits - hits_), (long long) (misses - misses_), (long long) (pcie - pcie_),
            (unsigned long long) (now.page_faults - os_.page_faults),
            (unsigned long long) (now.read_bytes - os_.read_bytes), (unsigned long long) now.rss_bytes);
        wait_ = wait; pool_ = pool; host_ = host; commit_ = commit;
        hits_ = hits; misses_ = misses; pcie_ = pcie;
        os_ = now;
        std::fflush(f_);
    }

    void request_end(int64_t generated, int64_t windows, double prompt_ms, double decode_ms, const char* finish,
                     int64_t experts_streamed, int64_t file_reads, double file_mb, int64_t req_hits, int64_t offload) {
        if (f_ == nullptr || !started_) return;
        const OsTraceSample now = os_trace_sample();
        std::fprintf(f_,
            "{\"event\":\"req_end\",\"req\":%lld,\"generated\":%lld,\"windows\":%lld,\"prompt_ms\":%.3f,"
            "\"decode_ms\":%.3f,\"finish\":\"%s\",\"experts_streamed\":%lld,\"file_reads\":%lld,"
            "\"file_mb\":%.3f,\"req_hits\":%lld,\"offload\":%lld,\"page_faults\":%llu,\"io_read_bytes\":%llu,"
            "\"rss_bytes\":%llu}\n",
            (long long) req_, (long long) generated, (long long) windows, prompt_ms, decode_ms,
            finish, (long long) experts_streamed, (long long) file_reads, file_mb,
            (long long) req_hits, (long long) offload,
            (unsigned long long) (now.page_faults - os_.page_faults),
            (unsigned long long) (now.read_bytes - os_.read_bytes), (unsigned long long) now.rss_bytes);
        std::fflush(f_);
        started_ = false;
    }

private:
    std::FILE* f_ = nullptr;
    bool init_ = false;
    bool started_ = false;
    int64_t req_ = 0;
    int64_t win_ = 0;
    double wait_ = 0, pool_ = 0, host_ = 0, commit_ = 0;
    int64_t hits_ = 0, misses_ = 0, pcie_ = 0;
    OsTraceSample os_;
};

}  // namespace strata::program
