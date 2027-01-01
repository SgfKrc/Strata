// include/strata/program/req_trace.hpp - K-Strata P1.1: per-request and per-window diagnostic trace.
//
// Opt-in with STRATA_REQ_TRACE=<path> (append; "1" = stderr), read through RuntimeConfig.  One JSON line per
// record: trace_open, req_begin, decode_begin, window, req_end.  Every record carries the run id, pid and a
// wall-clock t_ms, so several processes that share one file stay distinguishable.  A counter is a delta since
// the request's previous sample; req_end reports both the whole-request and the decode-only OS deltas.  When
// the variable is unset nothing is opened and no OS sample is taken.
//
// One explicit ReqTrace object belongs to the serving driver (not a process singleton) and is used by one
// request at a time: request_start opens the request, decode_start starts the decode baseline, window emits
// one record per decode window and request_end closes it.  The wait/pool/host/commit/hits/misses/pcie
// arguments of decode_start are ONLY the baselines the first window subtracts (decode_begin does not output
// them); they assume a single active request per object, as the serve loop has.  OS counters are sampled only
// when tracing is enabled and a record is actually about to be written.
//
// The OS counters are process-wide, not per thread: page_faults is PageFaultCount on Windows (soft AND hard
// faults) or the major-fault field on Linux; read_bytes is the process's read transfer (cached and device).
// They are a same-process clue, not a disk or a per-layer measurement.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "strata/program/runtime_config.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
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
    if (std::FILE* f = std::fopen("/proc/self/statm", "r")) {
        unsigned long long pages = 0;
        if (std::fscanf(f, "%llu", &pages) == 1) s.rss_bytes = pages * (unsigned long long) sysconf(_SC_PAGESIZE);
        std::fclose(f);
    }
#endif
    return s;
}

class ReqTrace {
public:
    ReqTrace() = default;
    ~ReqTrace() {
        if (own_file_ && f_ != nullptr) std::fclose(f_);
        f_ = nullptr;
    }
    ReqTrace(const ReqTrace&) = delete;
    ReqTrace& operator=(const ReqTrace&) = delete;

    bool on() {
        if (!init_) {
            init_ = true;
            const char* p = RuntimeConfig::value("STRATA_REQ_TRACE");
            if (p != nullptr && p[0] != '\0') {
                f_ = std::strcmp(p, "1") == 0 ? stderr : std::fopen(p, "a");
                if (f_ == nullptr) std::fprintf(stderr, "strata: STRATA_REQ_TRACE: cannot open %s\n", p);
                else own_file_ = f_ != stderr;
            }
            if (f_ != nullptr) {
                pid_ = (long long) current_pid();
                run_ = std::to_string(now_ms()) + "-" + std::to_string(pid_);
                std::fprintf(f_, "{\"event\":\"trace_open\",\"run\":\"%s\",\"pid\":%lld}\n", run_.c_str(), pid_);
                std::fflush(f_);
            }
        }
        return f_ != nullptr;
    }

    /// Called where the request starts, before its prompt is read.
    void request_start(int64_t prompt_tokens, int64_t max_new) {
        if (!on()) return;
        ++req_;
        win_ = 0;
        prompt_tokens_ = prompt_tokens;
        first_pos_ = -1;
        os_begin_ = os_trace_sample();
        os_dec_ = os_begin_;
        os_prev_ = os_begin_;
        started_ = true;
        std::fprintf(f_, "{\"event\":\"req_begin\",\"run\":\"%s\",\"pid\":%lld,\"t_ms\":%lld,\"req\":%lld,"
                     "\"prompt_tokens\":%lld,\"max_new\":%lld}\n",
                     run_.c_str(), pid_, now_ms(), (long long) req_, (long long) prompt_tokens, (long long) max_new);
        std::fflush(f_);
    }

    /// Called after the prompt (and any prompt tail window) is done, at the start of the decode loop: `first_pos`
    /// is the next position the verifier will read (n - 1 when the last prompt token is verified itself).
    void decode_start(int64_t first_pos, double prompt_ms, double wait, double pool, double host, double commit,
                      int64_t hits, int64_t misses, int64_t pcie) {
        if (f_ == nullptr || !started_) return;
        first_pos_ = first_pos;
        os_dec_ = os_trace_sample();
        os_prev_ = os_dec_;
        wait_ = wait; pool_ = pool; host_ = host; commit_ = commit;
        hits_ = hits; misses_ = misses; pcie_ = pcie;
        std::fprintf(f_, "{\"event\":\"decode_begin\",\"run\":\"%s\",\"pid\":%lld,\"t_ms\":%lld,\"req\":%lld,"
                     "\"first_pos\":%lld,\"prompt_ms\":%.3f}\n",
                     run_.c_str(), pid_, now_ms(), (long long) req_, (long long) first_pos, prompt_ms);
        std::fflush(f_);
    }

    void window(int64_t T, int64_t pos, double round_ms, double run_ms, double post_ms, double draft_ms,
                double wait, double pool, double host, double commit,
                int64_t hits, int64_t misses, int64_t pcie) {
        if (f_ == nullptr || !started_) return;
        ++win_;
        const OsTraceSample now = os_trace_sample();
        std::fprintf(f_,
            "{\"event\":\"window\",\"run\":\"%s\",\"pid\":%lld,\"t_ms\":%lld,\"req\":%lld,\"seq\":%lld,"
            "\"T\":%lld,\"pos\":%lld,\"round_ms\":%.3f,\"run_ms\":%.3f,\"post_ms\":%.3f,\"draft_ms\":%.3f,"
            "\"ver_wait_ms\":%.3f,\"ver_pool_ms\":%.3f,\"ver_host_ms\":%.3f,\"ver_commit_ms\":%.3f,"
            "\"cache_hits\":%lld,\"multi_misses\":%lld,\"pcie_experts\":%lld,\"page_faults\":%llu,"
            "\"io_read_bytes\":%llu,\"rss_bytes\":%llu}\n",
            run_.c_str(), pid_, now_ms(), (long long) req_, (long long) win_, (long long) T, (long long) pos,
            round_ms, run_ms, post_ms, draft_ms,
            wait - wait_, pool - pool_, host - host_, commit - commit_,
            (long long) (hits - hits_), (long long) (misses - misses_), (long long) (pcie - pcie_),
            (unsigned long long) (now.page_faults - os_prev_.page_faults),
            (unsigned long long) (now.read_bytes - os_prev_.read_bytes), (unsigned long long) now.rss_bytes);
        wait_ = wait; pool_ = pool; host_ = host; commit_ = commit;
        hits_ = hits; misses_ = misses; pcie_ = pcie;
        os_prev_ = now;
        std::fflush(f_);
    }

    void request_end(int64_t generated, int64_t windows, double prompt_ms, double decode_ms, const char* finish,
                     int64_t experts_streamed, int64_t file_reads, double file_mb, int64_t req_hits, int64_t offload) {
        if (f_ == nullptr || !started_) return;
        const OsTraceSample now = os_trace_sample();
        std::fprintf(f_,
            "{\"event\":\"req_end\",\"run\":\"%s\",\"pid\":%lld,\"t_ms\":%lld,\"req\":%lld,"
            "\"prompt_tokens\":%lld,\"first_pos\":%lld,\"generated\":%lld,\"windows\":%lld,"
            "\"prompt_ms\":%.3f,\"decode_ms\":%.3f,\"finish\":\"%s\",\"experts_streamed\":%lld,"
            "\"file_reads\":%lld,\"file_mb\":%.3f,\"req_hits\":%lld,\"offload\":%lld,"
            "\"page_faults_total\":%llu,\"page_faults_decode\":%llu,\"io_read_bytes_total\":%llu,"
            "\"io_read_bytes_decode\":%llu,\"rss_bytes\":%llu}\n",
            run_.c_str(), pid_, now_ms(), (long long) req_,
            (long long) prompt_tokens_, (long long) first_pos_, (long long) generated, (long long) windows,
            prompt_ms, decode_ms, finish, (long long) experts_streamed, (long long) file_reads, file_mb,
            (long long) req_hits, (long long) offload,
            (unsigned long long) (now.page_faults - os_begin_.page_faults),
            (unsigned long long) (now.page_faults - os_dec_.page_faults),
            (unsigned long long) (now.read_bytes - os_begin_.read_bytes),
            (unsigned long long) (now.read_bytes - os_dec_.read_bytes), (unsigned long long) now.rss_bytes);
        std::fflush(f_);
        started_ = false;
    }

private:
    static long long now_ms() {
        return (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    static long current_pid() {
#if defined(_WIN32)
        return (long) GetCurrentProcessId();
#else
        return (long) getpid();
#endif
    }
    std::FILE* f_ = nullptr;
    bool own_file_ = false;
    bool init_ = false;
    bool started_ = false;
    int64_t req_ = 0;
    int64_t win_ = 0;
    long long pid_ = 0;
    std::string run_;
    int64_t prompt_tokens_ = 0;
    int64_t first_pos_ = -1;
    double wait_ = 0, pool_ = 0, host_ = 0, commit_ = 0;
    int64_t hits_ = 0, misses_ = 0, pcie_ = 0;
    OsTraceSample os_begin_, os_dec_, os_prev_;
};

}  // namespace strata::program
