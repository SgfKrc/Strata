#pragma once

#include "segment_probe.hpp"
#include "strata/program/segment_window.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "../quant/internal.hpp"

#include <array>
#include <cstdio>
#include <memory>
#include <numeric>

namespace strata::program::parity {

struct ExpertParity {
    enum class Subset { None, Only, Without };
    static constexpr auto dim = core::kCompiledGeometry.n_embd;
    static constexpr auto routes = core::kCompiledGeometry.n_expert_used;
    using Row = std::array<float, dim>;
    struct Frame {
        Row input, shared, output;
        std::array<int32_t, routes> ids;
        std::array<float, routes> weights;
        std::array<Row, routes> parts;
        std::array<block_q8_1, dim / QK8_1> quantized;

        bool valid(int64_t experts) const {
            auto finite = [](const auto& row) {
                return std::all_of(row.begin(), row.end(), [](float value) { return std::isfinite(value); });
            };
            for (auto item = ids.begin(); item != ids.end(); ++item)
                if (*item < 0 || *item >= experts || std::find(ids.begin(), item, *item) != item) return false;
            return finite(input) && finite(shared) && finite(output) && finite(weights) &&
                   std::all_of(parts.begin(), parts.end(), finite);
        }
    };

    struct Delta {
        size_t changed = 0;
        double peak = 0;

        void add(double before, double after) {
            if (!std::isfinite(before) || !std::isfinite(after)) throw std::runtime_error("non-finite expert probe value");
            changed += before != after;
            peak = std::max(peak, std::abs(before - after));
        }
        void report(const char* name) const {
            std::printf(",\"%s\":{\"changed\":%zu,\"max_abs\":%.17g}", name, changed, peak);
        }
    };

    struct Hit {
        int step, rank;
        Delta activation, gate, up, part, combined;
    };

    HandoffBuffer staging;
    Frame* current = nullptr;
    std::vector<Frame> control;
    Frame first;
    std::vector<Tensor> prefix;
    std::vector<Hit> hits;
    Delta logits;
    Ranking selected, remaining;

    bool attach(SegmentWindow& window, std::string& err) {
        const auto& layout = kernels::cpu::expert_layout();
        if (!layout.native || layout.fmt.empty()) return fail(err, "expert parity requires a native pack");
        const auto& fmt = layout.fmt.front();
        if (fmt.gu_type != (int) quant::Type::IQ4_XS || fmt.gu_act != (int) quant::Type::Q8_K ||
            fmt.had_gu || fmt.had_d || fmt.tail_off || fmt.n_embd != dim || dim % QK_K ||
            fmt.act_bytes != dim / QK_K * sizeof(block_q8_K))
            return fail(err, "expert parity needs unrotated IQ4_XS gate/up with Q8_K inputs");
        if (!current) {
            static_assert(sizeof(Frame) % sizeof(float) == 0);
            if (!staging.allocate(sizeof(Frame) / sizeof(float), 1, err)) return false;
            current = std::construct_at(reinterpret_cast<Frame*>(staging.host()));
        }
        window.observe_first_moe([this](const core::Verifier::FirstMoE& source, cudaStream_t stream) {
            auto copy = [&](auto& dest, const void* src) {
                return cudaMemcpyAsync(dest.data(), src, sizeof(dest), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
            };
            return copy(current->input, source.input) && copy(current->ids, source.ids) &&
                   copy(current->weights, source.weights) && copy(current->quantized, source.q8_1) &&
                   copy(current->shared, source.shared) && copy(current->parts, source.parts) &&
                   copy(current->output, source.output);
        });
        return true;
    }

    bool select(const Ranking& ranked, std::string& err) {
        for (const auto& pair : ranked) {
            const auto& ids = control.front().ids;
            if (pair.first == 0 && std::find(ids.begin(), ids.end(), pair.second) != ids.end()) selected.push_back(pair);
            else remaining.push_back(pair);
        }
        return selected.size() == 1 || fail(err, "expert parity requires exactly one layer-zero hit on the first input");
    }

    bool replay_gpu(LayerSegment& segment, const core::ExpertCache& cache, int rank, std::string& err) const {
        const auto& fmt = kernels::cpu::expert_layout().fmt.front();
        const auto layout = kernels::native_expert_layout(fmt.gu_type, fmt.d_type, dim, fmt.n_ff);
        const auto slot = cache.slot_of(0, current->ids[rank]);
        if (slot != 0 || cache.slots() != 1) return fail(err, "expected one isolated expert");
        const auto stream = static_cast<cudaStream_t>(segment.stream());
        struct Group {
            unsigned long long blob;
            int32_t start[2] = {0, 1}, count = 1, index = 0;
        } group{reinterpret_cast<unsigned long long>(cache.device_slot(slot))};
        const auto scratch = kernels::native_expert_scratch_bytes(1, fmt.n_ff);
        int device;
        if (cudaGetDevice(&device) != cudaSuccess) return fail(err, "no replay device");
        core::DeviceArena arena(scratch + sizeof(Group) + sizeof(Row) * 2 + sizeof(current->quantized) + 4 * 256, device);
        auto* plan = static_cast<Group*>(arena.alloc(sizeof(Group)));
        auto* input = static_cast<float*>(arena.alloc(sizeof(Row)));
        auto* packed = arena.alloc(sizeof(current->quantized));
        auto* output = static_cast<float*>(arena.alloc(sizeof(Row)));
        if (cudaMemcpyAsync(plan, &group, sizeof(group), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(input, current->input.data(), sizeof(Row), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return fail(err, "cannot stage single expert");
        kernels::quantize_q8_1_rows(input, 1, dim, packed, stream);
        kernels::native_expert_grouped(layout, &plan->blob, plan->start, &plan->count, &plan->index, &plan->index,
                                       1, 1, packed, arena.alloc(scratch), output, stream);
        decltype(current->quantized) quantized;
        Row result;
        if (cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(quantized.data(), packed, sizeof(quantized), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(result.data(), output, sizeof(result), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail(err, "cannot read single expert");
        return (!std::memcmp(&quantized, &current->quantized, sizeof(quantized)) &&
                !std::memcmp(&result, &current->parts[rank], sizeof(result))) || fail(err, "GPU expert replay differs from window");
    }

    bool replay_cpu(LayerSegment& segment, const Row& expected, Hit& hit, std::string& err) const {
        namespace cpu = kernels::cpu;
        const auto& fmt = cpu::expert_layout().fmt.front();
        const auto* blob = segment.experts()->blob(0, selected.front().second);
        if (!blob) return fail(err, "missing replay expert");
        std::vector<block_q8_K> packed(dim / QK_K);
        cpu::native_quant_act(fmt, current->input.data(), packed.data());
        std::vector<float> hidden(fmt.n_ff);
        std::vector<uint8_t> down(fmt.h_bytes);
        Row result;
        const void *activation = packed.data(), *hidden_q = down.data();
        float *middle = hidden.data(), *output = result.data();
        cpu::native_gu_rows_invariant(fmt, blob, &activation, 1, &middle, 0, (int) fmt.n_ff);
        cpu::native_quant_h(fmt, middle, down.data());
        cpu::native_down_rows_invariant(fmt, blob, &hidden_q, 1, &output, 0, (int) dim);
        if (std::memcmp(&result, &expected, sizeof(result))) return fail(err, "CPU expert replay differs from window");

        Row host, device, weights;
        for (size_t col = 0; col < dim; ++col) {
            const auto& wide = packed[col / QK_K];
            const auto& narrow = current->quantized[col / QK8_1];
            host[col] = wide.d * wide.qs[col % QK_K];
            device[col] = quant::fp16_to_fp32(narrow.d) * narrow.qs[col % QK8_1];
            hit.activation.add(host[col], device[col]);
        }
        auto project = [&](size_t offset, Delta& delta) {
            auto dot = [&](const Row& input) {
                return std::inner_product(weights.begin(), weights.end(), input.begin(), 0.0,
                                          std::plus<double>{}, std::multiplies<double>{});
            };
            for (int64_t row = 0; row < fmt.n_ff; ++row) {
                if (!cpu::pq::to_float(fmt.gu_type, blob + offset + row * fmt.gu_row, weights.data(), dim))
                    return fail(err, "cannot dequantize gate/up weights");
                delta.add(dot(host), dot(device));
            }
            return true;
        };
        return project(0, hit.gate) && project(fmt.up_off, hit.up);
    }

    bool observe(int step, LayerSegment& segment, const core::ExpertCache& cache, const Result& got,
                 const Result* reference, Subset subset, std::string& err) {
        if (!current->valid(segment.geometry().n_expert)) return fail(err, "invalid first MoE frame");
        if (!reference) {
            control.push_back(*current);
            return true;
        }
        const auto& base = control.at(step);
        auto equal = [](const auto& left, const auto& right) { return !std::memcmp(&left, &right, sizeof(left)); };
        if (!equal(base.input, current->input) || !equal(base.quantized, current->quantized) ||
            !equal(base.ids, current->ids) || !equal(base.weights, current->weights) || !equal(base.shared, current->shared))
            return fail(err, "layer-zero inputs, routes or shared expert changed");
        const auto early = [](const Result& result) {
            return std::span(result.state.begin(), std::find_if(result.state.begin(), result.state.end(),
                             [](const Tensor& item) { return item.layer > 1; }));
        };
        const auto state = early(got);
        if (state.empty() || state.front().layer != 0 || state.front().name != "gdn") return fail(err, "missing layer-zero state");
        if (early(*reference).empty()) return fail(err, "missing reference state");
        if (!compare_state(early(*reference).first(1), state.first(1), err)) return false;
        if (subset != Subset::Only) {
            if (step) return true;
            const bool full = subset == Subset::None;
            if (!equal(*current, full ? first : base)) return fail(err, "unexpected first MoE in static replay");
            return compare_state(full ? std::span<const Tensor>(prefix) : early(*reference), state, err);
        }
        if (!step) {
            first = *current;
            prefix.assign(state.begin(), state.end());
            for (size_t id = 0; id < got.logits.size(); ++id) logits.add(reference->logits[id], got.logits[id]);
        }
        bool hit = false;
        for (int rank = 0; rank < routes; ++rank) {
            if (base.ids[rank] != selected.front().second) {
                if (!equal(base.parts[rank], current->parts[rank])) return fail(err, "unmoved expert changed");
                continue;
            }
            hit = true;
            auto& sample = hits.emplace_back(Hit{step, rank});
            if (!replay_cpu(segment, base.parts[rank], sample, err) || !replay_gpu(segment, cache, rank, err)) return false;
            for (size_t col = 0; col < dim; ++col) {
                sample.part.add(base.parts[rank][col], current->parts[rank][col]);
                sample.combined.add(base.output[col], current->output[col]);
            }
        }
        return hit || equal(base.output, current->output) || fail(err, "unchanged parts gave different MoE output");
    }

    void report() const {
        std::printf(",\"expert\":%d,\"routes\":[", selected.front().second);
        for (size_t step = 0; step < control.size(); ++step) {
            std::printf("%s[", step ? "," : "");
            for (int rank = 0; rank < routes; ++rank) std::printf("%s%d", rank ? "," : "", control[step].ids[rank]);
            std::printf("]");
        }
        std::printf("],\"hits\":[");
        for (const auto& hit : hits) {
            std::printf("%s{\"step\":%d,\"rank\":%d,\"weight\":%.9g", &hit == &hits.front() ? "" : ",", hit.step, hit.rank,
                        control[hit.step].weights[hit.rank]);
            hit.activation.report("activation");
            hit.gate.report("gate");
            hit.up.report("up");
            hit.part.report("part");
            hit.combined.report("combined");
            std::printf("}");
        }
        std::printf("]");
        logits.report("first_window_logits");
    }
};

}  // namespace strata::program::parity
