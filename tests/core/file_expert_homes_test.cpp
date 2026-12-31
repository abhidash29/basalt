// RAM homes of the resident expert copy (--vram-elastic): taking, releasing, reclaiming and compacting them after an
// adaptive swap has happened, the refusals while an exchange is in flight, and the RAM reserve.  Homes over the prompt
// path's lend region (--ram-top-up): the lend region's count of slots with a RAM copy, counted again.  A synthetic expert
// file and a small GPU expert cache; needs a CUDA device (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-homes-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

constexpr int64_t layers = 2, experts = 128, held = 50;   // the GPU cache holds experts [0, held) of each layer

// The synthetic expert file in `dir` and its layout; the blob size.
uint64_t write_experts(const TempDirectory& dir) {
    basalt::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes, layer_bytes = blob * experts;
    std::ostringstream text;
    for (int64_t l = 0; l < layers; ++l)
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << (uint64_t) l * layer_bytes << ' '
             << blob << '\n';
    {
        std::ofstream out(dir.path / "experts.bin", std::ios::binary);
        std::vector<char> b((size_t) blob);
        for (int64_t i = 0; i < layers * experts; ++i) {
            for (size_t k = 0; k < b.size(); ++k) b[k] = (char) (i * 31 + (int64_t) k * 7 + 1);
            out.write(b.data(), (std::streamsize) b.size());
        }
        require((bool) out, "could not write the synthetic experts");
    }
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);
    return blob;
}

// Opens the file and fills the cache with experts [0, held) of each layer: slot l * held + e.
void open_filled(const TempDirectory& dir, uint64_t blob, FileExpertSource& src, ExpertCache& cache) {
    std::string err;
    require(src.open(FileRange((dir.path / "experts.bin").string()), layers, experts, err), err);
    require(cache.open_sized(std::vector<int64_t>((size_t) (layers * held), (int64_t) blob), layers, experts, err), err);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) blob), "cache fill " + err);
        }
}

int run() {
    TempDirectory dir;
    const uint64_t blob = write_experts(dir);
    std::string err;
    FileExpertSource src;
    ExpertCache cache;
    open_filled(dir, blob, src, cache);
    require(src.pin_cache_complement(cache, err, false, {}, -1, 0), err);
    require(src.lend_from_slot() == -1 && src.recount_lent_slots({}) == 0, "no lend region, nothing to count");
    require(src.reserve_exchanges(4, err), err);

    // an adaptive swap lands: from here the exchange table stays allocated (the case a plain emptiness guard misses)
    require(src.has_resident(0, 60) && !src.has_resident(0, 0), "start state");
    std::vector<uint8_t> out_blob(src.blob(0, 0), src.blob(0, 0) + blob);
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(0));
    require(src.stage_exchange(0, 60, 0, 0), "stage_exchange");
    require(src.exchanges_staged() && src.commit_exchanges() == 1, "commit_exchanges");
    require(src.has_resident(0, 0) && !src.has_resident(0, 60), "the swap moved the place");

    // homes for the cache's experts the copy does not hold (a shrink giving them back)
    std::vector<std::pair<int32_t, int32_t>> give;
    for (int32_t l = 0; l < layers; ++l)
        for (int32_t e = 0; e < held; ++e)
            if (!src.has_resident(l, e)) give.emplace_back(l, e);
    require(give.size() == (size_t) (layers * held - 1), "give list");
    std::vector<uint8_t*> dst;
    require(src.homes_take(give, err, dst), "homes_take: " + err);
    for (size_t k = 0; k < give.size(); ++k) std::copy(src.blob(give[k].first, give[k].second),
                                                      src.blob(give[k].first, give[k].second) + blob, dst[k]);
    // (blob() reads the file for these: no copy exists yet)
    src.homes_commit();
    require(src.has_resident(1, 3) && src.equals_file(1, 3, src.blob(1, 3)), "a homed expert reads its file bytes");
    uint64_t homed = src.homes_bytes();
    require(homed >= (uint64_t) give.size() * blob && homed > (192ull << 20), "several regions were taken");

    // every expert but each 20th goes back into a slot: the regions with a survivor stay, an empty one is returned
    std::vector<std::pair<int32_t, int32_t>> keep;
    for (size_t k = 0; k < give.size(); ++k) {
        if (k % 20 == 0) keep.push_back(give[k]);
        else require(src.home_release(give[k].first, give[k].second), "home_release");
    }
    const uint64_t returned = src.homes_reclaim();
    require(returned > 0 && src.homes_bytes() + returned == homed, "a region with no expert was not returned");
    homed -= returned;
    require(src.homes_bytes() > (96ull << 20), "regions with a survivor were freed");

    // an exchange in flight: no new take, no compaction
    std::copy(out_blob.begin(), out_blob.end(), src.exchange_buffer(1));
    require(src.stage_exchange(0, 61, 60, 1), "second stage_exchange");
    std::vector<uint8_t*> none;
    require(!src.homes_take({{0, 62}}, err, none) && err.find("in flight") != std::string::npos, "take with a swap staged");
    require(src.homes_compact() == 0 && src.homes_bytes() == homed, "compaction with a swap staged");
    require(src.commit_exchanges() == 1, "second commit_exchanges");

    // the exchange table is allocated and stays so: compaction still runs and frees the sparse regions
    const uint64_t freed = src.homes_compact();
    require(freed > 0 && freed + src.homes_bytes() == homed, "compaction did not report the net bytes freed");
    require(src.homes_bytes() == keep.size() * blob, "compaction after an adaptive swap kept more than the survivors");
    for (const auto& [l, e] : keep)
        require(src.has_resident(l, e) && src.equals_file(l, e, src.blob(l, e)), "a survivor lost its bytes");
    for (size_t k = 0; k < give.size(); ++k)
        if (k % 20 != 0) require(!src.has_resident(give[k].first, give[k].second), "a released expert still has a place");
    require(src.homes_compact() == 0, "dense homes reported a second saving");

    // the RAM reserve counts against the budget
    src.set_homes_reserve(~0ull >> 1);
    const uint64_t kept_bytes = src.homes_bytes();
    require(!src.homes_take({{0, 2}}, err, none) && !err.empty() && src.homes_bytes() == kept_bytes,
            "a take that leaves less than the reserve free was accepted");
    src.set_homes_reserve(0);
    const uint64_t before = src.homes_bytes();
    require(src.homes_take({{0, 2}}, err, none), "take after the reserve is lifted: " + err);
    src.homes_abort();
    require(src.homes_bytes() == before && !src.has_resident(0, 2), "an aborted take left a region or a place");
    return 0;
}

// The lend region is slots [30, 100): layer 0's experts 30..49 and layer 1's 0..49, all kept in RAM too.  An expert
// with no copy in its last slot breaks the run of held slots from the end; a home for it mends it.
int run_lend() {
    constexpr int64_t lend_from = 30, n_slots = layers * held;
    TempDirectory dir;
    const uint64_t blob = write_experts(dir);
    std::string err;
    FileExpertSource src;
    ExpertCache cache;
    open_filled(dir, blob, src, cache);
    require(src.pin_cache_complement(cache, err, false, {}, lend_from, 0), err);
    require(src.lend_from_slot() == lend_from && src.lend_end_slot() == n_slots, "the lend region's bounds");
    require(src.resident_lent_slots() == n_slots - lend_from, "every lend slot keeps a RAM copy at the load");
    require(src.has_resident(0, lend_from) && !src.has_resident(0, lend_from - 1), "the copy starts at the lend region");
    std::vector<int32_t> slot_of((size_t) (layers * experts));
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e) slot_of[(size_t) (l * experts + e)] = cache.slot_of(l, e);
    require(src.recount_lent_slots(slot_of) == n_slots - lend_from, "the count again matches the load's");

    // (0, 5), with no copy, now sits in slot 95 in place of (1, 45): only slots 96..99 are held from the end
    std::vector<int32_t> moved = slot_of;
    moved[(size_t) (1 * experts + 45)] = -1;
    moved[(size_t) (0 * experts + 5)] = 95;
    require(src.recount_lent_slots(moved) == 4, "a lend slot without a copy ends the run");
    require(src.resident_lent_slots() == 4, "resident_lent_slots follows the count");
    std::vector<uint8_t*> dst;
    require(src.homes_take({{0, 5}}, err, dst) && dst.size() == 1, "homes_take: " + err);
    std::copy(src.blob(0, 5), src.blob(0, 5) + blob, dst[0]);   // (the file's bytes: no copy yet)
    src.homes_commit();
    require(src.has_resident(0, 5) && src.equals_file(0, 5, src.blob(0, 5)), "the lend expert's home reads its bytes");
    require(src.recount_lent_slots(moved) == n_slots - lend_from, "the home mends the run");

    // a slot with no expert in it lends nothing to read back
    std::vector<int32_t> empty_last = slot_of;
    empty_last[(size_t) (1 * experts + 49)] = -1;
    require(src.recount_lent_slots(empty_last) == n_slots - lend_from, "an empty slot counts as held");

    // the room above the load's floor shrinks by the margin and is 0 under a floor above the RAM
    const uint64_t room = src.room_above_load_floor(0).bytes, less = src.room_above_load_floor(1ull << 30).bytes;
    require(less <= room && (room < (1ull << 30) || room - less >= (1ull << 30) * 36 / 37 - (64ull << 20)),
            "the margin comes off the room");
    require(src.room_above_load_floor(~0ull >> 2).bytes == 0, "no room under a floor above the RAM");
    // a parks' floor above the RAM leaves nothing and says so; one of a byte leaves the load's floor to decide
    const TopUpRoom parks = src.room_above_load_floor(0, ~0ull >> 2);
    require(parks.bytes == 0 && (room == 0 || parks.parks_bind), "a parks' floor above the RAM binds");
    require(!src.room_above_load_floor(1ull << 30, 1).parks_bind, "a parks' floor of a byte does not bind");
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    try {
        int rc = run();
        if (rc == 0) rc = run_lend();
        if (rc == 0) std::puts("file_expert_homes_test: PASS");
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "file_expert_homes_test: %s\n", e.what());
        return 1;
    }
}
