// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"

#include "basalt/core/host_plan.hpp"
#include "basalt/core/loader.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>

namespace basalt::models::qwen4exp::serve {

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t Engine::loan_plan(const PfPart& p, int64_t live, int64_t& chunk) {
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void Engine::relend() {   // the prompt path's loans: each part's end of the slots left; one chunk for all of them
    bool any = false;
    for (const PfPart& p : pf_parts) any = any || p.first >= 0;
    if (!any) return;
    // each loaned part's largest chunk on its own card and cache; the shared chunk is the least of them
    int64_t shared = INT64_MAX;
    for (const PfPart& p : pf_parts) {
        if (p.first < 0) continue;
        const basalt::core::OnDevice on(p.dev);   // a stage's card (CUDA0: no switch)
        int64_t c = 0;
        loan_plan(p, p.cache->slots(), c);
        shared = std::min<int64_t>(shared, c);
    }
    for (PfPart& p : pf_parts) {
        if (p.first < 0) continue;
        const basalt::core::OnDevice on(p.dev);
        p.first = (int32_t) std::max<int64_t>(0, p.cache->slots() - part_slots(p, shared));
        p.first_now = -1;   // laid out again at the next loan
    }
    o.prefill_chunk = shared;
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
bool Engine::home_given_up(int64_t live, std::string& e) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(pf_parts[0], live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    if (!homes_from_slots(give, slots, e)) return false;
    basalt::log::info("basalt serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

bool Engine::homes_from_slots(const std::vector<std::pair<int32_t, int32_t>>& give, const std::vector<int32_t>& slots,
                              std::string& e) {
    std::vector<uint8_t*> dst;
    if (!src.homes_take(give, e, dst)) return false;
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_size(give[k].first, give[k].second);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            (void) cudaDeviceSynchronize();   // queued copies stop writing before their regions are freed
            (void) cudaGetLastError();
            src.homes_abort();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        src.homes_abort();
        return false;
    }
    src.homes_commit();
    return true;
}

namespace {
constexpr uint64_t kTopUpStepBytes = 96ull << 20;   // one home region: a request waits for at most one
constexpr uint64_t kTopUpMarginBytes = 1ull << 30;  // free RAM kept above the load's floor
constexpr uint64_t kTopUpQuietMs = 10000;           // the box quiet this long before a step
}  // namespace

// --ram-top-up.  The load kept in RAM only as many of the lend region's experts as the free RAM then allowed (from the
// last slot down); a lent slot whose expert has no copy is read from the file when the prompt gives it back.  Between
// requests, with the box quiet and RAM above the load's floor, the next ones from the top of the lend region down are
// copied from their slots into RAM homes, one region per step.  The server's floor for its conversations (`keep`,
// against the available RAM as the server measures it: parks into RAM, or the room a disk write stages its image in)
// holds too, so the top-up never takes the RAM the conversation cache was set to keep; the higher floor stops it.  The serve loop calls this only
// while idle, on the main thread: no window, prompt read or adaptive swap runs on either card meanwhile, and the
// quiesce below lands what an earlier request left in flight.
int Engine::ram_top_up_step(const basalt::core::RamKeep& keep) {
    if (!o.ram_top_up || top_up_off_ || g.dense() || srcp != &src || !src.complement_ready() || !stages.empty())
        return 0;
    const int64_t from = src.lend_from_slot(), end = src.lend_end_slot();
    if (from < 0 || end <= from) return 0;
    if (src.quota_floor_slots() > 0) {   // the victim quota leaves those experts without a RAM copy on purpose
        basalt::log::info("basalt serve", "lend top-up: off, the victim quota keeps the prompt path's spare slots "
                                          "unbacked for the adaptive promotion");
        top_up_off_ = true;
        return 0;
    }
    const auto& lay = basalt::kernels::cpu::expert_layout();
    // the lend region's experts without a RAM copy, the last slot first
    auto missing = [&] {
        std::vector<std::pair<int32_t, int32_t>> m;   // (slot, expert index)
        const int64_t live = std::min<int64_t>(end, xcache.slots());
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= from && host_res[i] < live &&
                !src.has_resident((int64_t) i / g.n_expert, (int64_t) i % g.n_expert))
                m.emplace_back(host_res[i], (int32_t) i);
        std::sort(m.begin(), m.end(), std::greater<>());
        return m;
    };
    auto counts = [&](char* out, size_t n) {
        std::snprintf(out, n, "%lld of the prompt path's %lld lendable slots keep their experts in RAM",
                      (long long) src.recount_lent_slots(host_res), (long long) (end - from));
    };
    std::vector<std::pair<int32_t, int32_t>> miss = missing();
    if (miss.empty()) {
        if (top_up_more_) {   // the last step left more, and a request's swaps gave them a copy since
            char line[160];
            counts(line, sizeof line);
            basalt::log::info("basalt serve", "lend top-up: done, +%.2f GiB in %lld steps; %s",
                              (double) top_up_bytes_ / 1073741824.0, (long long) top_up_steps_, line);
            top_up_more_ = false;
        }
        return 0;
    }
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now().time_since_epoch()).count();
    const uint64_t quiet = top_up_quiet_.update(now_ms, basalt::platform::ram_guard_level(),
                                                basalt::platform::memory_stalls(), basalt::platform::swap_ins());
    if (quiet < kTopUpQuietMs) return 1;
    uint64_t want = 0;   // this step's bytes: the region, or what is left when less
    for (const auto& [slot, i] : miss) {
        const uint64_t b = lay.blob_size(i / g.n_expert, i % g.n_expert);
        if (want > 0 && want + b > kTopUpStepBytes) break;
        want += b;
    }
    const basalt::core::TopUpRoom room = src.room_above_load_floor(kTopUpMarginBytes, keep.bytes);
    if (room.bytes < want) {
        const int binding = room.parks_bind ? 2 : 1;
        if (top_up_short_noted_ != binding) {   // once per wait, and again when the other floor takes over
            char line[160], floor[160];
            counts(line, sizeof line);
            if (room.parks_bind)
                std::snprintf(floor, sizeof floor, "the conversation cache's %.0f MiB floor for %s",
                              (double) (keep.bytes >> 20), keep.use);
            else
                std::snprintf(floor, sizeof floor, "the load's floor and the %.0f MiB margin",
                              (double) (kTopUpMarginBytes >> 20));
            basalt::log::info("basalt serve", "lend top-up: waiting for RAM: %.0f MiB above %s, a step takes %.0f MiB; "
                              "%s", (double) room.bytes / 1048576.0, floor, (double) want / 1048576.0, line);
            top_up_short_noted_ = binding;
        }
        return 1;
    }
    top_up_short_noted_ = 0;
    // every card idle, the loan back and the adaptive swaps landed (vram_command's order), then the peer cards too
    const auto t0 = Clock::now();
    std::string e;
    bool ok = finish_loan_return(true, e);
    for (const PfPart& p : pf_parts) ok = ok && p.lent.empty();
    if (ok && (!ver.wait_commit(e))) ok = false;
    if (ok) {
        apply_pending(true);
        ok = xq_drain() && cudaDeviceSynchronize() == cudaSuccess;
    }
    auto settle = [&](int dev) {
        const basalt::core::OnDevice on(dev);
        return cudaDeviceSynchronize() == cudaSuccess;
    };
    if (ok && peer.valid()) ok = settle(peer.device());
    for (const auto& x : xpeers)
        if (ok && x && x->valid()) ok = settle(x->device());
    if (!ok) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt serve", "lend top-up: stopped, the cards did not settle%s%s", e.empty() ? "" : ": ",
                          e.c_str());
        top_up_off_ = true;
        return 0;
    }
    // the swaps that landed may have moved the slots: the step's experts are picked again
    miss = missing();
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    uint64_t bytes = 0;
    for (const auto& [slot, i] : miss) {
        const uint64_t b = lay.blob_size(i / g.n_expert, i % g.n_expert);
        if (bytes > 0 && bytes + b > kTopUpStepBytes) break;
        give.emplace_back((int32_t) (i / g.n_expert), (int32_t) (i % g.n_expert));
        slots.push_back(slot);
        bytes += b;
    }
    if (give.empty()) return 0;
    if (!homes_from_slots(give, slots, e)) {
        basalt::log::warn("basalt serve", "lend top-up: stopped: %s", e.c_str());
        top_up_off_ = true;
        return 0;
    }
    ++top_up_steps_;
    top_up_bytes_ += bytes;
    top_up_more_ = give.size() < miss.size();
    char line[160];
    counts(line, sizeof line);
    basalt::log::info("basalt serve", "lend top-up: +%.0f MiB, %zu experts from cache slots %d..%d in %.0f ms; %s "
                      "(%.0f MiB in RAM homes), %.2f GiB RAM free", (double) bytes / 1048576.0, give.size(),
                      slots.back(), slots.front(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                      line, (double) src.homes_bytes() / 1048576.0,
                      (double) basalt::platform::available_memory() / 1073741824.0);
    if (!top_up_more_) {
        basalt::log::info("basalt serve", "lend top-up: done, +%.2f GiB in %lld steps; %s",
                          (double) top_up_bytes_ / 1073741824.0, (long long) top_up_steps_, line);
        return 0;
    }
    return 2;
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool Engine::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply,
                          const std::function<bool(std::string&)>& before_reclaim) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    // a layer split: each card's cache and its rows of the residency table are its own, and this command walks CUDA0's
    // cache over the whole table
    if (!stages.empty()) {
        e = for_sleep ? "SLEEP and WAKE: not with a layer split (--gpu-mode split)" : "VRAM: not with a layer split (--gpu-mode split)";
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a peer card (gpu-mode peer)"; return false; }
    if (!finish_loan_return(true, e) || !vis_loan_return(e)) return false;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);                     // the adaptive tier's swaps in flight land first
    if (!xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // Release homes of victim-quota-reserved experts (and occupants of reserved slots): they must stay
    // unbacked across SLEEP/WAKE and reclaim cycles, or the reserve silently converts to backed experts.
    auto release_quota_homes = [&]() {
        if (!src.complement_ready()) return;
        const int64_t quota_hi = src.quota_floor_slots();
        if (quota_hi <= 0) return;
        for (size_t j = 0; j < host_res.size(); ++j) {
            const int64_t layer = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
            if (src.quota_reserved(layer, ex) || (host_res[j] >= 0 && host_res[j] < quota_hi))
                src.home_release(layer, ex);
        }
        for (const auto& [i, slot] : vram_evicted)
            if (slot < quota_hi)
                src.home_release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
    };
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    std::string note;
    if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots) + (int64_t) basalt::core::ExpertCache::kReadPast;
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e)) { e = "VRAM: " + e + " (nothing changed)"; return false; }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        res_upload();
        if (!shrunk) { release_quota_homes(); return false; }
    } else if (mapped < xcache.full_mapped_bytes() || !vram_evicted.empty()) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const uint64_t* soff = xcache.slot_offsets();
        auto fits_slot = [&](int32_t sl, int64_t l, int64_t ex) {
            if (soff == nullptr) return true;
            const uint64_t end = sl + 1 < xcache.full_slots() ? soff[sl + 1] : (uint64_t) xcache.full_bytes();
            return lay.blob_size(l, ex) <= end - soff[sl];
        };
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; int64_t pick; };
        std::vector<Fill> fills;
        std::vector<char> filled(host_res.size(), 0);   // picks queued below; host_res updates land after the sync
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / g.n_expert;
            int64_t pick = (host_res[(size_t) i] < 0 && !filled[(size_t) i] &&
                            fits_slot(slot, layer, i % g.n_expert)) ? i : -1;
            // Below the victim quota's floor, only the slot's own expert may refill it: a backed
            // substitute would spend the reserve the quota exists to keep.
            if (pick < 0 && slot < src.quota_floor_slots()) { keep_out.emplace_back(i, slot); continue; }
            if (pick < 0) {   // back already (the adaptive tier): the layer's most-routed miss that fits the slot
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const size_t j = (size_t) (layer * g.n_expert + ex);
                    if (host_res[j] >= 0 || filled[j] || (src.complement_ready() && !src.has_resident(layer, ex)) ||
                        !fits_slot(slot, layer, ex)) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                release_quota_homes();
                return false;
            }
            fills.push_back({slot, b, (int64_t) lay.blob_size(layer, pick % g.n_expert), pick});
            filled[(size_t) pick] = 1;
        }
        // Without a RAM complement, faulting in thousands of individual blobs on wake serializes the disk reads.
        // Reuse the startup loader's parallel reads, and publish the slots only once the whole pass succeeds.
        if (!fills.empty() && o.resident_cpu_experts && srcp == &src && !src.complement_ready()) {
            std::vector<std::pair<int32_t, int32_t>> pairs;
            std::vector<int32_t> slots;
            for (const Fill& f : fills) {
                pairs.emplace_back((int32_t) (f.pick / g.n_expert), (int32_t) (f.pick % g.n_expert));
                slots.push_back(f.slot);
            }
            basalt::core::LoadPlan reads;
            basalt::core::Loader loader;
            if (!basalt::core::plan_cache_slots(reads, src, xcache, 0, pairs.data(), slots.data(),
                                                (int64_t) pairs.size(), ferr) || !loader.run(reads, ferr)) {
                e = "VRAM: refilling the cache failed: " + ferr;
                return false;
            }
        } else {
            // after a SLEEP the RAM copy is registered again in address order (WAKE): the copies follow it
            const bool repinning = src.complement_unpinned();
            if (repinning)
                std::sort(fills.begin(), fills.end(),
                          [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
            for (const Fill& f : fills) {
                if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) {
                    e = "VRAM: the RAM copy could not be registered again";
                    release_quota_homes();
                    return false;
                }
                if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) {
                    e = "VRAM: refilling the cache failed: " + ferr;
                    release_quota_homes();
                    return false;
                }
            }
            if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; release_quota_homes(); return false; }
        }
        for (const Fill& f : fills) {
            host_res[(size_t) f.pick] = f.slot;
            xcache.restore(f.pick / g.n_expert, f.pick % g.n_expert, f.slot);   // the shrink retired the cache's entry
        }
        vram_evicted.swap(keep_out);
        res_upload();
        relend();
        // the slots hold the experts again: every expert in a slot below the loan has its RAM home freed (the
        // copy is the slots' now: those given up, those the loan range kept, and those the adaptive tier moved
        // back).  The loan's own slots keep theirs: a prompt overwrites them and reads those experts from RAM.
        // Quota-reserved experts (and occupants of reserved slots) release theirs here too: regrow must not
        // restore them backed, or the victim reserve is lost.
        if (src.complement_ready()) {
            // Peer wake copies may still refer to these RAM homes. Wait before moving or freeing them.
            if (before_reclaim && !before_reclaim(e)) return false;
            const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
            const int64_t quota_hi = src.quota_floor_slots();
            size_t released = 0;
            for (size_t j = 0; j < host_res.size(); ++j) {
                const int64_t layer = (int64_t) j / g.n_expert, ex = (int64_t) j % g.n_expert;
                if (src.quota_reserved(layer, ex) ||
                        (host_res[j] >= 0 && (host_res[j] < loan_from || host_res[j] < quota_hi))) {
                    if (src.home_release(layer, ex)) ++released;
                }
            }
            // Deferred (not refilled) experts whose slot is in the reserve range lose their homes too:
            // KV regrow would otherwise restore them backed and spend the reserve.
            for (const auto& [i, slot] : vram_evicted)
                if (slot < quota_hi)
                    src.home_release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);
            const uint64_t freed = src.homes_reclaim() + src.homes_compact();
            basalt::log::info("basalt serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept for the "
                              "prompt loan (slots from %lld)", released, (double) freed / 1048576.0,
                              (double) src.homes_bytes() / 1048576.0,
                              (long long) std::min<int64_t>(loan_from, xcache.slots()));
        }
    }
    release_quota_homes();
    relend();
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // a SLEEP asks for all the cache can give: the reserve it passes for that is no figure to print
    const std::string asked = for_sleep && !bare ? std::string("VRAM given back for the sleep")
                                                 : "VRAM " + std::to_string(reserve) + " MiB kept free";
    basalt::log::info("basalt serve", "%s: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 asked.c_str(), (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    char line[400];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld\n", reserve, (long long) gpu_slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

int Engine::init_memory() {
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = basalt::core::host_plan_release(); held > 0)
        basalt::log::info("basalt serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (g.dense()) return 0;   // no experts: no RAM copy to top up, no tiers to report
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
        }, o.resident_pin, n_top);
        if (add > 0) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes() + add);
            basalt::log::info("basalt generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    report_expert_tiers();
    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    if (const uint64_t avail = basalt::platform::available_memory(); avail > 0)
        basalt::log::info("basalt serve", "RAM %.2f GiB free", (double) avail / 1073741824.0);
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
