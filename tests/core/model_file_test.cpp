// tests/core/model_file_test.cpp - the .basalt reader (basalt/core/model_file.hpp) on a synthetic file: the table and
// its refusals, the JSON of `meta`, the GGUF view of the `gguf` section, the expert layout read from its section's
// text, the hc8 table round trip, and external sections (an n-gram table in a file of its own, read row for row as the
// same table inside a pack, and past the dense loader's checks).  No model, no GPU.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-model-file-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

struct Sec { std::string name; std::string data; };

/// Writes a model file with the given sections, each at a multiple of kSectionAlign.
std::string write_model(const fs::path& path, const std::vector<Sec>& secs, bool truncate = false,
                        uint32_t version = kModelVersion) {
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = version;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    if (truncate) file.resize(file.size() - 10);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

/// An hc8 section holding one copy (the layout model_file.hpp describes).
std::string hc8_section(const Hc8Copy& c) {
    Hc8Header h{};
    std::memcpy(h.magic, "BASALTH8", 8);
    h.version = 1;
    h.n_entries = 1;
    Hc8Entry e{};
    std::memcpy(e.name, c.name.data(), c.name.size());
    e.rows = c.rows;
    e.cols = c.cols;
    e.srow = c.srow;
    e.offset = 256;
    e.bytes = c.data.size();
    std::string out(256, '\0');
    std::memcpy(out.data(), &h, sizeof h);
    std::memcpy(out.data() + sizeof h, &e, sizeof e);
    out.append(c.data.begin(), c.data.end());
    return out;
}
}  // namespace

int main() {
    basalt::models::register_builtin_models();   // the dense loader checks the architecture
    TempDir d;
    // the gguf section: two tensors at kTensorAlign
    std::string gg(2 * kTensorAlign, '\0');
    for (size_t i = 0; i < 100; ++i) gg[i] = (char) i;
    for (size_t i = 0; i < 40; ++i) gg[kTensorAlign + i] = (char) (200 + i);
    const std::string meta =
        R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.expert_count":512,)"
        R"("qwen4exp.rope.freq_base":10000000.0,"tok":["a","b","c"],"neg":-3,"name":"hé"},)"
        R"("tensors":{"a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":0},)"
        R"("b.weight":{"type":"F32","type_id":0,"shape":[5,2],"bytes":40,"offset":4096}}})";
    basalt::core::Hc8Copy c;
    c.name = "blk.0.hc_attn_down.weight";
    c.rows = 3; c.cols = 64; c.srow = 8;
    c.data.resize(3 * 64 + 3 * 8 * 2);
    for (size_t i = 0; i < c.data.size(); ++i) c.data[i] = (uint8_t) (i * 7);
    std::string err;
    const std::string hc8_bytes = hc8_section(c);
    const std::string layout =
        "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total 0)\n";

    const std::string path = write_model(d.path / "m.basalt", {{"meta", meta}, {"gguf", gg}, {"hc8", hc8_bytes},
                                                                {"experts.layout", layout}});
    std::printf("1. the table\n");
    ModelFile m;
    check(m.open(path, err), "open: " + err);
    check(m.find("gguf") != nullptr && m.find("nothing") == nullptr, "find");
    check(m.range("gguf").offset % kSectionAlign == 0 && m.range("gguf").bytes == gg.size(), "a section is aligned and sized");
    check(m.range("nothing").empty(), "an absent section is an empty range");
    std::vector<uint8_t> raw;
    check(m.read("gguf", raw, err) && raw.size() == gg.size() && raw[5] == 5, "read a section");
    {
        ModelFile bad;
        std::string e2;
        const std::string trunc = write_model(d.path / "t.basalt", {{"meta", meta}}, true);
        check(!bad.open(trunc, e2) && e2.find("truncated") != std::string::npos, "a truncated file is refused: " + e2);
        std::ofstream(d.path / "n.basalt") << std::string(70000, 'x');
        check(!bad.open((d.path / "n.basalt").string(), e2), "a file without the magic is refused");
        const std::string v1 = write_model(d.path / "v1.basalt", {{"meta", meta}}, false, 1);
        check(!bad.open(v1, e2) && e2.find("version 1") != std::string::npos &&
                  e2.find("tools/migrations/basalt_v1_to_v2.py") != std::string::npos,
              "a version 1 file is refused with the migration's name: " + e2);
    }

    std::printf("2. meta and the GGUF view\n");
    check(m.load_meta(err), "load_meta: " + err);
    check(m.register_gguf_view(err), "register_gguf_view: " + err);
    {
        const basalt::GgufModel g(std::vector<std::string>{path});
        const basalt::MetaValue* ec = g.meta().get("qwen4exp.expert_count");
        const basalt::MetaValue* fb = g.meta().get("qwen4exp.rope.freq_base");
        const basalt::MetaValue* nm = g.meta().get("name");
        const basalt::MetaValue* tk = g.meta().get("tok");
        check(ec && ec->u == 512 && fb && fb->num() == 1e7 && nm && nm->s == "h\xc3\xa9" && tk && tk->count == 3,
              "kv: integer, float, escaped string, array");
        size_t shard = 9;
        const basalt::TensorInfo* t = g.find("b.weight", &shard);
        check(t && shard == 0 && t->shape.size() == 2 && t->shape[1] == 2 && t->type == 0 &&
                  g.shard(0).data_start() + t->offset == m.range("gguf").offset + 4096 &&
                  g.shard(0).tensor_data(*t)[0] == (uint8_t) 200,
              "a tensor is at the section offset + its own, and its bytes are in the mapping");
        check(g.in_bounds(*t, 0), "in_bounds");
    }

    std::printf("3. the expert layout text and the hc8 table\n");
    {
        std::vector<uint8_t> text;
        check(m.read("experts.layout", text, err), "read the layout section");
        // a header of the .basalt spelling with no rows is refused as incomplete, not for its header
        const bool ok = basalt::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 2, 2, err, 2560, 640);
        check(!ok && err.find("missing or not contiguous") != std::string::npos,
              "\"# experts v5\" is read as a layout header: " + err);
        check(!basalt::kernels::cpu::expert_layout_load_text(std::string(), 2, 2, err, 2560, 640), "empty text is refused");
    }
    {
        std::map<std::string, Hc8Copy> back;
        check(hc8_read(m.range("hc8"), back, err) && back.count(c.name) && back[c.name].data == c.data &&
                  back[c.name].rows == 3 && back[c.name].srow == 8,
              "the hc8 section reads back byte for byte: " + err);
        hc8_set_table(back);
        check(hc8_find(c.name, 3, 64) != nullptr && hc8_find(c.name, 3, 32) == nullptr && hc8_find("x", 3, 64) == nullptr,
              "hc8_find matches name and shape");
    }

    std::printf("4. integer bounds, malformed GGUF view, range and hc8 overflow guards\n");
    {
        Json j;
        std::string jerr;
        const std::string jtxt =
            R"({"u64_max":18446744073709551615,"u64_over":18446744073709551616,)"
            R"("i64_min":-9223372036854775808,"i64_under":-9223372036854775809,"neg_zero":-0})";
        check(parse_json(jtxt.data(), jtxt.size(), j, jerr), "parse boundary integers: " + jerr);
        const Json* umax = j.get("u64_max");
        const Json* uover = j.get("u64_over");
        const Json* imin = j.get("i64_min");
        const Json* iunder = j.get("i64_under");
        const Json* nzero = j.get("neg_zero");
        check(umax && umax->type == Json::Type::Int && !umax->neg &&
                  umax->u64() == std::numeric_limits<uint64_t>::max(),
              "20-digit UINT64_MAX parses as exact Int");
        check(uover && uover->type == Json::Type::Float, "UINT64_MAX + 1 falls back to Float");
        check(imin && imin->type == Json::Type::Int && imin->neg &&
                  imin->i64() == std::numeric_limits<int64_t>::min(),
              "INT64_MIN parses as exact signed Int without UB");
        check(iunder && iunder->type == Json::Type::Float, "INT64_MIN - 1 falls back to Float");
        check(nzero && nzero->type == Json::Type::Int && !nzero->neg && nzero->u64() == 0,
              "-0 normalizes to non-negative zero");
    }
    {
        uint8_t buf[4] = {};
        std::string rerr;
        FileRange overflow_range(path, std::numeric_limits<uint64_t>::max() - 10, 0);
        check(!read_range_at(overflow_range, 20, buf, sizeof buf, rerr) &&
                  rerr.find("overflow") != std::string::npos,
              "read_range_at rejects uint64 offset overflow: " + rerr);
    }
    {
        const std::vector<std::string> bad_metas = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":-1,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":4294967296,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[-4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":-1}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":999999}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":0,"bytes":-8}}})",
        };
        for (size_t idx = 0; idx < bad_metas.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_meta_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_metas[idx]}, {"gguf", gg}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !bm.register_gguf_view(berr),
                  "malformed tensor metadata #" + std::to_string(idx) + " refused: " + berr);
        }
    }
    {
        Hc8Header hh{};
        std::memcpy(hh.magic, "BASALTH8", 8);
        hh.version = 1;
        hh.n_entries = 1;
        Hc8Entry he{};
        std::memcpy(he.name, "blk.0.overflow", 14);
        he.rows = 0x80000000u;
        he.cols = 0x80000000u;   // rows*cols (2^62) + rows*srow*2 (3*2^62) wraps to 0 mod 2^64, while cols % 32 == 0
        he.srow = 0xC0000000u;
        he.offset = 256;
        he.bytes = 0;
        std::string bad_hc8(256, '\0');
        std::memcpy(bad_hc8.data(), &hh, sizeof hh);
        std::memcpy(bad_hc8.data() + sizeof hh, &he, sizeof he);
        const std::string hp = write_model(d.path / "bad_hc8.basalt", {{"hc8", bad_hc8}});
        ModelFile hm;
        std::string herr;
        std::map<std::string, Hc8Copy> out_hc8;
        check(hm.open(hp, herr) && !hc8_read(hm.range("hc8"), out_hc8, herr),
              "hc8_read rejects rows*cols uint64 overflow: " + herr);
    }
    {
        const std::string fp8_sec(64, '\0');
        const std::string ok_meta =
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":8,"codes":0,"scales":32}}}})";
        const std::string ok_path = write_model(d.path / "ok_hcfp8.basalt", {{"meta", ok_meta}, {"hc_fp8", fp8_sec}});
        ModelFile ok_mf;
        std::string ferr;
        check(ok_mf.open(ok_path, ferr) && ok_mf.load_meta(ferr) && hc_fp8_read(ok_mf, ferr),
              "hc_fp8_read accepts valid entry: " + ferr);
        const HcFp8Copy* found = hc_fp8_find("w", 4, 8);
        check(found != nullptr && found->codes == ok_mf.range("hc_fp8").offset &&
                  found->scales == ok_mf.range("hc_fp8").offset + 32,
              "hc_fp8_find resolves section-relative offsets");

        const std::vector<std::string> bad_fp8 = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":9223372036854775808,"cols":2,"codes":0,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":4611686018427387905,"codes":0,"scales":8}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":2,"cols":2,"codes":18446744073709551615,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":2,"cols":2,"codes":0,"scales":18446744073709551615}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":-1,"cols":4,"codes":0,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":"8","codes":0,"scales":0}}}})",
        };
        for (size_t idx = 0; idx < bad_fp8.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_fp8_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_fp8[idx]}, {"hc_fp8", fp8_sec}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !hc_fp8_read(bm, berr),
                  "hc_fp8_read rejects invalid/overflow entry #" + std::to_string(idx) + ": " + berr);
        }
        check(hc_fp8_find("w", 4, 8) == nullptr, "failed hc_fp8_read clears previous table entries");
    }

    std::printf("5. external sections\n");
    {
        // a Q8_0 table of 160-value rows (5 blocks of 34 bytes): in the pack's gguf section, and the same bytes at
        // offset 192 of a shared file (a one-tensor GGUF's data start)
        constexpr uint64_t kRows = 64, kRb = 170, kAt = 192;
        std::string table(kRows * kRb, '\0');
        for (uint64_t r = 0; r < kRows; ++r)
            for (uint64_t b = 0; b < 5; ++b) {
                char* blk = table.data() + r * kRb + b * 34;
                const uint16_t scale = (uint16_t) (0x2000 + r * 5 + b);   // small positive f16 scales
                std::memcpy(blk, &scale, 2);
                for (int k = 0; k < 32; ++k) blk[2 + k] = (char) (int8_t) ((r * 31 + b * 7 + k * 13) % 255 - 127);
            }
        const fs::path sub = d.path / "pack";
        fs::create_directories(sub);
        std::ofstream(d.path / "shared.gguf", std::ios::binary) << std::string(kAt, 'h') << table;
        const std::string shape = R"("shape":[160,64],"bytes":10880)";
        const std::string kv = R"("gguf_kv":{"general.architecture":"qwen4exp"})";
        const std::string in_path = write_model(d.path / "in.basalt",
            {{"meta", "{" + kv + R"(,"tensors":{"per_layer_token_embd.weight":{"type":"Q8_0","type_id":8,)" + shape +
                          R"(,"offset":0}}})"},
             {"gguf", table}});
        const std::string ext_meta = "{" + kv + R"(,"tensors":{"per_layer_token_embd.weight":{"type":"Q8_0","type_id":8,)" +
                                     shape + R"(,"offset":0,"section":"ngram"}},)"
                                     R"("external":{"ngram":{"file":"../shared.gguf","offset":192,"bytes":10880}}})";
        const std::string ext_path = write_model(sub / "ext.basalt", {{"meta", ext_meta}, {"gguf", std::string(16, 'g')}});
        const std::string shared = (sub / "../shared.gguf").string();

        ModelFile em;
        std::string eerr;
        check(em.open(ext_path, eerr) && em.load_meta(eerr) && em.register_gguf_view(eerr), "an external section opens: " + eerr);
        const ModelFile::Section* ns = em.find("ngram");
        check(ns != nullptr && ns->path == shared && ns->offset == kAt && ns->bytes == table.size(),
              "find() names the shared file, relative to the pack's folder");
        check(em.range("ngram").path == shared && em.range("ngram").offset == kAt, "range() reads the shared file");
        std::vector<uint8_t> got;
        check(em.read("ngram", got, eerr) && std::string(got.begin(), got.end()) == table, "read() returns its bytes: " + eerr);
        {
            const basalt::GgufFile g(ext_path);
            const basalt::TensorInfo* t = g.find("per_layer_token_embd.weight");
            check(t != nullptr && t->file == shared && t->offset == kAt, "the GGUF view's tensor carries the file and offset");
            bool threw = false;
            try { (void) g.tensor_data(*t); } catch (const std::exception&) { threw = true; }
            check(threw, "tensor_data refuses a tensor of another file");
        }
        ModelFile im;
        check(im.open(in_path, eerr) && im.load_meta(eerr) && im.register_gguf_view(eerr), "the self-contained pack opens: " + eerr);

        basalt::kernels::PleTable in_tab, ext_tab;
        std::string terr;
        check(in_tab.open(in_path, terr, basalt::kernels::PleIoOptions{}), "the in-pack table opens: " + terr);
        check(ext_tab.open(ext_path, terr, basalt::kernels::PleIoOptions{}) && ext_tab.path() == shared &&
                  ext_tab.rows() == kRows,
              "the external table opens with --ple-io direct from the shared file: " + terr);
        basalt::kernels::PleIoOptions mapped;
        mapped.mode = basalt::kernels::PleIo::Mmap;
        basalt::kernels::PleTable refused;
        check(!refused.open(ext_path, terr, mapped) && terr.find("direct or ram") != std::string::npos,
              "an unlocked mapping of an external table is refused: " + terr);
        uint32_t rows16[16];
        for (int i = 0; i < 16; ++i) rows16[i] = (uint32_t) ((i * 37 + 5) % kRows);
        std::vector<float> a(2560), b(2560);
        terr.clear();
        const bool ga = in_tab.gather_rows(rows16, 1, a.data(), terr);
        const bool gb = ext_tab.gather_rows(rows16, 1, b.data(), terr);
        check(ga && gb && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0 && a[0] != 0.0f,
              "the external table's rows equal the in-pack table's bit for bit: " + terr);
        basalt::kernels::PleIoOptions ram;
        ram.mode = basalt::kernels::PleIo::Mmap;
        ram.lock = true;
        basalt::kernels::PleTable ram_tab;
        std::vector<float> c(2560);
        const bool rok = ram_tab.open(ext_path, terr, ram) && ram_tab.gather_rows(rows16, 1, c.data(), terr);
        check(rok && std::memcmp(a.data(), c.data(), a.size() * sizeof(float)) == 0,
              "with --ple-io ram the external table reads the same rows: " + terr);

        const std::vector<std::pair<std::string, std::string>> bad = {
            {R"({"ngram":{"file":"../missing.gguf","offset":0,"bytes":8}})", "cannot be opened"},
            {R"({"ngram":{"file":"../shared.gguf","offset":192,"bytes":10881}})", "which holds"},
            {R"({"gguf":{"file":"../shared.gguf","offset":0,"bytes":8}})", "a section of the file"},
            {R"({"dense":{"file":"../shared.gguf","offset":0,"bytes":8}})", "cannot be in another file"},
            {R"({"ngram":{"file":"../shared.gguf","offset":0,"bytes":0}})", "malformed"},
            {R"({"ngram":{"offset":0,"bytes":8}})", "malformed"},
        };
        for (size_t idx = 0; idx < bad.size(); ++idx) {
            const std::string bp = write_model(sub / ("bad_ext_" + std::to_string(idx) + ".basalt"),
                {{"meta", "{" + kv + R"(,"tensors":{},"external":)" + bad[idx].first + "}"}, {"gguf", std::string(16, 'g')}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && !bm.load_meta(berr) && berr.find(bad[idx].second) != std::string::npos,
                  "a bad external section #" + std::to_string(idx) + " is refused: " + berr);
        }

        // the table far into its file, past the end of the pack: the dense loader's span checks leave it to ModelFile
        constexpr uint64_t kFar = 64ull << 20;
        {
            std::ofstream far(d.path / "far.gguf", std::ios::binary);
            far.seekp((std::streamoff) kFar);
            far << table;
        }
        const std::string arch_kv = R"("gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":48,)"
            R"("qwen4exp.embedding_length":2560,"qwen4exp.expert_count":512,"qwen4exp.expert_used_count":10,)"
            R"("qwen4exp.attention.head_count":24,"qwen4exp.attention.head_count_kv":2})";
        const std::string far_path = write_model(sub / "far.basalt",
            {{"meta", "{" + arch_kv + R"(,"tensors":{"per_layer_token_embd.weight":{"type":"Q8_0","type_id":8,)" + shape +
                          R"(,"offset":0,"section":"ngram"}},"external":{"ngram":{"file":"../far.gguf","offset":)" +
                          std::to_string(kFar) + R"(,"bytes":10880}}})"},
             {"gguf", std::string(16, 'g')}});
        ModelFile fm;
        check(fm.open(far_path, eerr) && fm.load_meta(eerr) && fm.register_gguf_view(eerr), "a far external table opens: " + eerr);
        basalt::core::WeightTable wt;
        basalt::core::NativeDense dense;
        eerr.clear();
        const bool dense_loaded = dense.load({far_path}, wt, eerr);
        check(!dense_loaded && eerr.find("no supported") != std::string::npos,
              "the dense loader passes a tensor of another file (and finds no matrix): " + eerr);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
