// Qwen4-only C API for native Windows inkling.dll (skips Inkling 2 Mini kernels for fast AOT build).
// Supports native Qwen4 MTP, DFlash2 block-diffusion drafter, and cascaded DMTP (MTP + DFlash2).
#include "device.h"
#include "dflash2.h"
#include "gguf_file.h"
#include "qwen4.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Handle {
    sycl::queue q;
    std::unique_ptr<ink::qwen4::Model> q4m;
    std::unique_ptr<ink::qwen4::Engine> q4;
    std::unique_ptr<ink::Dflash2Model> dflash2_model;
    std::unique_ptr<ink::Dflash2Engine> dflash2;
    std::map<int, ink::Dflash2Engine::Snapshot> dflash2_snaps;
};

struct CostTimer {
    ink::Dflash2Engine * d;
    int n;
    int pos;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~CostTimer() {
        if (!d || n > 8) return;
        const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        d->note_cost(n == 1 ? ink::Dflash2Engine::STEP : n == 2 ? ink::Dflash2Engine::CHECK2
                     : n <= 4 ? ink::Dflash2Engine::CHECK4 : ink::Dflash2Engine::CHECK8, ms, pos);
    }
};

ink::Dflash2Target make_q4_target(const ink::qwen4::Model & m) {
    ink::Dflash2Target t;
    t.embd_p = m.tok_embd.p;
    t.embd_rb = m.tok_embd.row_bytes;
    t.embd_type = m.tok_embd.type;
    t.tok_norm = nullptr;  // Qwen4 has no token_embd_norm
    t.out_p = m.output.p;
    t.out_a = m.output.aux;
    t.out_a2 = m.output.aux2;
    t.out_rb = m.output.row_bytes;
    t.out_arb = m.output.arb;
    t.out_arb2 = m.output.arb2;
    t.out_ktype = m.output.ktype;
    t.n_embd = m.hp.n_embd;
    t.n_vocab = m.hp.n_vocab;
    t.eps = m.hp.eps;
    return t;
}

thread_local std::string g_error;

template <typename F> int guarded(F && f) {
    try {
        return f();
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}

}  // namespace

#ifdef _WIN32
#define INK_API __declspec(dllexport)
#else
#define INK_API
#endif

extern "C" {

INK_API const char * ink_error() { return g_error.c_str(); }

INK_API void * ink_open(const char * path, int n_ctx, int prompt_chunk, int kv_bits) {
    try {
        auto h = std::make_unique<Handle>();
        {
            ink::GgufFile f(path);
            if (!f.find("general.architecture") || f.get("general.architecture").s != "qwen4exp")
                throw std::runtime_error("this native Windows build is Qwen4-only (expected qwen4exp GGUF)");
        }
        h->q = ink::make_queue();
        h->q4m = std::make_unique<ink::qwen4::Model>(h->q, path);
        h->q4 = std::make_unique<ink::qwen4::Engine>(h->q, *h->q4m, n_ctx, prompt_chunk, kv_bits == 8 || kv_bits == 4 ? kv_bits : 16);
        return h.release();
    } catch (const std::exception & e) {
        g_error = e.what();
        return nullptr;
    }
}

INK_API void ink_close(void * hp) { delete (Handle *) hp; }

INK_API int ink_n_vocab(void * hp) { return ((Handle *) hp)->q4->hp().n_vocab; }
INK_API int ink_chunk(void * hp) { return ((Handle *) hp)->q4->batch_cap(); }
INK_API int ink_arch(void * hp) { (void) hp; return 1; }

INK_API int ink_mtp_draft(void * hp, int32_t token, int pos, int k, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4->has_mtp()) throw std::runtime_error("no MTP drafter in this model");
        const auto d = h->q4->draft(token, pos, k);
        for (size_t i = 0; i < d.size(); ++i) out_toks[i] = d[i];
        return (int) d.size();
    });
}

INK_API int ink_free_mb(void * hp) { return (int) (ink::describe(((Handle *) hp)->q.get_device()).free_bytes >> 20); }
INK_API int ink_max_check(void * hp) { return ((Handle *) hp)->q4->spec_max(); }

INK_API int ink_verify(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), n, pos0};
        const auto & l = h->q4->verify(std::vector<int32_t>(toks, toks + n), pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

INK_API int ink_verify_argmax(void * hp, const int32_t * toks, int n, int pos0, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), n, pos0};
        const auto out = h->q4->verify_argmax(std::vector<int32_t>(toks, toks + n), pos0);
        if (out_toks) std::memcpy(out_toks, out.data(), out.size() * sizeof(int32_t));
        return 0;
    });
}

INK_API int ink_draft(void * hp, int32_t token, int pos, int n_pass, float * logits) {
    (void) hp; (void) token; (void) pos; (void) n_pass; (void) logits;
    g_error = "early-exit drafts are an Inkling feature";
    return -1;
}

INK_API int ink_commit(void * hp, int keep) {
    return guarded([&] { ((Handle *) hp)->q4->commit(keep); return 0; });
}

INK_API int ink_dspark_open(void * hp, const char * path) { (void) hp; (void) path; g_error = "DSpark is Inkling-only"; return -1; }
INK_API int ink_dspark_inject(void * hp, int n, int pos0) { (void) hp; (void) n; (void) pos0; return 0; }
INK_API int ink_dspark_draft_greedy(void * hp, int32_t last_tok, int pos0, int k, int32_t * out_toks) { (void) hp; (void) last_tok; (void) pos0; (void) k; (void) out_toks; return -1; }
INK_API int ink_dspark_backbone(void * hp, int32_t last_tok, int pos0, int k) { (void) hp; (void) last_tok; (void) pos0; (void) k; return -1; }
INK_API int ink_dspark_markov_step(void * hp, int slot, int32_t prev_tok, float * out_logits) { (void) hp; (void) slot; (void) prev_tok; (void) out_logits; return -1; }

INK_API int ink_prefill(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const auto & l = h->q4->prefill(std::vector<int32_t>(toks, toks + n), pos0);
        if (logits) std::memcpy(logits, l.data(), (size_t) h->q4->hp().n_vocab * sizeof(float));
        return 0;
    });
}

INK_API int ink_step(void * hp, int32_t tok, int pos, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), 1, pos};
        const auto & l = h->q4->step(tok, pos);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

INK_API int ink_step_argmax(void * hp, int32_t tok, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), 1, pos};
        return (int) h->q4->step_argmax(tok, pos);
    });
}

INK_API int ink_step_sample(void * hp, int32_t tok, int pos, float temp, uint64_t seed) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), 1, pos};
        return (int) h->q4->step_sample(tok, pos, temp, seed);
    });
}

INK_API int ink_verify_sample(void * hp, const int32_t * toks, int n, int pos0, float temp, uint64_t seed, int32_t * next) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        CostTimer ct{h->dflash2.get(), n, pos0};
        const auto r = h->q4->verify_sample(std::vector<int32_t>(toks, toks + n), pos0, temp, seed);
        *next = r[1];
        return r[0];
    });
}

INK_API int ink_dflash2_open(void * hp, const char * dir) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const ink::Dflash2Target tgt = make_q4_target(*h->q4m);
        try {
            h->dflash2_model = std::make_unique<ink::Dflash2Model>(h->q, dir, tgt);
            h->dflash2 = std::make_unique<ink::Dflash2Engine>(h->q, tgt, *h->dflash2_model);
        } catch (...) {
            h->dflash2.reset();
            h->dflash2_model.reset();
            throw;
        }
        const int hz = ink::dflash2_tap_horizon(h->dflash2->hp().window);
        h->q4->enable_taps(h->dflash2_model->hp.target_layers,
                           [d = h->dflash2.get(), hz](const float * feats, int cap, int n, int pos0, int end) {
                               if (pos0 + n + hz > end) d->inject(feats, cap, n, pos0);
                           },
                           hz);
        return (int) (h->dflash2_model->weight_bytes >> 20);
    });
}

INK_API int ink_dflash2_inject(void * hp, int n, int pos0) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->dflash2 && h->q4->tap_feats()) {
            h->dflash2->note_kept(n - 1);
            h->dflash2->inject(h->q4->tap_feats(), h->q4->tap_cap(), n, pos0);
        }
        return 0;
    });
}

INK_API int ink_dflash2_draft(void * hp, int32_t last_tok, int pos, int max_k, const int32_t * recent, int n_recent, int32_t * out_toks,
                              float * out_conf) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->dflash2) throw std::runtime_error("dflash2 not open");
        const int avail = h->dflash2->next_draft(last_tok, pos, recent, n_recent, out_toks);
        if (out_conf) std::memcpy(out_conf, h->dflash2->last_conf(), 7 * sizeof(float));
        const int k = avail > 0 ? h->dflash2->pick(std::min(max_k, avail), pos) : 0;
        if (avail > 0) h->dflash2->note_pick(k);
        return k;
    });
}

// Raw fixed-k DFlash2 draft (bypasses adaptive pick/backoff for clean benchmarking and fixed-k serving).
INK_API int ink_dflash2_draft_raw(void * hp, int32_t last_tok, int pos, int k, int32_t * out_toks, float * out_conf) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->dflash2) throw std::runtime_error("dflash2 not open");
        h->dflash2->draft(last_tok, pos, k, out_toks);
        if (out_conf) std::memcpy(out_conf, h->dflash2->last_conf(), (size_t) k * sizeof(float));
        return k;
    });
}

// DMTP cascaded draft: native Qwen4 MTP predicts slot 1 (mtp1), then DFlash2 predicts slots 2..k in parallel conditioned on mtp1.
INK_API int ink_dmtp_draft(void * hp, int32_t last_tok, int pos, int k, int32_t * out_toks, float * out_conf) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->dflash2) throw std::runtime_error("dflash2 not open");
        if (!h->q4->has_mtp()) throw std::runtime_error("no MTP drafter in this model");
        const auto m = h->q4->draft(last_tok, pos, 1);
        const int32_t mtp1 = m[0];
        h->dflash2->draft_dmtp(last_tok, mtp1, pos, k, out_toks);
        if (out_conf) std::memcpy(out_conf, h->dflash2->last_conf(), (size_t) k * sizeof(float));
        return k;
    });
}

INK_API int ink_save(void * hp, int id, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (pos != (int) h->q4->restore_pos_probe()) throw std::runtime_error("qwen4: snapshots are taken at the end of the sequence");
        h->q4->save(id);
        if (h->dflash2) h->dflash2->save(h->dflash2_snaps[id], pos);
        return 0;
    });
}

INK_API int ink_restore(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const int p = h->q4->restore(id);
        if (p >= 0 && h->dflash2) {
            auto dit = h->dflash2_snaps.find(id);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2->restore(dit->second);
            else h->dflash2->forget();
        }
        return p;
    });
}

INK_API int ink_stash(void * hp, int src, int dst) {
    (void) hp; (void) src; (void) dst;
    g_error = "qwen4: stashing conversations is not implemented";
    return -1;
}

INK_API int ink_drop(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->q4->drop(id);
        h->dflash2_snaps.erase(id);
        return 0;
    });
}

INK_API int ink_q4_reset(void * hp) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->q4->reset();
        if (h->dflash2) h->dflash2->forget();
        return 0;
    });
}

INK_API int ink_q4_set_tap_mode(void * hp, int mode) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->q4->set_tap_mode(mode);
        if (h->dflash2) h->dflash2->forget();
        return 0;
    });
}

INK_API int ink_q4_set_topk(void * hp, int topk, int calib) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->q4->set_topk(topk, calib);
        return 0;
    });
}

}  // extern "C"
