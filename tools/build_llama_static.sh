#!/bin/bash
# Build pinned static llama.cpp / ggml archives for Zhiyin v1.0 (`--features static-llama`).
#
# Pinned to the exact ggml-org/llama.cpp commit vendored by llama-cpp-python v0.3.38,
# matching the C-ABI structs in rust/zhiyin-lm/src/llama_sys.rs:
#   - llama_model_params   (80 bytes, LLAMA_LOAD_MODE_MMAP)
#   - llama_context_params (176 bytes)
#   - llama_batch          (56 bytes)
#
# Supported targets:
#   macos-metal   macOS arm64 static libs with embedded Metal shaders, NO BLAS/Accelerate
#   macos-cpu     macOS arm64 static libs CPU-only, NO Metal/BLAS/Accelerate
#   ios-arm64     iOS device (iphoneos) arm64 static libs CPU-only, NO Metal/BLAS/Accelerate
#   ios-sim-arm64 iOS simulator (iphonesimulator) arm64 static libs CPU-only
#   linux-x64     Linux x86_64 PIC static libs CPU-only, NO Metal/BLAS
#   linux-arm64   Linux aarch64 PIC static libs CPU-only, NO Metal/BLAS
#   all           Build all host-platform targets (Apple targets on macOS, host arch on Linux)
#
# Outputs:
#   build/llama-static/<target>/
#     libllama.a, libggml.a, libggml-base.a, libggml-cpu.a
#     (+ libggml-metal.a for macos-metal)
#
# Source cache:
#   build/cache/llama.cpp
#
# Usage:
#   tools/build_llama_static.sh macos-metal
#   tools/build_llama_static.sh macos-cpu
#   tools/build_llama_static.sh ios-arm64
#   tools/build_llama_static.sh all
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Exact commit vendored by llama-cpp-python v0.3.38 (ABI-matched to rust/zhiyin-lm/src/llama_sys.rs).
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_COMMIT="${LLAMA_COMMIT:-f5e6915c28f10330885fcb9243a93ae98d3115ab}"

SRC_DIR="${LLAMA_SRC_DIR:-$ROOT/build/cache/llama.cpp}"
BUILD_ROOT="${LLAMA_BUILD_ROOT:-$ROOT/build/cache/llama-build}"
OUT_ROOT="${LLAMA_OUT_ROOT:-$ROOT/build/llama-static}"

# Skip building llama.cpp's internal C++ vocab string/merge/regex tables
# (zhiyin-lm uses its own Rust BpeTokenizer; saves ~9-11 MiB dirty heap).
ZHIYIN_MINIMAL_VOCAB="${ZHIYIN_MINIMAL_VOCAB:-1}"

# Default to macOS 11.0 (matching Rust's aarch64-apple-darwin default) so cargo
# builds/tests link without deployment-target mismatch warnings; macOS 14+ apps
# link 11.0 objects cleanly as well.
MACOS_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET:-11.0}"
IOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET:-16.0}"

JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

usage() {
  cat >&2 <<'EOF'
Usage: tools/build_llama_static.sh <target> [target ...]

Targets:
  macos-metal    macOS arm64 static libs (CPU + embedded Metal, no BLAS/Accelerate)
  macos-cpu      macOS arm64 static libs (CPU-only, no Metal/BLAS/Accelerate)
  ios-arm64      iOS arm64 device static libs (CPU-only, no Metal/BLAS/Accelerate)
  ios-sim-arm64  iOS arm64 simulator static libs (CPU-only, no Metal/BLAS/Accelerate)
  linux-x64      Linux x86_64 PIC static libs (CPU-only, no Metal/BLAS)
  linux-arm64    Linux aarch64 PIC static libs (CPU-only, no Metal/BLAS)
  all            Build all host-platform targets (Apple on macOS, host arch on Linux)
EOF
  exit 2
}

if [ "$#" -lt 1 ]; then
  usage
fi

for cmd in git cmake; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "error: required tool '$cmd' not found in PATH" >&2
    exit 1
  fi
done

CMAKE_GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GENERATOR_ARGS=(-G Ninja)
fi

emit_minimal_vocab_patch() {
  cat <<'ZHIYIN_PATCH_EOF'
diff --git a/src/llama-vocab.cpp b/src/llama-vocab.cpp
index 20357e8..ff247b0 100644
--- a/src/llama-vocab.cpp
+++ b/src/llama-vocab.cpp
@@ -2101,6 +2101,9 @@ struct fragment_buffer_variant {
 
 struct llama_vocab::impl {
     uint32_t n_token_types = 0; // for BERT-style token types
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    uint32_t n_vocab_minimal = 0;
+#endif
 
     std::string tokenizer_model;
     std::string tokenizer_pre;
@@ -2301,8 +2304,12 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
             // read vocab size from metadata
             uint32_t n_tokens = 0;
             if (ml.get_key(LLM_KV_VOCAB_SIZE, n_tokens, false)) {
+#ifdef ZHIYIN_MINIMAL_VOCAB
+                n_vocab_minimal = n_tokens;
+#else
                 LLAMA_LOG_WARN("%s: adding %u dummy tokens\n", __func__, n_tokens);
                 id_to_token.resize(n_tokens);
+#endif
             }
 
             return;
@@ -2333,6 +2340,7 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
         } else if (tokenizer_model == "gpt2" || tokenizer_model == "hybriddna" || tokenizer_model == "whitespace") {
             type = LLAMA_VOCAB_TYPE_BPE;
 
+#ifndef ZHIYIN_MINIMAL_VOCAB
             // Kimi-K2 uses custom tokenization without traditional BPE merges
             const bool is_kimi_k2 = (tokenizer_pre == "kimi-k2");
 
@@ -2344,6 +2352,7 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
                 // Kimi-K2 doesn't need merges, skip
                 LLAMA_LOG_INFO("%s: Kimi-K2 tokenizer detected, skipping BPE merges\n", __func__);
             }
+#endif
 
             // default special tokens
             special_bos_id  = 11;
@@ -2363,6 +2372,7 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
             special_pad_id  = 0;
             special_mask_id = LLAMA_TOKEN_NULL;
 
+#ifndef ZHIYIN_MINIMAL_VOCAB
             const int precompiled_charsmap_keyidx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_PRECOMPILED_CHARSMAP).c_str());
             if (precompiled_charsmap_keyidx != -1) {
                 if (gguf_get_kv_type(ctx, precompiled_charsmap_keyidx) != GGUF_TYPE_ARRAY) {
@@ -2395,6 +2405,7 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
                 }
 #endif
             }
+#endif
         } else if (tokenizer_model == "rwkv") {
             type = LLAMA_VOCAB_TYPE_RWKV;
 
@@ -2427,10 +2438,12 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
         } else if (tokenizer_model == "gemma4") {
             type = LLAMA_VOCAB_TYPE_BPE;
 
+#ifndef ZHIYIN_MINIMAL_VOCAB
             // read bpe merges and populate bpe ranks
             if (!load_bpe_ranks(ctx, kv)) {
                 throw std::runtime_error("cannot find tokenizer merges in model file\n");
             }
+#endif
 
             // default special tokens (to be read from GGUF)
             special_bos_id  = LLAMA_TOKEN_NULL;
@@ -2817,6 +2830,137 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
 
     const uint32_t n_tokens = gguf_get_arr_n(ctx, token_idx);
 
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    // Zhiyin uses its own Rust BpeTokenizer, so skip allocating id_to_token,
+    // token_to_id, bpe_ranks, cache_token_to_piece, and C++ regex objects.
+    // Keep only n_vocab and GGUF KV special token IDs/flags needed by inference.
+    n_vocab_minimal = n_tokens;
+    linefeed_id     = LLAMA_TOKEN_NULL;
+
+    {
+        const std::vector<std::pair<enum llm_kv, int32_t &>> special_token_types = {
+            { LLM_KV_TOKENIZER_BOS_ID,     special_bos_id     },
+            { LLM_KV_TOKENIZER_EOS_ID,     special_eos_id     },
+            { LLM_KV_TOKENIZER_EOT_ID,     special_eot_id     },
+            { LLM_KV_TOKENIZER_EOM_ID,     special_eom_id     },
+            { LLM_KV_TOKENIZER_UNK_ID,     special_unk_id     },
+            { LLM_KV_TOKENIZER_SEP_ID,     special_sep_id     },
+            { LLM_KV_TOKENIZER_PAD_ID,     special_pad_id     },
+            { LLM_KV_TOKENIZER_MASK_ID,    special_mask_id    },
+            { LLM_KV_TOKENIZER_FIM_PRE_ID, special_fim_pre_id },
+            { LLM_KV_TOKENIZER_FIM_SUF_ID, special_fim_suf_id },
+            { LLM_KV_TOKENIZER_FIM_MID_ID, special_fim_mid_id },
+            { LLM_KV_TOKENIZER_FIM_PAD_ID, special_fim_pad_id },
+            { LLM_KV_TOKENIZER_FIM_REP_ID, special_fim_rep_id },
+            { LLM_KV_TOKENIZER_FIM_SEP_ID, special_fim_sep_id },
+
+            // deprecated
+            { LLM_KV_TOKENIZER_PREFIX_ID, special_fim_pre_id },
+            { LLM_KV_TOKENIZER_SUFFIX_ID, special_fim_suf_id },
+            { LLM_KV_TOKENIZER_MIDDLE_ID, special_fim_mid_id },
+        };
+
+        for (const auto & it : special_token_types) {
+            const std::string & key = kv(std::get<0>(it));
+            int32_t & id = std::get<1>(it);
+
+            if (id >= 0 && static_cast<uint32_t>(id) >= n_tokens) {
+                LLAMA_LOG_WARN("%s: default special token '%s' = %d out of vocab range, disabling\n",
+                    __func__, key.c_str(), id);
+                id = LLAMA_TOKEN_NULL;
+            }
+
+            uint32_t new_id;
+            if (!ml.get_key(std::get<0>(it), new_id, false)) {
+                continue;
+            }
+            if (new_id >= n_tokens) {
+                LLAMA_LOG_WARN("%s: bad special token: '%s' = %u, using default id %d\n",
+                    __func__, key.c_str(), new_id, id);
+            } else {
+                id = new_id;
+            }
+        }
+
+        {
+            bool temp = true;
+
+            if (ml.get_key(LLM_KV_TOKENIZER_ADD_BOS, temp, false)) {
+                add_bos = temp;
+            }
+            if (ml.get_key(LLM_KV_TOKENIZER_ADD_EOS, temp, false)) {
+                add_eos = temp;
+            }
+            if (ml.get_key(LLM_KV_TOKENIZER_ADD_SEP, temp, false)) {
+                add_sep = temp;
+            }
+            if (ml.get_key(LLM_KV_TOKENIZER_DNA_AUTO_TAGS, temp, false)) {
+                dna_auto_tags = temp;
+            }
+
+            if (pre_type == LLAMA_VOCAB_PRE_TYPE_GEMMA4 && !add_bos) {
+                add_bos = true;
+                LLAMA_LOG_WARN("%s: override '%s' to 'true' for Gemma4\n", __func__, kv(LLM_KV_TOKENIZER_ADD_BOS).c_str());
+            }
+        }
+
+        ml.get_key(LLM_KV_TOKENIZER_NORMALIZER_NFC, normalizer_opts.nfc, false);
+        ml.get_key(LLM_KV_TOKENIZER_NORMALIZER_LOWERCASE, normalizer_opts.lowercase, false);
+        normalizer_opts.strip_accents = normalizer_opts.lowercase;
+        ml.get_key(LLM_KV_TOKENIZER_NORMALIZER_STRIP_ACCENTS, normalizer_opts.strip_accents, false);
+
+        {
+            std::string scheme;
+            if (ml.get_key(LLM_KV_TOKENIZER_METASPACE_PREPEND_SCHEME, scheme, false)) {
+                if (scheme == "never") {
+                    metaspace_prepend_scheme = LLAMA_METASPACE_PREPEND_SCHEME_NEVER;
+                } else if (scheme == "first") {
+                    metaspace_prepend_scheme = LLAMA_METASPACE_PREPEND_SCHEME_FIRST;
+                } else if (scheme == "always") {
+                    metaspace_prepend_scheme = LLAMA_METASPACE_PREPEND_SCHEME_ALWAYS;
+                } else {
+                    throw std::runtime_error(format("unknown metaspace prepend_scheme: '%s'", scheme.c_str()));
+                }
+                if (type == LLAMA_VOCAB_TYPE_BPE && metaspace_prepend_scheme == LLAMA_METASPACE_PREPEND_SCHEME_ALWAYS) {
+                    throw std::runtime_error("metaspace prepend_scheme 'always' is not supported for BPE vocab");
+                }
+            }
+        }
+
+        {
+            const int suppress_idx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_SUPPRESS_TOKENS).c_str());
+            if (suppress_idx != -1) {
+                if (gguf_get_kv_type(ctx, suppress_idx) != GGUF_TYPE_ARRAY ||
+                    gguf_get_arr_type(ctx, suppress_idx) != GGUF_TYPE_INT32) {
+                    throw std::runtime_error(format("invalid gguf type for %s", kv(LLM_KV_TOKENIZER_SUPPRESS_TOKENS).c_str()));
+                }
+                const int n = gguf_get_arr_n(ctx, suppress_idx);
+                const int32_t * data = (const int32_t *) gguf_get_arr_data(ctx, suppress_idx);
+                suppress_tokens.reserve(n);
+                for (int i = 0; i < n; ++i) {
+                    const int32_t id = data[i];
+                    if (id >= 0 && static_cast<uint32_t>(id) < n_tokens) {
+                        suppress_tokens.push_back(id);
+                    }
+                }
+            }
+        }
+
+        special_eog_ids.clear();
+        for (llama_token tid : {
+                special_eos_id,
+                special_eot_id,
+                special_eom_id,
+                special_fim_pad_id,
+                special_fim_rep_id,
+                special_fim_sep_id,
+        }) {
+            if (tid != LLAMA_TOKEN_NULL && tid >= 0 && static_cast<uint32_t>(tid) < n_tokens) {
+                special_eog_ids.insert(tid);
+            }
+        }
+    }
+#else
     const float * scores = nullptr;
     const int * iscores = nullptr;
     const int score_idx = gguf_find_key(ctx, kv(LLM_KV_TOKENIZER_SCORES).c_str());
@@ -3521,6 +3665,7 @@ void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
             }
         }
     }
+#endif
 }
 
 enum llama_vocab_type llama_vocab::impl::get_type() const {
@@ -3544,32 +3689,62 @@ std::string llama_vocab::impl::type_name() const{
 
 bool llama_vocab::impl::is_normal(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return false;
+#else
     return id_to_token[id].attr & LLAMA_TOKEN_ATTR_NORMAL;
+#endif
 }
 
 bool llama_vocab::impl::is_unknown(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return false;
+#else
     return id_to_token[id].attr & LLAMA_TOKEN_ATTR_UNKNOWN;
+#endif
 }
 
 bool llama_vocab::impl::is_control(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return false;
+#else
     return id_to_token[id].attr & LLAMA_TOKEN_ATTR_CONTROL;
+#endif
 }
 
 bool llama_vocab::impl::is_byte(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return false;
+#else
     return id_to_token[id].attr & LLAMA_TOKEN_ATTR_BYTE;
+#endif
 }
 
 bool llama_vocab::impl::is_user_defined(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return false;
+#else
     return id_to_token[id].attr & LLAMA_TOKEN_ATTR_USER_DEFINED;
+#endif
 }
 
 bool llama_vocab::impl::is_unused(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return false;
+#else
     return id_to_token[id].attr & LLAMA_TOKEN_ATTR_UNUSED;
+#endif
 }
 
 bool llama_vocab::impl::is_eog(llama_token id) const {
@@ -3601,7 +3776,12 @@ uint8_t llama_vocab::impl::token_to_byte(llama_token id) const {
 
 llama_token_attr llama_vocab::impl::token_get_attr(llama_token id) const {
     GGML_ASSERT(type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return LLAMA_TOKEN_ATTR_UNDEFINED;
+#else
     return id_to_token.at(id).attr;
+#endif
 }
 
 void llama_vocab::impl::init_tokenizer(enum llama_vocab_type type) {
@@ -4205,7 +4385,13 @@ int32_t llama_vocab::impl::token_to_piece(llama_token token, char * buf, int32_t
 }
 
 const std::string & llama_vocab::impl::token_to_piece(llama_token token) const {
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    static const std::string empty;
+    GGML_UNUSED(token);
+    return empty;
+#else
     return cache_token_to_piece.at(token);
+#endif
 }
 
 int32_t llama_vocab::impl::detokenize(
@@ -4328,6 +4514,19 @@ int32_t llama_vocab::impl::detokenize(
 }
 
 void llama_vocab::impl::print_info() const {
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    LLAMA_LOG_INFO("%s: vocab type            = %s (minimal)\n", __func__, type_name().c_str());
+    LLAMA_LOG_INFO("%s: n_vocab               = %u\n",           __func__, vocab.n_tokens());
+
+    if (special_bos_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: BOS token             = %d\n", __func__, special_bos_id  ); }
+    if (special_eos_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: EOS token             = %d\n", __func__, special_eos_id  ); }
+    if (special_eot_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: EOT token             = %d\n", __func__, special_eot_id  ); }
+    if (special_eom_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: EOM token             = %d\n", __func__, special_eom_id  ); }
+    if (special_unk_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: UNK token             = %d\n", __func__, special_unk_id  ); }
+    if (special_sep_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: SEP token             = %d\n", __func__, special_sep_id  ); }
+    if (special_pad_id  != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: PAD token             = %d\n", __func__, special_pad_id  ); }
+    if (special_mask_id != LLAMA_TOKEN_NULL)    { LLAMA_LOG_INFO( "%s: MASK token            = %d\n", __func__, special_mask_id ); }
+#else
     LLAMA_LOG_INFO("%s: vocab type            = %s\n",     __func__, type_name().c_str());
     LLAMA_LOG_INFO("%s: n_vocab               = %u\n",     __func__, vocab.n_tokens());
     LLAMA_LOG_INFO("%s: n_merges              = %u\n",     __func__, (uint32_t) bpe_ranks.size());
@@ -4356,6 +4555,7 @@ void llama_vocab::impl::print_info() const {
     }
 
     LLAMA_LOG_INFO("%s: max token length      = %d\n", __func__, max_token_len);
+#endif
 }
 
 llama_vocab::llama_vocab() : pimpl(new impl(*this)) {
@@ -4384,7 +4584,11 @@ enum llama_vocab_pre_type llama_vocab::get_pre_type() const {
 }
 
 uint32_t llama_vocab::n_tokens() const {
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    return pimpl->n_vocab_minimal;
+#else
     return (uint32_t) pimpl->id_to_token.size();
+#endif
 }
 
 uint32_t llama_vocab::n_token_types() const {
@@ -4477,12 +4681,22 @@ const llama_vocab::token_data & llama_vocab::get_token_data(llama_token id) cons
 
 const char * llama_vocab::token_get_text(llama_token id) const {
     GGML_ASSERT(pimpl->type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return "";
+#else
     return pimpl->id_to_token.at(id).text.c_str();
+#endif
 }
 
 float llama_vocab::token_get_score(llama_token id) const {
     GGML_ASSERT(pimpl->type != LLAMA_VOCAB_TYPE_NONE);
+#ifdef ZHIYIN_MINIMAL_VOCAB
+    GGML_UNUSED(id);
+    return 0.0f;
+#else
     return pimpl->id_to_token.at(id).score;
+#endif
 }
 
 llama_token_attr llama_vocab::token_get_attr(llama_token id) const {
ZHIYIN_PATCH_EOF
}

apply_zhiyin_patches() {
  local dirty
  dirty="$(git -C "$SRC_DIR" diff --name-only 2>/dev/null || true)"
  if [ "$dirty" = "src/llama-vocab.cpp" ] && emit_minimal_vocab_patch | git -C "$SRC_DIR" apply --reverse --check 2>/dev/null; then
    echo "[llama-static] Minimal-vocab patch already applied in $SRC_DIR"
    return
  fi

  # Reset tracked files to clean pinned commit before applying the version-pinned patch.
  git -C "$SRC_DIR" checkout -- .
  echo "[llama-static] Applying Zhiyin minimal-vocab patch to $SRC_DIR/src/llama-vocab.cpp"
  emit_minimal_vocab_patch | git -C "$SRC_DIR" apply --whitespace=nowarn -
}

ensure_source() {
  mkdir -p "$(dirname "$SRC_DIR")"
  if [ ! -d "$SRC_DIR/.git" ]; then
    echo "[llama-static] Cloning llama.cpp @ ${LLAMA_COMMIT} into $SRC_DIR"
    mkdir -p "$SRC_DIR"
    git -C "$SRC_DIR" init -q
    git -C "$SRC_DIR" remote add origin "$LLAMA_REPO"
    git -C "$SRC_DIR" fetch --depth 1 origin "$LLAMA_COMMIT"
    git -C "$SRC_DIR" checkout --detach -q "$LLAMA_COMMIT"
  else
    local current_head
    current_head="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
    if [ "$current_head" != "$LLAMA_COMMIT" ]; then
      echo "[llama-static] Updating cached llama.cpp to ${LLAMA_COMMIT}"
      git -C "$SRC_DIR" reset --hard -q
      git -C "$SRC_DIR" remote set-url origin "$LLAMA_REPO"
      git -C "$SRC_DIR" fetch --depth 1 origin "$LLAMA_COMMIT"
      git -C "$SRC_DIR" checkout --detach -q "$LLAMA_COMMIT"
    else
      echo "[llama-static] Using cached llama.cpp @ ${LLAMA_COMMIT}"
    fi
  fi
  apply_zhiyin_patches
}

find_archive() {
  local build_dir="$1"
  local name="$2"
  local found
  found="$(find "$build_dir" -type f -name "$name" | head -n 1)"
  if [ -z "$found" ] || [ ! -f "$found" ]; then
    echo "error: expected archive $name not found in $build_dir" >&2
    exit 1
  fi
  printf '%s\n' "$found"
}

build_target() {
  local target="$1"
  local bdir="$BUILD_ROOT/$target"
  local odir="$OUT_ROOT/$target"

  local -a cmake_args=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DBUILD_SHARED_LIBS=OFF
    -DGGML_BLAS=OFF
    -DGGML_ACCELERATE=OFF
    -DGGML_OPENMP=OFF
    -DGGML_NATIVE=OFF
    -DGGML_BUILD_TESTS=OFF
    -DGGML_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_BUILD_TOOLS=OFF
    -DLLAMA_BUILD_COMMON=OFF
    -DLLAMA_BUILD_APP=OFF
    -DLLAMA_CURL=OFF
    -DLLAMA_OPENSSL=OFF
  )

  local -a build_targets=(llama ggml ggml-base ggml-cpu)
  local -a expected_libs=(libllama.a libggml.a libggml-base.a libggml-cpu.a)
  local -a build_info=()
  local cxx_flags=""

  if [ "$ZHIYIN_MINIMAL_VOCAB" = "1" ]; then
    cxx_flags="-DZHIYIN_MINIMAL_VOCAB=1"
    build_info+=("vocab=minimal")
  fi

  case "$target" in
    macos-metal)
      cmake_args+=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=ON
        -DGGML_METAL_EMBED_LIBRARY=ON
      )
      # ggml's registry would start Metal in every process that loads a model,
      # even on the CPU: ~70 MiB, and ~12 s of shaders until macOS has them
      # cached. Without this define it leaves Metal out, and zhiyin-lm
      # registers it when it is asked for.
      cxx_flags="${cxx_flags:+$cxx_flags }-UGGML_USE_METAL"
      build_info+=("metal_registration=on-demand")
      build_targets+=(ggml-metal)
      expected_libs+=(libggml-metal.a)
      ;;
    macos-cpu)
      cmake_args+=(
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=OFF
      )
      ;;
    ios-arm64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_SYSROOT=iphoneos
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$IOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=OFF
      )
      ;;
    ios-sim-arm64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=iOS
        -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_SYSROOT=iphonesimulator
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$IOS_DEPLOYMENT_TARGET"
        -DGGML_METAL=OFF
      )
      ;;
    linux-x64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=Linux
        -DCMAKE_SYSTEM_PROCESSOR=x86_64
        -DGGML_METAL=OFF
      )
      ;;
    linux-arm64)
      cmake_args+=(
        -DCMAKE_SYSTEM_NAME=Linux
        -DCMAKE_SYSTEM_PROCESSOR=aarch64
        -DGGML_METAL=OFF
      )
      ;;
    *)
      echo "error: unknown target '$target'" >&2
      usage
      ;;
  esac

  if [ -n "$cxx_flags" ]; then
    cmake_args+=("-DCMAKE_CXX_FLAGS=$cxx_flags")
  fi

  local wanted_gen="Unix Makefiles"
  if [ "${#CMAKE_GENERATOR_ARGS[@]}" -gt 0 ]; then
    wanted_gen="Ninja"
  fi
  local stamp_file="$bdir/.zhiyin-cmake-stamp"
  local want_stamp="${target}|${wanted_gen}|minimal_vocab=${ZHIYIN_MINIMAL_VOCAB}"
  if [ -f "$bdir/CMakeCache.txt" ]; then
    local cached_gen cached_stamp
    cached_gen="$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$bdir/CMakeCache.txt" | head -n 1 || true)"
    cached_stamp="$(cat "$stamp_file" 2>/dev/null || true)"
    if [ "$cached_gen" != "$wanted_gen" ] || [ "$cached_stamp" != "$want_stamp" ]; then
      echo "[llama-static] Removing stale CMake cache in $bdir (generator/target changed)"
      rm -rf "$bdir/CMakeCache.txt" "$bdir/CMakeFiles"
    fi
  fi

  echo "[llama-static] Configuring target=$target in $bdir"
  mkdir -p "$bdir"
  printf '%s\n' "$want_stamp" > "$stamp_file"
  # ${a[@]+...}: an empty array is "unbound" to macOS's bash 3.2 under set -u.
  cmake -S "$SRC_DIR" -B "$bdir" ${CMAKE_GENERATOR_ARGS[@]+"${CMAKE_GENERATOR_ARGS[@]}"} "${cmake_args[@]}"

  echo "[llama-static] Building target=$target (${build_targets[*]}, -j $JOBS)"
  cmake --build "$bdir" --config Release --target "${build_targets[@]}" -j "$JOBS"

  rm -rf "$odir"
  mkdir -p "$odir"
  for lib in "${expected_libs[@]}"; do
    local src_lib
    src_lib="$(find_archive "$bdir" "$lib")"
    cp -f "$src_lib" "$odir/$lib"
  done

  {
    echo "target=$target"
    echo "commit=$LLAMA_COMMIT"
    echo "repo=$LLAMA_REPO"
    echo "libs=${expected_libs[*]}"
    # (bash 3.2 calls an empty array unbound.)
    [ "${#build_info[@]}" -eq 0 ] || printf '%s\n' "${build_info[@]}"
  } > "$odir/BUILD_INFO.txt"

  echo "[llama-static] Installed static archives into $odir:"
  ls -lh "$odir"/*.a
}

ensure_source

TARGETS=()
for arg in "$@"; do
  if [ "$arg" = "all" ]; then
    case "$(uname -s)" in
      Darwin)
        TARGETS+=(macos-metal macos-cpu ios-arm64 ios-sim-arm64)
        ;;
      Linux)
        case "$(uname -m)" in
          aarch64|arm64) TARGETS+=(linux-arm64) ;;
          *) TARGETS+=(linux-x64) ;;
        esac
        ;;
      *)
        echo "error: 'all' is only supported on macOS and Linux; specify a target explicitly" >&2
        exit 1
        ;;
    esac
  else
    TARGETS+=("$arg")
  fi
done

for t in "${TARGETS[@]}"; do
  build_target "$t"
done
