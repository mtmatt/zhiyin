# Third-party notices

知音 (Zhiyin) is MIT-licensed (see `LICENSE`). The installed app also
carries the following works, each under its own terms. The full license text
of every Python package is in its `*.dist-info` folder under
`Contents/Resources/python/lib/python3.12/site-packages/`, and Python's own in
`Contents/Resources/python/lib/python3.12/LICENSE.txt`.

## Data

- **McBopomofo lexicon** (`data/mcbopomofo/`: `BPMFBase.txt`,
  `BPMFMappings.txt`, `phrase.occ`), from
  <https://github.com/openvanilla/McBopomofo>, by the OpenVanilla project and
  the McBopomofo contributors. MIT License; its text and copyright notice are
  in `data/mcbopomofo/LICENSE.txt`.
- **Word list, word counts and character n-gram table derived from PTT**
  (`data/corpora/ptt/`: `lexicon.txt`, `counts.occ`, `char3.pkl`, in the Mac app packed as `char3.npz`), built by
  `tools/modern_corpus.py` from the dataset
  [yuhuanstudio/PTT-pretrain-zhtw](https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw)
  (revision `3b42347ee67a350a2109e3416c896c4700eeaa9d`), posts from PTT
  (<https://www.ptt.cc>). They hold no post text: words and their readings,
  how often words occur, and how often each run of up to three characters
  occurs. The dataset's card lists the Apache-2.0 license; the posts'
  copyright stays with their PTT authors, and the dataset's publisher asks
  that it be used for academic research and personal study only, not
  commercially. 知音 is free and non-commercial.

- **Optional domain packs** (`packs/acg/`, `packs/medical/`, `packs/taiwan_local/`), built reproducibly by `tools/fetch_pack_sources.py` and `tools/build_packs.py` from public open data:
  - **Taiwan FDA (TFDA) Open Data dataset #36** (All Licensed Drugs in Taiwan, <https://data.fda.gov.tw/data/opendata/export/36/json>), released by the Taiwan Food and Drug Administration, Ministry of Health and Welfare under the **Open Government Data License, version 1.0 (OGDL-1.0)** (<https://data.gov.tw/license>).
  - **Chinese Wikipedia** (`zh.wikipedia.org`, `variant=zh-tw`), by Wikipedia contributors, licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** (<https://creativecommons.org/licenses/by-sa/4.0/>); only short proper nouns and terminology titles (no article prose) are extracted and annotated with Taiwanese Zhuyin readings.

## Language model

- **Zhiyin 1 Motif 0.1B** (`data/models/zhiyin-1-motif-0.1b-mlx-8bit/` on macOS,
  `data/models/zhiyin-1-motif-0.1b-q8_0.gguf` on Linux and Windows), Copyright
  (c) 2026 mtmatt, licensed under the **GNU General Public License v3.0 or
  later (`GPL-3.0-or-later`)**; 知音's own source code remains MIT-licensed.
  The full text, the Corresponding Source and the upstream notices are in the
  model's `LICENSE` beside it (`release/MODEL_LICENSE.txt` in the source
  repository). Corresponding Source, tagged `v0.2.1`: the unquantized `bf16`
  weights at <https://huggingface.co/mtmattqq/Zhiyin-1-Motif-0.1B/tree/v0.2.1>,
  and the pruning, distillation, checkpoint-averaging and quantization scripts
  (`colab/reranker_01b.py`, `tools/merge_checkpoints.py`,
  `tools/quantize_mlx.py`, `tools/quantize_gguf.py`) at
  <https://github.com/mtmatt/zhiyin/tree/v0.2.1>.
  Upstream attribution: derived via structured pruning and knowledge
  distillation from Alibaba Cloud's **Qwen3-0.6B-Base**
  (<https://huggingface.co/Qwen/Qwen3-0.6B-Base>) and **Qwen3-4B-Base**
  (<https://huggingface.co/Qwen/Qwen3-4B-Base>), Copyright 2024 Alibaba Cloud,
  under the Apache License 2.0 (modified: vocabulary pruned to a
  32,768-token Traditional Chinese + ASCII BPE subset with `<|commit|>`, layers
  pruned to 12, distilled and fine-tuned on Taiwanese text and Zhuyin
  confusion sets, two fine-tuned checkpoints averaged, and quantized to 8-bit
  MLX or GGUF Q8_0). The training text includes, among others, the PTT
  training split noted above, Wikipedia and Taiwanese web prose; the model
  card on Hugging Face lists every dataset.

## Python and packages

- **CPython 3.12**, Python Software Foundation License, from the
  [python-build-standalone](https://github.com/astral-sh/python-build-standalone)
  builds (BSD-3-Clause build scripts; the libraries they link, such as
  OpenSSL (Apache-2.0), SQLite (public domain), zlib, bzip2, xz, libffi
  and expat, under their own permissive licenses, listed in that project).

| Package                                                     | License                      |
| ----------------------------------------------------------- | ---------------------------- |
| mlx, mlx-metal, mlx-lm                                      | MIT                          |
| numpy                                                       | BSD-3-Clause (and bundled)   |
| transformers, tokenizers, safetensors, huggingface-hub      | Apache-2.0                   |
| hf-xet                                                      | Apache-2.0                   |
| sentencepiece                                               | Apache-2.0                   |
| protobuf                                                    | BSD-3-Clause                 |
| pyyaml                                                      | MIT                          |
| jinja2, markupsafe, click                                   | BSD-3-Clause                 |
| regex                                                       | Apache-2.0 (and CNRI-Python) |
| tqdm                                                        | MPL-2.0 and MIT              |
| packaging                                                   | Apache-2.0 or BSD-2-Clause   |
| typer, annotated-doc                                        | MIT                          |
| rich, markdown-it-py, mdurl, shellingham                    | MIT / ISC                    |
| pygments                                                    | BSD-2-Clause                 |
| pydantic, pydantic-core, annotated-types, typing-inspection | MIT                          |
| typing-extensions                                           | PSF-2.0                      |
| filelock                                                    | Unlicense / MIT              |
| fsspec                                                      | BSD-3-Clause                 |
| httpx2, httpcore2                                           | BSD-3-Clause                 |
| h11                                                         | MIT                          |
| anyio                                                       | MIT                          |
| idna                                                        | BSD-3-Clause                 |
| truststore                                                  | MIT                          |

The licenses in this table are as each package declares them; the files in
its `*.dist-info` folder are authoritative.
