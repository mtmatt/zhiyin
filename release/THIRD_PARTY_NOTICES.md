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
  (`data/corpora/ptt/`: `lexicon.txt`, `counts.occ`, `char3.pkl`), built by
  `modern_corpus.py` from the dataset
  [yuhuanstudio/PTT-pretrain-zhtw](https://huggingface.co/datasets/yuhuanstudio/PTT-pretrain-zhtw)
  (revision `3b42347ee67a350a2109e3416c896c4700eeaa9d`), posts from PTT
  (<https://www.ptt.cc>). They hold no post text: words and their readings,
  how often words occur, and how often each run of up to three characters
  occurs. The dataset's card lists the Apache-2.0 license; the posts'
  copyright stays with their PTT authors, and the dataset's publisher asks
  that it be used for academic research and personal study only, not
  commercially. 知音 is free and non-commercial.

## Language model

- **Qwen3-0.6B-Base** (<https://huggingface.co/Qwen/Qwen3-0.6B-Base>),
  Copyright Alibaba Cloud, under the Apache License 2.0 (full text in
  `data/models/qwen3-0.6b-base-mlx-4bit/LICENSE`). Modified: its weights are
  quantized to 4 bits (MLX, group size 64) by `ime/quantize_mlx.py`.

## Python and packages

- **CPython 3.12**, Python Software Foundation License, from the
  [python-build-standalone](https://github.com/astral-sh/python-build-standalone)
  builds (BSD-3-Clause build scripts; the libraries they link, such as
  OpenSSL (Apache-2.0), SQLite (public domain), zlib, bzip2, xz, libffi
  and expat, under their own permissive licenses, listed in that project).

| Package                                                      | License                       |
| ------------------------------------------------------------ | ----------------------------- |
| mlx, mlx-metal, mlx-lm                                       | MIT                           |
| numpy                                                        | BSD-3-Clause (and bundled)    |
| transformers, tokenizers, safetensors, huggingface-hub       | Apache-2.0                    |
| hf-xet                                                       | Apache-2.0                    |
| sentencepiece                                                | Apache-2.0                    |
| protobuf                                                     | BSD-3-Clause                  |
| pyyaml                                                       | MIT                           |
| jinja2, markupsafe, click                                    | BSD-3-Clause                  |
| regex                                                        | Apache-2.0 (and CNRI-Python)  |
| tqdm                                                         | MPL-2.0 and MIT               |
| packaging                                                    | Apache-2.0 or BSD-2-Clause    |
| typer, annotated-doc                                         | MIT                           |
| rich, markdown-it-py, mdurl, shellingham                     | MIT / ISC                     |
| pygments                                                     | BSD-2-Clause                  |
| pydantic, pydantic-core, annotated-types, typing-inspection  | MIT                           |
| typing-extensions                                            | PSF-2.0                       |
| filelock                                                     | Unlicense / MIT               |
| fsspec                                                       | BSD-3-Clause                  |
| httpx2, httpcore2                                            | BSD-3-Clause                  |
| h11                                                          | MIT                           |
| anyio                                                        | MIT                           |
| idna                                                         | BSD-3-Clause                  |
| truststore                                                   | MIT                           |

The licenses in this table are as each package declares them; the files in
its `*.dist-info` folder are authoritative.
