# Faster Gemma 4 and Qwen4 on Radeon 890M

GPU kernels for [llama.cpp](https://github.com/ggml-org/llama.cpp) (HIP backend), written for RDNA 3.5 (`gfx1150`), and a few changes around
them. They are an addition to [stew675/llama.cpp](https://github.com/stew675/llama.cpp) (branch `rdna-boosts`), which already contains a
lot of RDNA work. All gains below are measured against that fork, not against the official llama.cpp.

**For Gemma 4 and other models**

- **Expert matrices.** Multiplication for mixture-of-experts layers in `IQ3_S` and `IQ4_NL` that decodes weights straight into registers.
- **Attention.** Flash attention for prompt batches over a `q8_0` KV cache, for the Gemma 3 and 4 families and others with heads of the same
  size.
- **Attention for answers.** Flash attention for 1 to 4 new tokens over the same cache, for layers with a sliding window. It reads only the
  cells inside the window.

**For Qwen4 35B A3B**

- **Reading:** the two expert matrices and their activation in one pass, a whole hyper-connection step in three launches, the small
  convolution in front of the per-layer embeddings.
- **Answering:** when several tokens are checked at once, every expert they share is read only once.
- **Long chats:** sparse attention that reads the packed `q4_0` cache directly, a block search that scans the scores once, cheaper block
  scores for answers, and buffers that stop growing with the chat, up to 196608 tokens.

The [table of model families](#which-models-it-helps) shows where they apply. On Windows one command gets and builds everything, see
[Build](#build).

## Results: Gemma 4

A community fine-tune of Gemma 4 26B A4B (`IQ3_S`) on a Ryzen AI 9 HX 370 with Radeon 890M. Tokens per second, higher is better, median of
two rounds, on commit `4d5c4245b` of the fork.

| | fork | + experts | + experts and attention | gain over the fork |
|---|---:|---:|---:|---:|
| reading 100 tokens | 363 | 387 | **403** | +11 % |
| reading 500 tokens | 595 | 701 | **756** | +27 % |
| reading 2048 tokens | 645 | 727 | **836** | +30 % |
| reading 12288 tokens | 545 | 596 | **774** | +42 % |
| answering | 34.8 | 34.9 | **34.8** | none |
| answering after 12288 tokens | 31.3 | 31.4 | **31.0** | -1 % |

- "fork" is the unmodified path of stew675's fork: the same binary with both kernels switched off.
- These two kernels speed up reading the prompt. Most of the time of an answer is spent on reading the weights from memory. The third kernel
  takes a little off the rest, see the next table, and speculative decoding helps more, see the tips below.
- For reference, the official llama.cpp HIP build b13435 read 2048 tokens at 596 tokens/s and 12288 tokens at 495 tokens/s on the same
  machine, measured in another session with another prompt.

The kernel for answers was added later and measured separately, against a build with the two kernels for reading switched on, without
speculative decoding:

| answering, tokens/s | commit, batch size | before | with the kernel | gain |
|---|---|---:|---:|---:|
| short context (300 tokens) | `56ec7dbf8`, 768 | 34.9 | **35.7** | +2 % |
| after 12288 tokens | `56ec7dbf8`, 768 | 31.3 | **32.8** | +5 % |
| after 12288 tokens | `56ec7dbf8`, 2048 | 29.8 | **32.3** | +8 % |
| short context (300 tokens) | `4d5c4245b`, 768 | 34.8 | **35.6** | +2 % |
| after 12288 tokens | `4d5c4245b`, 768 | 31.2 | **32.9** | +5 % |

- The first two rows are the mean of two rounds, the others one round each. Reading the prompt stays within 1 %.
- 25 of the 30 layers see only the last 1024 tokens, but llama.cpp keeps them in a ring of 1024 plus one batch, and the stock kernel reads
  all of it. That is why the gain grows with `--ubatch-size`, and why a short chat gains little.

## Results: Qwen4

Qwen4 35B A3B in a mixed `IQ3_S` file, same machine, commit `4d5c4245b`, `q4_0` cache, batches of 2048, speculative decoding with the MTP
layer of the model. Tokens per second, all kernels of this repository off and on, median of two rounds.

| | fork | all kernels | gain over the fork |
|---|---:|---:|---:|
| reading 500 tokens | 426 | **577** | +35 % |
| reading 2048 tokens | 550 | **669** | +22 % |
| reading 12288 tokens | 512 | **626** | +22 % |
| answering, plain continuation | 30.0 | **30.2** | none |
| answering after 12288 tokens | 38.4 | **45.9** | +20 % |

- The gain in reading was similar in both rounds. Answering depends on the text: the kernel for answers works only when several tokens are
  checked at once, that is, when the drafter has a guess to offer. The two rounds of the last row differ by up to 17 % for the fork.

The groups one by one, from earlier runs. Every row switches on one group of kernels and leaves the rows above it on; the order of the runs
was off, on, on, off. Tokens per second, mean.

| | before | with the kernels | gain |
|---|---:|---:|---:|
| **expert pair:** reading 570 tokens | 468 | **505** | +8 % |
| reading 2660 tokens | 534 | **590** | +10 % |
| reading 14900 tokens | 516 | **565** | +10 % |
| **hyper-connection step and convolution:** reading 580 tokens | 502 | **545** | +9 % |
| reading 2660 tokens | 580 | **634** | +9 % |
| reading 14900 tokens | 565 | **610** | +8 % |
| **shared experts:** answering, new code | 40.9 | **48.5** | +19 % |
| answering, code edit | 47.3 | **52.9** | +12 % |
| answering, story | 31.1 | **33.8** | +9 % |

- "Before" in the first group already contains the expert kernel for `IQ3_S` from above. On its own it gave 9 to 16 % over the fork at 500
  to 600 tokens, 1 to 7 % at 2600 and 2 to 4 % at 15000, one run each.
- Answers use the MTP layer of the model for speculative decoding, up to 3 guesses. A step takes 9 to 11 % less time. The gain on new code
  is partly luck: other rounding led to another text with more accepted guesses.

### Long chats

Reading 4096 more tokens at a given depth, then three answers of 128 tokens, mean of the three. One run each, tokens per second.

| tokens already in the chat | reading, fork | reading, all kernels | answering, fork | answering, all kernels |
|---|---:|---:|---:|---:|
| 8000 | 488 | **597** | 32.8 | **35.3** |
| 30000 | 456 | **565** | 29.5 | **29.8** |
| 60000 | 448 | **562** | 26.2 | **31.8** |
| 94000 | not run | **531** | not run | **31.2** |

Reading is 22 to 25 % faster at every depth. Single answers differ by up to 10 tokens/s from each other, so take the answers as a direction
only. I did not run the fork at 94000 tokens because of its memory use:

- **Memory.** The fork unpacks the whole cache to fp16 for every batch, in buffers that grow each time. On this machine (32 GB for processor
  and GPU together, the expert kernels on) a chat ran out of memory at about 83000 tokens. Now a chat of 166414 tokens
  fits into a window of 196608: read at 554 tokens/s, 500 tokens of an answer at 32.3 (one run, up to 5 drawn guesses, `GPU_RESOURCE_CACHE_SIZE=0`). In
  eight identical rounds at 94000 tokens (restore the chat, read 2048, answer 128) the use of memory did not grow.
- **What did it.** Finding the blocks to attend to fell from 354 to 165 ms per 2048 tokens at a depth of 122000. Reading the packed cache
  directly took that depth from 461 to 490 tokens/s and saves about 460 MiB. Block scores for an answer step fell from 5.7 to 2.3 ms.
- **Past 131072 tokens.** The block search in one scan used to stop there and handed over to the one of the fork, whose buffers grow with
  the chat. Now it goes up to 196608. At 185000 tokens that saves 1.1 GiB at the same speed (483 and 486 tokens/s). At 133000, 150000 and
  185000 tokens both gave the same 48 words, with log-probabilities equal to four digits.

## Correctness

| Check, Gemma 4 and the common kernels | Result |
|---|---|
| Expert kernel against fp64 | relative error below 2e-07 |
| Attention kernel against fp64, including a wrapped cache with holes | relative error below 5e-04 |
| Attention kernel for answers against fp64, 1 to 4 tokens, including holes and finite mask values | relative error below 3e-06 |
| `test-backend-ops -o FLASH_ATTN_EXT -p "hsk=(256\|512).*q8_0"` | 172 of 172 passed |
| `test-backend-ops -o MUL_MAT_ID -p "type_a=(iq3_s\|iq4_nl)"` | 50 of 50 passed |
| Model predictions with the kernels for reading off and on, 150 positions of one text | mean negative log-likelihood 1.789 and 1.696; difference -0.093 ± 0.078 |
| Noise floor: the stock kernels against themselves with batches of 512 instead of 768 | difference +0.078 ± 0.088 |
| Kernel for answers off and on, text fed 1 token at a time, 150 positions | difference +0.001 ± 0.035 |
| The same, 4 tokens at a time, three places in the text, 150 + 300 + 300 positions | differences +0.090 ± 0.045, -0.010 ± 0.021, -0.026 ± 0.033 |
| Noise floor for the first of these places: stock kernels, batches of 512 instead of 768 | difference +0.296 ± 0.119 |

A negative difference means that the second variant predicts the text better. With the kernels on, the first candidate is the same at 118 of
150 positions; in the noise-floor run it is the same at 116.

The error of the attention kernel for prompts is larger because WMMA takes fp16 inputs there. The other two work in integers and fp32. The
operator tests contain no case that reaches the kernel for answers (256-dim heads, two query heads per KV head, `q8_0`, up to 4 rows); its
own bench covers that.

| Check, Qwen4 | Result |
|---|---|
| All kernels against the fork, 50 positions between 3000 and 27500 tokens | change of the mean negative log-likelihood -0.003 ± 0.020 |
| The same, text fed 4 tokens at a time, 100 positions | +0.015 ± 0.015 |
| Only the changes that must not alter a bit (long chats, convolution), the same 50 positions | identical at 50 of 50 |
| Expert pair against fp64 on the real weights, 33 to 2048 tokens | relative error 6e-04 on average, 1.5e-03 in the worst row; the int8 activations of the replaced path cost 1.4e-02 to 1.8e-02 |
| Expert pair off and on, perplexity | change of the mean negative log-likelihood +0.0002 ± 0.0014 (36 chunks), +0.0041 ± 0.0038 (12 other chunks), +0.0036 ± 0.0026 (batches of 64) |
| Hyper-connection step against fp64 on the real weights | 3e-04 on average, 2e-03 in the worst row, 3.8e-03 for the injection weights |
| Hyper-connection step off and on, perplexity | -0.0007 ± 0.0013 (36 chunks), +0.0006 ± 0.0025 (batches of 256) |
| Shared experts against fp64 on the real weights, 2 to 8 tokens | at most 1e-07; 2 of 42 cases contain one value or row scale exactly between two steps that is rounded the other way |
| Shared experts off and on, text fed 4, 3 and 7 tokens at a time | +0.001 ± 0.011, -0.002 ± 0.002, +0.003 ± 0.005 |
| Convolution off and on, 113 predictions | identical to the last digit |
| Everything for long chats, three pieces of 8192 tokens | mean negative log-likelihood 0.8737 before and after |
| Block lists written directly, compared inside the engine with the old grouping | no difference in more than 600 steps |

Here a positive difference means worse. The expert pair leans that way in all three runs, and in two smaller checks as well (+0.057 ± 0.029
and +0.044 ± 0.027 at 113 positions of one text). None of them is clear on its own; if there is a loss, I expect a few tenths of a percent.
The operator tests of llama.cpp do not contain these fused chains, so they say nothing about the Qwen4 kernels.

## Tips: speculative decoding for Gemma 4

For answering, a small drafter model (MTP) helps more than any kernel I tried: it guesses the next tokens, and the model checks them in one
step. How much it gives depends on how predictable the text is.

| tokens/s | no drafter | 2 tokens | 3 tokens | 5 tokens | 3 tokens, any probability | 3 tokens + n-gram | 3 tokens, larger drafter |
|---|---:|---:|---:|---:|---:|---:|---:|
| story | 35.6 | **37.4** | 36.9 | 35.9 | 33.5 | 36.8 | 33.0 |
| explanation | 35.4 | **38.3** | **38.4** | 37.5 | 33.0 | **38.4** | 34.3 |
| JSON | 35.0 | 57.1 | 61.8 | **66.1** | 61.8 | 61.6 | 55.4 |
| code edit | 35.1 | 55.1 | 57.7 | 59.9 | 58.1 | **74.7** | 51.5 |
| long context | 32.2 | **40.5** | 39.4 | 39.3 | 38.3 | 39.3 | 36.6 |

The fine-tune of Gemma 4 26B A4B (`IQ3_S`) from the first table on the same machine, `q8_0` cache, temperature 0, answers of 200 tokens,
mean of two rounds, both kernels for reading switched on, without the one for answers, an earlier build of the same kernels. A guess is used
only if the drafter gives it a probability of at least 0.7, except in the column "any probability".

A drafter belongs to one model. The two in the table are made for Gemma 4 26B A4B; another model needs its own, and its numbers will differ.

1. **Set `--spec-draft-p-min`.** It matters more than the number of tokens. The default is 0, and with it the story and the explanation
   became slower than without a drafter: about 37 % of the guesses were accepted. With 0.7 it was about 68 %, and no kind of text lost speed
   with the small drafter.
2. **Two or three tokens are a good general setting.** Five are better only for very regular output such as JSON.
3. **Add n-gram lookup if the model edits text it was given.** It copies long repeated passages. The code edit went from 58 to 75 tokens/s,
   the other texts did not change. It needs no drafter and no extra model memory.
4. **Prefer a small drafter.** The [retrained one from oneiron-dev](https://huggingface.co/oneiron-dev/gemma-4-26B-A4B-it-MTP-GGUF) (201 MB,
   Apache-2.0) was faster on every text than a `Q8_0` conversion of the original drafter (462 MB), and took about 0.2 GB of GPU memory
   instead of 0.5 GB (measured once). With the larger one the story was slower than without any drafter.
5. **A drafter for the original model can work with a fine-tune.** The model here is a fine-tune and both drafters were made for the
   original. Look at the accepted share in the server's timings before relying on it.

```bash
llama-server -m MODEL.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  --model-draft DRAFTER.gguf -ngld 99 \
  --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 --spec-draft-p-min 0.7
```

Not measured: higher temperatures, where fewer guesses should be accepted, languages other than English, and the effect of the drafter on
reading the prompt. To repeat the table, run `bench/server_speculation.py`.

## Settings for Qwen4

```bash
export LLAMA_QSA_DENSE_DECODE_UNTIL=4096 LLAMA_QSA_PREFILL_POOL=1
export LLAMA_MTP_VOCAB_BALANCED=0 LLAMA_MTP_SPARSE_DECODE=1 LLAMA_MTP_SPARSE_DECODE_UNTIL=32768
llama-server -m MODEL-00001-of-00002.gguf -ngl 99 --fit off -fa on -c 131072 -b 2048 -ub 2048 -ctk q4_0 -ctv q4_0 \
  -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on --cache-ram 0 --ctx-checkpoints 8 --checkpoint-min-step 4096 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.5 --spec-draft-n-ubatch 2048 --spec-draft-mtp-vocab 65536 \
  --cache-type-k-draft q4_0 --cache-type-v-draft q4_0
```

These switches belong to the fork, not to this patch. Three of them are worth knowing:

1. **`LLAMA_MTP_VOCAB_BALANCED=0`.** The drafter guesses from a short vocabulary. By default the fork divides it among scripts and 45 % of
   it goes to Chinese. In code many tokens are then missing and the engine goes back to the full vocabulary: 5.1 instead of 3.3 ms per
   guess. With 0 it takes the first 65536 tokens.
2. **`LLAMA_QSA_DENSE_DECODE_UNTIL=4096`.** Answers use sparse attention from 4096 tokens on. Fed 8 tokens at a time, three pieces of 8192
   tokens gave a mean negative log-likelihood of 0.8765 with it and 0.8788 with dense attention, so it was not worse.
3. **Save a chat before opening another one.** Going back to a chat of 94000 tokens means reading it again, about three minutes. With
   `--slot-save-path` and `/slots/0?action=save` and `restore` it took 1.8 and 1.9 seconds and 1.1 GiB on disk.

**On a processor with built-in graphics: `GPU_RESOURCE_CACHE_SIZE=0`.** This is a switch of AMD's runtime. It keeps freed GPU memory for
itself, on such a chip up to an eighth of all memory by default. Without that the server used 1.0 GiB less, and reading stayed the same
within 3 % (557 and 651 instead of 571 and 649 tokens/s). Measured on Windows only.

For chats longer than 131072 tokens set `-c 196608`. The larger window takes about 0.7 GiB more.

**Long reasoning at temperature 1:** `--spec-draft-n-max 5 --spec-draft-p-min 0.5 --spec-draft-sampling probabilistic` instead of the
3 tokens above. The drafter then draws its guesses the way the answer is drawn instead of always taking its most likely token, and 72 % of
the first guesses were accepted instead of 61 %. Eight reasoning texts of 400 tokens, same seeds: 29.7 tokens/s with 3 tokens and the
kernel for 2 to 4 tokens, 32.8 with these settings and the kernel for 2 to 8. Single texts went from -3 % to +35 %, so expect about a
tenth. In 250 short answers of random digits per setting, the digits came equally often within chance. A chat saved with one number of
guesses cannot be restored with another.

## Which models it helps

| Family | Reading: attention kernel | Reading: expert kernel (`IQ3_S` or `IQ4_NL` file) |
|---|---|---|
| **Gemma 4 26B A4B** | yes, measured | yes, measured |
| Gemma 4 12B (`Q4_0`) | yes, measured | no experts in this model |
| Gemma 4 E2B, E4B, 31B | should work | no experts in these models |
| Gemma 3 1B, 4B, 12B and Gemma 3n | should work | no experts in these models |
| Qwen3-Next 80B A3B, Qwen3.5 35B A3B | should work, on the quarter of layers that use attention | should work |
| **Qwen4 35B A3B** | yes, measured: its own sparse attention over a `q4_0` cache | yes, measured, with the kernels for Qwen4 on top |
| Qwen3 30B A3B, GLM-4.5 Air, Mixtral 8x7B, ERNIE 4.5 21B A3B | no | should work |
| Gemma 2, Gemma 3 27B, Qwen3 8B, Llama 3.1 8B, Mistral Small 3.2 | no | no experts in these models |

Gains over the fork in reading a prompt, one run each:

- **Gemma 4 12B, attention kernel:** 10 % at 2048 tokens and 20 % at 12288.
- **Qwen4 35B A3B in a mixed `IQ3_S` file:** see the results above. The kernel for `IQ3_S` takes 91 of the 123 expert tensors of that file.
  The expert pair also handles the others: `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` and `IQ1_M`. On Windows this version of the fork
  crashed on the first prompt of this model; the patch contains a fix for that. The newest state of the branch has a fix of its own.

Fine-tunes behave like the model they were made from. "Should work" means that the published configuration of the model meets the conditions
below; I have not run it. Where a kernel does not apply, the stock one runs as before. The attention kernel for answers was measured on
Gemma 4 26B A4B only. Its conditions are narrower, see below.

The conditions, for models that are not in the table:

- **Attention:** `head_dim` of 256 or 512, an even number of query heads per KV head, no logit softcapping, and a `q8_0` cache
  (`-ctk q8_0 -ctv q8_0 -fa on`). The format of the weights does not matter.
- **Attention for answers:** `head_dim` of 256, exactly two query heads per KV head, a `q8_0` cache of up to 32768 cells per layer. In Gemma
  4 26B A4B these are the sliding-window layers; the five full-attention layers keep the stock kernel.
- **Experts:** a mixture-of-experts model with up to 1023 experts per layer whose expert weights are `IQ3_S` or `IQ4_NL`. It does nothing
  for models without experts, even in `IQ3_S`, and nothing for common formats such as `Q4_K_M`.
- **Expert pair:** the same limit of 1023 experts, SwiGLU, weights in one of the six formats named above, batches from 33 tokens.
- **Shared experts:** `IQ3_S` or `IQ3_XXS`, 2 to 8 tokens at once, 8 experts per token, and exactly the sizes of Qwen4 35B A3B (2048 and
  512). In the file measured here it takes 34 of the 41 expert layers.
- **The other Qwen4 kernels** need the operations of that architecture and do nothing for other models.

## Other GPUs

Speed was measured on `gfx1150` only. For the others I only compiled the three kernels of the Gemma 4 group and looked at the registers. The
Qwen4 kernels were compiled for `gfx1150` only.

| Chip | Example | Compiles | Remark |
|---|---|---|---|
| `gfx1150` | Radeon 890M | yes | measured |
| `gfx1152`, `gfx1103`, `gfx1102` | Ryzen AI 300 (Krackan), Radeon 780M, RX 7600 | yes | same register use as `gfx1150` |
| `gfx1100`, `gfx1151` | RX 7900, Ryzen AI Max | yes | the 256-dim attention kernel spills about 720 bytes per lane, so it may well be slower than stock; set `GGML_CUDA_FA_RDNA35=0` to compare |
| `gfx12xx` | RX 9000 | no | its WMMA instructions differ; the kernels are left out of the build and the stock ones stay |
| `gfx10xx` | RX 6000 | no | has no WMMA |

## Limits

- Tested on one machine with three models: Gemma 4 26B A4B, Gemma 4 12B and Qwen4 35B A3B. Quality was checked on the first and the last.
- The group-by-group table and the perplexity runs for Qwen4 were made with an earlier build of the same kernels. The final build gives the
  same speed on the same texts within 2 %, except answers after 15000 tokens (28.9 and 29.9 tokens/s, one run each).
- Built with the ROCm 10.2 compiler on Windows. Linux is not tested, and neither is the compiler of the HIP SDK. The build script was tried
  on one computer.
- Long continuous load is not tested.
- The complete `MUL_MAT_ID` operator test aborts after 259 passed cases with a rocBLAS error in `mm.cu`. That code is not part of this
  patch, but I have not looked for the cause.
- The noise floor and the speculative decoding table were measured on the older commit `56ec7dbf8`. The first table came out the same there
  within 2 %.
- Attention falls back to the stock kernels for batches of 5 to 16 tokens, for ready-made masks in larger batches and for other cache types.
- The answers with the third kernel were compared by the numbers above; nobody has compared the texts by reading them.

## Build

The kernels are already applied in my copy of the fork, [cherry-alex/llama.cpp](https://github.com/cherry-alex/llama.cpp/tree/rdna35-kernels).
On **Windows** one line in PowerShell gets it, downloads the compiler and the libraries of AMD and builds `llama-server` and `llama-cli`:

```powershell
git clone --depth 1 -b rdna35-kernels https://github.com/cherry-alex/llama.cpp C:\src\llama-rdna35; powershell -ExecutionPolicy Bypass -File C:\src\llama-rdna35\rdna35\build.ps1
```

On my Ryzen AI 9 HX 370 this took 33 minutes with 10 jobs, plus one or two minutes for the download of 1.8 GB. At the end the script prints
the command that starts the server. The finished program read prompts within 4 % of the speeds in the tables above, for Gemma 4 and for
Qwen4 (one round each).

You need

- a GPU from the [table above](#other-gpus). The default is `gfx1150`, add `-Gpu gfx1103` or another name at the end for a different one
  (measured only on `gfx1150`),
- git, Python 3.10 or newer and the Visual Studio Build Tools with C++. If one of the last two is missing, the script stops and prints the
  command that installs it,
- a GGUF model from the [table of families](#which-models-it-helps).

The HIP SDK is not needed, and nothing is installed into the system: everything is in `C:\src\llama-rdna35\build-rdna35`. The path
must be short, without spaces and with English letters only, because the compiler fails on others. If memory runs out during the build, add
`-Jobs 4`.

Two things are left out to keep the build short: the web page of the server (use `llama-cli` or any program that can talk to an
OpenAI-compatible server) and fast attention for cache types other than `q8_0`, `q4_0` and `f16` (they run, but slower; see `-Cache` in the
script).

On **Linux** with ROCm installed these are the commands from `docs/build.md` of the fork. I have not tried them:

```bash
git clone --depth 1 -b rdna35-kernels https://github.com/cherry-alex/llama.cpp llama-rdna35 && cd llama-rdna35 &&
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1150 -DCMAKE_BUILD_TYPE=Release &&
cmake --build build --target llama-server llama-cli -- -j 8
```

To start it with Gemma 4 (settings for Qwen4 are [above](#settings-for-qwen4)):

```bash
llama-server -m MODEL.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768 -b 768 -ub 768
```

The switches are environment variables, read once at start. With the on/off switches at 0 the engine takes the kernels of the fork; only the
fix for the crash and the sizes of the buffers for the unpacked cache have no switch.

| Variable | Default | Meaning |
|---|---|---|
| `GGML_CUDA_MOE_PACK` | 1 | expert kernel on or off |
| `GGML_CUDA_MOE_PACK_IQ4NL` | 1 | the same for `IQ4_NL` only |
| `GGML_CUDA_MOE_PACK_MIN_T` | 33 | smallest batch that uses it, tokens |
| `GGML_CUDA_FA_RDNA35` | 1 | attention kernel for prompts on or off |
| `GGML_CUDA_FA_RDNA35_MIN_Q` | 17 | smallest batch that uses it, rows |
| `GGML_CUDA_FA_RDNA35_DECODE` | 1 | attention kernel for answers on or off |
| `GGML_CUDA_MOE_PAIR` | 1 | Qwen4, reading: expert pair on or off |
| `GGML_CUDA_HC_READ` | 128 | Qwen4, reading: smallest batch for the hyper-connection step, tokens; 0 = off |
| `GGML_CUDA_PLE_CONV_TILE` | 1 | Qwen4, reading: convolution on or off |
| `GGML_CUDA_MOE_FEW` | 1 | Qwen4, answering: shared experts on or off |
| `GGML_CUDA_QSA3_Q4` | 1 | Qwen4, long chats: read the `q4_0` cache directly |
| `GGML_QSA_TOPK_ONEPASS` | 1 | Qwen4, long chats: block search in one scan |
| `GGML_CUDA_QSA_SCORE_BUTTERFLY` | 1 | Qwen4, long chats: block scores for answers |
| `LLAMA_QSA_CLOSED_FORM` | 1 | Qwen4, long chats: write the block lists of an ordinary chat directly |
| `LLAMA_ROWS_RELEASE_MIB` | 256 | Qwen4: give pages of the per-layer table back to the system after this many MiB; 0 = off |

### With your own copy of the fork

The kernels here are the source, the branch above is made from them. To put them into another copy of the fork yourself:

```bash
git clone https://github.com/cherry-alex/rdna35-llm-kernels
git init llama.cpp
cd llama.cpp
git fetch --depth 1 https://github.com/cherry-alex/llama.cpp 4d5c4245bec5412d9f325e04d640ce2b5cc5e458
git checkout FETCH_HEAD
git apply ../rdna35-llm-kernels/patches/llama.cpp-4d5c4245b.patch
cp ../rdna35-llm-kernels/kernels/* ggml/src/ggml-cuda/
```

This is the unchanged version of stew675's fork that the kernels were made for. It is fetched from my copy because `rdna-boosts` is
rewritten with every update, so this version is no longer on it. On 26 December 2026 the patch also applied to the newest state of
`rdna-boosts` (`980a905a3`), but I have not built that, and the change of `tools/server/server-context.cpp` came later and was not tried there.

There is a second patch for the older commit `56ec7dbf8` (`56ec7dbf8bde5876579d6d9ca58e823b46ba4641`). It connects only the kernels of the
Gemma 4 group; the other files are then left unused.

In a build folder that exists already, run the configure step again, because there is a new source file. If you change a `.cuh` file later,
touch the `.cu` file that includes it (see [Files](#files)): on Windows ninja did not notice such changes and kept the old object.

## Run the checks

The kernel benches need no llama.cpp build, only Python with a ROCm build of PyTorch:

```bash
python bench/bench_attention.py
python bench/bench_attention_decode.py
python bench/bench_moe.py --ggml-common ../llama.cpp/ggml/src/ggml-common.h
```

The one for Qwen4 works on the real weights and takes its reference from the `ggml-base` library of a llama.cpp build:

```bash
python bench/bench_qwen4.py --model MODEL-*.gguf --ggml-common ../llama.cpp/ggml/src/ggml-common.h --ggml-base PATH/ggml-base.dll
```

With a patched `llama-server`:

```bash
python bench/server_speed.py --server PATH/llama-server --model MODEL.gguf
python bench/server_quality.py --server PATH/llama-server --model MODEL.gguf
python bench/server_quality.py --server PATH/llama-server --model MODEL.gguf --variants both all --first 3000 --step 1
python bench/server_speculation.py --server PATH/llama-server --model MODEL.gguf --drafter DRAFTER.gguf
```

For Qwen4, the second line compares only the changes that must not alter a single bit:

```bash
python bench/server_speed.py --server PATH/llama-server --model MODEL.gguf --preset qwen4 --draft --variants base all
python bench/server_quality.py --server PATH/llama-server --model MODEL.gguf --preset qwen4 --variants without-exact all
python bench/server_depth.py --server PATH/llama-server --model MODEL.gguf --preset qwen4 --draft --states FOLDER --text ../llama.cpp/src/*.cpp
```

They start the server themselves, on port 52690.

## Files

Everything new is in `kernels/`. `NAME-kernel.cuh` is the device code; `NAME.cuh` (`fattn-rdna35.cu` for attention) decides when to use it
and launches it. The smaller files contain both.

| Files in `kernels/` | What | Included by |
|---|---|---|
| `moe-pack` | experts in `IQ3_S` and `IQ4_NL`, reading | `mmb.cu` |
| `fattn-rdna35`, `fattn-rdna35-decode` | attention over a `q8_0` cache, reading and answering | nothing, `fattn-rdna35.cu` is a source file of its own |
| `moe-pair` | Qwen4: gate, up and SwiGLU of the experts in one pass, reading | `mmb.cu` |
| `hc-read` | Qwen4: hyper-connection step, reading | `mmb.cu` |
| `moe-few` | Qwen4: experts shared by 2 to 8 tokens, answering | `mmvq-moe.cu` |
| `ple-conv-tile` | Qwen4: convolution of the per-layer embeddings, reading | `ple-conv.cu` |
| `fattn-qsa3-q4` | Qwen4: sparse attention over a `q4_0` cache, reading | `fattn-qsa3.cu` |
| `indexer-topk-onepass` | Qwen4: which blocks to attend to, reading | `indexer-topk.cu` |
| `indexer-score-butterfly` | Qwen4: block scores, answering | `indexer-score.cu` |

- `patches/`: the lines that connect them to the fork. The one for `4d5c4245b` also contains the fix for the crash of Qwen4 on Windows, the
  block lists, the release of table pages, a fix for the server (a picture in a chat could make it read the whole chat again) and one for
  `LLAMA_MTP_INGEST_TAIL` (the drafter could refuse a long prompt once and read it again)
- `bench/`: the checks above
- `results/`: raw numbers behind the tables
- `docs/NOTES.md`: what helped, what did not, and why

The script that builds everything on Windows is `rdna35/build.ps1` in [the copy of the fork](https://github.com/cherry-alex/llama.cpp/tree/rdna35-kernels).

## Origin and licence

MIT, see `LICENSE`. The patch and the helper definitions in `bench/ggml_shim.h` derive from llama.cpp and stew675's fork, and the expert
kernel keeps the arithmetic and the row quantization of the existing ggml kernels. The Qwen4 files for attention, block search, block scores
and convolution are variants of kernels of the fork.

The code was written with Claude (Anthropic). I set the goal, supplied the hardware and decided what to keep.
