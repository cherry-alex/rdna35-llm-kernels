# Notes on writing WMMA kernels for gfx1150

What helped, what did not, and how it was measured. All of it comes from one machine: Ryzen AI 9 HX 370 with Radeon 890M (RDNA 3.5, 16 CUs,
wave32), shared LPDDR5X, Windows, HIP compiler and runtime from the ROCm 10.2 Python wheels.

## Attention: registers were the problem

The first correct version of the attention kernel was slower than it had to be because the compiler ran out of vector registers and spilled
to scratch memory: 49 scratch accesses per pass of the main loop. Getting rid of them changed the time per call from 1.07 to 0.74 ms
(256-dim heads) and from 41 to 21.8 ms (512-dim heads, long cache). What removed them:

1. **Declare the workgroup size.** Without `amdgpu_flat_work_group_size` the compiler assumes the largest group, limits itself to 128 VGPRs
   and spills without a warning. `hipFuncGetAttribute` reports VGPRs and scratch size; the benches print both.
2. **Swizzle only the low part of an LDS address.** The xor that spreads lanes over LDS banks needs a few bits. If the rest of the address
   stays outside the xor, it becomes an immediate offset and costs no register.
3. **Hide cheap values from loop hoisting.** The compiler moves address math and the mirrored halves of Q out of the loop, where each of
   them occupies a register for the whole kernel. `asm volatile("" : "+v"(x))` keeps the computation inside the loop.
4. **Keep the global base in SGPRs.** A scalar base plus a 32-bit offset per lane needs one VGPR per address instead of two.

Prefetching the next block of K and V while the current one is processed did not pay off: it needs registers that are not there and spills
again. Serving two 512-dim heads per workgroup instead of one did, by 5 %.

WMMA takes no fp32 inputs, so the matrix products are fp16; sums and softmax are fp32. The relative error against fp64 is about 4e-4.

## Experts: do not copy weights through LDS

A routed GEMM is many small matrices, one per expert, with few rows each. The first version decoded weights into LDS and shared them between
waves: 13.0 ms for one layer. In the final version every wave decodes the weights it needs straight into registers: 8.5 ms with the same
inputs. The rest of the gain came from tiles that fit the number of rows (16, 32 or 48), reading a whole 256-value super-block at once, and
activations stored next to their scales.

These two numbers were taken while a build was running on the CPU, which shares the memory. On an idle machine the final version takes 7.4
ms (`results/moe.json`).

## What cannot be improved this way

- **The matrices of an answer.** Generating one token at a time is limited by memory. Reading the weights of one matrix without any
  arithmetic took 184 us, the stock matrix-vector kernel 192 us, my variants 196 to 208 us.
- **Fewer launches for one token.** One kernel instead of the four launches of an expert layer was not faster (259 to 280 us against 255
  us). A small dependent launch costs the chip about 1 to 2 us. An earlier test had shown a gain, but it had counted the time the CPU needs
  to submit the launches, which overlaps with the work of the GPU in a real run.
- **Dense matrices.** The dense kernels of the fork are as fast as my best variant (1.86 against 1.92 ms).

## Answers: read only what is visible

About a third of an answer step of Gemma 4 26B is not weight reading. The largest avoidable part was attention in the sliding-window layers:
the cache is a ring of 1024 cells plus one batch, the mask hides most of the rest, and the stock kernel read and multiplied all of it. The
kernel for answers first marks the blocks of 32 cells with a visible cell and skips the others. With a ring of 3072 cells a layer went from
about 200 us (timers in the engine) to 77 to 95 us (bench); reading the visible K and V alone would take 45 us.

With one to four rows there is nothing for WMMA to do, so the kernel uses plain fp32 multiply-adds with the bytes converted by
`v_cvt_f32_ubyte`. Two details of the engine mattered as much as the kernel: the stock path also rotates the output (Hadamard) and leaves a
Q8_1 copy for the next matrix. A kernel that leaves them out loses its gain to the extra launches.

## Answers of Qwen4: read a shared expert once

An answer step with speculative decoding checks 2 to 8 tokens, and each picks 8 of 256 experts. In 36 recorded launches with 4 tokens only
573 of 1152 picks were different experts, so about half of the weights were read twice or more: the stock kernel uses one wave per token and
expert. The new one decodes every distinct expert once for all tokens that picked it. Microseconds per layer on real weights, old and new:
243 and 205 for 2 tokens, 343 and 241 for 3, 434 and 270 for 4. With a single token there is nothing to share and the new kernel is slower
(157 against 144), so it leaves that case alone.

The first version stopped at 4 tokens, because the picks that share an expert were a mask in one wave32 register: 4 tokens of 8 picks. A
whole check then jumped from 67 to 83 ms between 4 and 5 tokens. With a second register for 5 to 8 tokens it takes 73, 76 and 81 ms for 5,
6 and 7 tokens instead of 83, 95 and 102. Microseconds per layer: 351, 366, 397 and 421 for 5 to 8 tokens; 2 to 4 are as fast as before.

What a longer guess is worth depends on the text. On easy texts I first measured 11 %; on the reasoning that chat requests really produce,
3 or 6 of the most likely tokens came out within 3 % of each other, computed from 2852 recorded steps. Drawing the guesses instead of taking the most likely token is
what helped there, see the settings in the README.

Lower register use (229 to 81 VGPRs) gave 7 % for the first of its two launches. Loading ahead of time gave nothing.

## Reading Qwen4: keep intermediate results out of memory

The hyper-connection step was three launches that wrote four normalized streams per token as fp32 and read them back. In the new version
they stay in a scratch buffer as fp16, written once: 9.6 to about 4.4 ms per step of 2048 tokens. A plain copy of the streams takes 1.6 ms.

The old last kernel left a bf16 copy of its result for the next matrices. Without that copy another operation, the choice of experts, took
twice as long (1.0 to 1.95 ms). A replacement has to leave behind everything the original left behind.

The expert pair takes activations as fp16 instead of int8, and its error is about 25 times smaller.

## Long chats of Qwen4

The work that grows with the length of the chat, and could be saved, was in finding the blocks to attend to and in unpacking the cache.

1. **Read the compressed cache.** The stock kernel unpacks keys and values to fp16 before every batch, 3.6 times the size of the `q4_0`
   cache. One lane needs 32 consecutive dimensions of a key, which is exactly one `q4_0` block, so keys need no copy at all. Values are
   needed the other way round and get a transposed copy, still in 4 bits. A nibble becomes fp16 by placing it in the mantissa of 16 + q and
   subtracting 24; the bits are the same as before.
2. **Scan once.** The radix selection read the scores five times. One workgroup of 512 threads can hold a whole row in registers, so memory
   is read once and the radix passes work in shared memory.
3. **Let sums share their shuffles.** A dot product over a wave ended in 10 shuffles for one sum. Passing half of the values on at each
   level reduces all sums of a row together, with NV - 1 shuffles for NV values and the same order of additions, so the scores are
   bit-identical.
4. **Write the levels as templates.** The first version of point 3 was four times slower than the kernel it should replace. A loop over the
   levels has an inner loop whose length the compiler does not know, and the values went to scratch memory. One template instantiation per
   level fixed it: 5.7 to 2.3 ms per step.
5. **Buffers that grow by a little are expensive.** Asked for exactly the size of the cache, every batch needs a slightly larger pair, and
   the pool keeps the old ones: 1.3 GiB after 34000 tokens. Sizes in powers of two stopped that.
6. **Give mapped pages back.** The per-layer table of the model (about 20 GiB) is mapped from disk. Pages that were read once stayed in the
   working set, 6 to 8 GiB, until other allocations failed. The engine now releases them after 256 MiB, and the minimum of free memory rose
   by about 1.2 GiB.
7. **A limit of one kernel can look like a leak.** Past 131072 tokens the memory suddenly grew by about a gigabyte. The scan of point 2 held at
   most 32768 blocks of 4 tokens and handed longer chats to the old search, which takes buffers of 137 to 200 MiB, each a little larger
   than the last (see point 5). 96 instead of 64 key registers per thread are enough for 196608 tokens. My first explanation, larger
   buffers in the attention, was a guess and wrong; a log line for every large allocation with the name of the operation showed the cause.
8. **The runtime has a cache of its own.** All allocations of the engine added up to 17.3 GiB, the driver reported 19.3. AMD's runtime
   keeps freed memory, on a chip with shared memory up to an eighth of all of it
   ([palsettings.cpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/device/pal/palsettings.cpp)).
   `GPU_RESOURCE_CACHE_SIZE=0` gave 1.0 GiB back.

## A picture that made the server read everything again

A model can write a text in other tokens than the tokenizer makes of the same text. The next request then differs from the cache in the middle
of an old answer. Qwen4 has a recurrent state that cannot be cut back at any place, so without an early enough checkpoint the server reads the
whole chat again. The fork evens such places out, but it gave up when a picture followed later in the chat. Now the text is compared up to the
picture, the picture is kept, and the comparison goes on behind it. In a made-up chat of 9400 tokens the request with the picture read 72 tokens
in 0.9 s instead of 9490 in 15.8 s. In a real chat of 94600 tokens the full reading had taken 158 s; the fix was not measured at that length.

## A type that changed another kernel

While tidying up, the kernel for answers declared a vector type of the same name as the kernel for prompts, but with 2-byte alignment. That
is legal C++, there was no warning, and all results stayed bit-identical, but the other kernel became 20 % slower. Only a comparison of the
reading speed before and after showed it. Measure the parts you did not mean to change as well.

## Comparing two builds

Do not compare generated text. Two correct builds add fp32 numbers in a different order, the text diverges after a few dozen tokens, and
nothing can be concluded from that. The same binary with an fp16 cache instead of q8_0 already picks a different first candidate in 24 of
112 places. `bench/server_quality.py` compares the probability of the true next token instead, with a standard error.

## A mistake worth repeating here

The first version of the attention path also accepted ready-made masks and treated them as "visible or not". One of llama.cpp's operator
tests has finite values in the mask, and it failed. The path now takes only calls without a mask or with the mask given as positions.
