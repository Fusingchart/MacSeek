# Running on Macs with less than 64 GB of RAM

MacSeek was written for 64 GB Macs. This page covers what changes below that, what was measured on a 24 GB Mac, and what did not help.

## Status

| RAM | Expert cache | Status |
|---:|---:|---|
| 16 GB | 2.5 GB | Untested. MacSeek prints a warning. |
| 24 GB | 7 GB | Measured (M4 Pro) |
| 32 GB | 14.5 GB | Untested, sizes from the formula |
| 36 GB | 17.5 GB | Untested, sizes from the formula |
| 48 GB | 26.5 GB | Untested, sizes from the formula |
| 64 GB and up | 45.5 GB | Original MacSeek defaults |

If you run it on one of the untested sizes, please open an issue with your numbers.

## How it fits

The model has about 748 billion parameters and takes 233 GB on disk. Each token uses 6 of the 384 experts in each of 40 layers, so most of the model is idle at any moment.

- About 6 GB of weights that every token needs stay in RAM.
- A cache holds recently used experts.
- Everything else stays on the SSD and is read when needed.

Experts add up to about 1.7 GB per token. The speed limit is how much of that has to come from the SSD, which reads about 6.6 GB/s on the test Mac. A larger cache means fewer reads and more tokens per second.

## Results on 24 GB

MacBook Pro, M4 Pro (14 CPU cores), 24 GB, macOS 27.4, `UD-IQ1_S` weights, greedy decoding, no speculative decoding. Cache sizes were run one after another in two rounds, with a 220-token answer.

| Expert cache | Round 1 (tok/s) | Round 2 (tok/s) | Peak memory |
|---:|---:|---:|---:|
| 3 GB | 5.04 | 4.83 | 12.0 GB |
| 5 GB | 6.01 | 5.26 | 14.1 GB |
| 6 GB | 5.53 | 6.41 | 15.2 GB |
| 7 GB | 6.78 | 6.80 | 16.3 GB |
| 8 GB | 7.12 | 7.09 | 17.4 GB |

Longer answers, with a 1,205-token prompt:

| Build and settings | Tokens | tok/s |
|---|---:|---:|
| Original, 3 GB cache | 1,000 | 5.14 |
| This version, 6 GB cache | 1,000 | 6.90 |
| This version, 7 GB cache (default) | 1,000 | 8.03 |
| This version, 7 GB cache (default) | 3,000 | 7.79 |

### Long answers

Speed drops as an answer grows. Full-length answers to programming problems averaged:

| Tokens | tok/s |
|---:|---:|
| 17,326 | 5.94 |
| 18,428 | 5.68 |
| 23,346 | 5.70 |
| 47,448 | 6.58 |

The cause is the cache. As the text moves on, it needs different experts, so more of each token comes from the SSD. In one answer, reads rose from 0.73 to 1.05 GB per token over 8,500 tokens, and speed fell from 8.5 to 5.4 tok/s.

The cache keeps the experts used most often, and the original settings take about 1,100 tokens to halve an old count. Forgetting faster helps a small cache. This is the same answer generated three times, averaged over tokens 3,500 to 7,050:

| Counts halve every | GB read per token | tok/s |
|---:|---:|---:|
| about 1,100 tokens (original) | 0.94 | 6.1 |
| about 200 tokens | 0.87 | 6.5 |
| about 50 tokens (now the default) | 0.81 | 6.8 |

The text was identical in all three. The full-length answers above were measured before this change and have not been rerun.

Speed varies between runs. At 7 GB, the same 220-token test gave 6.8 in one sweep and 7.8 in another.

Reading a 2,899-token prompt at 7 GB:

| Prompt chunk | tok/s | Peak memory |
|---:|---:|---:|
| 512 | 54.6 | 16.7 GB |
| 1,024 (default) | 80.4 | 17.2 GB |
| 2,048 | 89.7 | 18.0 GB |
| 4,096 | 102.0 | 18.3 GB |

Not tested: images.

## What changed in the engine

1. **Settings follow installed RAM.** Below 64 GB, MacSeek picks the cache size, prompt chunk, expert group size and context length at startup. Any `MACSEEK_*` variable you set yourself wins. `MACSEEK_LOW_RAM=0` turns this off.
2. **Early loading recovers after memory pressure.** MacSeek predicts which experts the next layer needs and loads them early. It stops doing that when macOS starts swapping. The original check compared against memory use at startup, so one burst of swap turned early loading off until restart. That made caches of 7 GB and up look slow. Now it pauses only while swap or compressed memory is growing.
3. **The cache forgets old experts sooner.** See [Long answers](#long-answers).

## Output quality

These changes do not use smaller weights or skip experts. With the same prompt chunk size, greedy output matched the original build exactly: 1,000 tokens at chunk 512 and 300 tokens at chunk 1,024.

Changing the prompt chunk size does change the text, in the original build too, because it changes rounding.

The `UD-IQ1_S` weights are compressed to roughly 1 to 2 bits in the experts. How much quality that costs compared with the full model has not been measured here.

## What did not help

Measured with a 3 GB cache unless noted. All gave the same text.

| Change | Result |
|---|---|
| Speculative decoding | Slower: 4.4 against 4.7 tok/s. Few drafts were accepted. |
| Early loading off | Slower: 3.5 against 4.7 tok/s |
| Predicting two layers ahead | Slower. More reads, little gain. |
| Loading 4, 6 or 10 experts early instead of 8 | No gain, also at 7 GB |
| LRU or exact LFU | No gain |
| 16 read threads instead of 8 | No gain |

## Tips

- Restart before a long session and close large apps. Memory already in swap slows everything down.
- If swap keeps growing, use a smaller cache: `MACSEEK_ARENA_GB=6 tools/serve.sh`.
- At temperature 0 the model can repeat itself until it runs out of room. One 47,657-token answer probably did. Use 0.6 or higher for long answers. If you measure speed, check the text for loops, because repeated text runs faster.
- Use Chat mode for everyday questions. High thinking can write thousands of tokens before it answers.
- Generating text only reads from the SSD, so it does not wear it out the way writing does. Heavy swapping does write.
