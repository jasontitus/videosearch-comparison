# Qwen3-VL-Embedding vs PE-Core — Head-to-Head

**Device:** mps (Apple M1 Ultra)  
**Corpus:** 7 videos, 513 frames @1 FPS (511s of video)

## Summary & verdict

- **All three pipelines are working correctly.** Every pipeline's 513 vectors are
  unit-normalized, NaN-free, 100% unique, and image→image retrieval clusters by
  video and timestamp — so the numbers below reflect real embeddings, not error
  fallbacks.
- **Throughput (M1 Ultra / MPS):** PE-Core **17.2 fps** vs Qwen **2B 1.68 fps** vs
  **8B 0.75 fps** — PE-Core is **~10× faster than 2B and ~23× faster than 8B**.
- **Ranking quality:** On semantically explicit queries (detention, handcuffing,
  federal agents) all three surface the correct ICE clip, but Qwen separates
  relevant from irrelevant far more decisively. Mean top-1→top-5 score gap:
  PE-Core **0.015** (nearly flat) vs Qwen 2B **0.034** / 8B **0.037** — PE-Core's
  ranking is compressed/low-confidence, Qwen's is more discriminative.
  Qwen and PE-Core pick the same top video on only **3/8** queries.
- ⚠️ **Absolute cosine is not comparable across models** — PE-Core (CLIP) uses a
  contrastive temperature that yields low cosines (~0.2) by construction, so
  "0.48 vs 0.22" does **not** mean Qwen is 2× better. The fair cross-model signal
  is *within-model* separation (the gap above) plus whether the top hit matches
  intent — both favor Qwen.
- **2B ≈ 8B for this corpus.** They disagree on 4/8 top videos and the 2B actually
  shows higher, cleaner scores. The **2B is the sweet spot**: most of the semantic
  gain over PE-Core at **2.2× the speed of 8B and half the storage** (2048 vs 4096-dim).
- **Recommendation:** keep **PE-Core** for cheap, high-throughput first-pass indexing
  at scale; reach for **Qwen 2B** as a semantic re-ranker or when query understanding
  matters (compositional/abstract queries). The **8B** is not worth ~2× the cost over
  the 2B on this data.
- **Caveats:** 7-video, topically homogeneous corpus (all ICE/immigration) with no
  ground-truth relevance labels — this is **directional**, not a benchmark. A rigorous
  eval needs labeled judgments over a more diverse corpus.
- **Follow-up:** an **MLX-VLM** path (Qwen3-VL is supported in mlx-vlm 0.5.0) could
  speed the 2B/8B on Apple Silicon, but only if its vectors are validated against this
  PyTorch reference first (see note at bottom).

## Throughput

| Pipeline | Dim | Frames | Load (s) | Embed (s) | Frames/s | ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| **PE-Core L14** | 1024 | 513 | 5.1 | 29.9 | 17.15 | 58 |
| **Qwen3-VL-Embedding 2B** | 2048 | 513 | 12.4 | 304.6 | 1.68 | 594 |
| **Qwen3-VL-Embedding 8B** | 4096 | 513 | 44.9 | 682.9 | 0.75 | 1331 |

## Top result per query

| Query | PE-Core L14 | Qwen3-VL-Embedding 2B | Qwen3-VL-Embedding 8B |
|---|---|---|---|
| a police officer detaining a person | 0.251 · t=38s · 1qjjlzl_ICE kidnapping | 0.543 · t=13s · 1qjjlzl_ICE kidnapping | 0.497 · t=12s · 1qjjlzl_ICE kidnapping |
| a person being handcuffed | 0.229 · t=5s · 1qjjlzl_ICE kidnapping | 0.484 · t=13s · 1qjjlzl_ICE kidnapping | 0.480 · t=12s · 1qjjlzl_ICE kidnapping |
| a distressed family with young children | 0.203 · t=2s · 1qjng9o_ICE follows mo | 0.360 · t=2s · 1qjjlzl_ICE kidnapping | 0.333 · t=2s · 1qjng9o_ICE follows mo |
| people protesting in the street | 0.200 · t=0s · 1qjjlzl_ICE kidnapping | 0.474 · t=0s · 1qjjlzl_ICE kidnapping | 0.331 · t=20s · 1qjj8ll_Compton, CA (1 |
| a politician or official speaking to the press | 0.212 · t=3s · 1qjxfrk_Q_ Trump said  | 0.539 · t=142s · 1qjwu6d_Chris Murphy o | 0.403 · t=37s · 1qjwu6d_Chris Murphy o |
| a car driving on a city street | 0.210 · t=10s · 1qjj8ll_Compton, CA (1 | 0.480 · t=12s · 1qjlfpr_Biddeford Main | 0.366 · t=4s · 1qjng9o_ICE follows mo |
| someone recording video on a phone | 0.188 · t=0s · 1qjng9o_ICE follows mo | 0.450 · t=32s · 1qjjlzl_ICE kidnapping | 0.293 · t=32s · 1qjjlzl_ICE kidnapping |
| federal agents in tactical vests | 0.237 · t=6s · 1qjjlzl_ICE kidnapping | 0.504 · t=8s · 1qjlfpr_Biddeford Main | 0.387 · t=63s · 1qjj8ll_Compton, CA (1 |

## Full top-5 per query


### a police officer detaining a person

**PE-Core L14**
1. `0.2510`  t=38s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.2470`  t=26s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.2457`  t=40s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.2428`  t=39s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.2388`  t=28s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 2B**
1. `0.5433`  t=13s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.5401`  t=27s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.5336`  t=8s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.5305`  t=26s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.5300`  t=14s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 8B**
1. `0.4970`  t=12s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.4735`  t=8s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.4499`  t=13s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.4418`  t=14s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.4411`  t=11s  1qjjlzl_ICE kidnapping a teenager with a media cre


### a person being handcuffed

**PE-Core L14**
1. `0.2294`  t=5s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.2202`  t=44s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.2202`  t=40s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.2192`  t=39s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.2178`  t=23s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 2B**
1. `0.4840`  t=13s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.4709`  t=4s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.4698`  t=8s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.4691`  t=2s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.4654`  t=27s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 8B**
1. `0.4797`  t=12s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.4505`  t=8s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.4470`  t=4s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.4428`  t=11s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.4404`  t=13s  1qjjlzl_ICE kidnapping a teenager with a media cre


### a distressed family with young children

**PE-Core L14**
1. `0.2029`  t=2s  1qjng9o_ICE follows mother home and kidnaps her af
2. `0.1981`  t=3s  1qjng9o_ICE follows mother home and kidnaps her af
3. `0.1942`  t=1s  1qjng9o_ICE follows mother home and kidnaps her af
4. `0.1869`  t=0s  1qjng9o_ICE follows mother home and kidnaps her af
5. `0.1804`  t=16s  1qjj8ll_Compton, CA (1_21_26).

**Qwen3-VL-Embedding 2B**
1. `0.3600`  t=2s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.3557`  t=0s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.3535`  t=39s  1qjj8ll_Compton, CA (1_21_26).
4. `0.3533`  t=15s  1qjj8ll_Compton, CA (1_21_26).
5. `0.3524`  t=2s  1qjng9o_ICE follows mother home and kidnaps her af

**Qwen3-VL-Embedding 8B**
1. `0.3326`  t=2s  1qjng9o_ICE follows mother home and kidnaps her af
2. `0.3003`  t=1s  1qjng9o_ICE follows mother home and kidnaps her af
3. `0.2988`  t=0s  1qjng9o_ICE follows mother home and kidnaps her af
4. `0.2640`  t=74s  1qjj8ll_Compton, CA (1_21_26).
5. `0.2569`  t=71s  1qjj8ll_Compton, CA (1_21_26).


### people protesting in the street

**PE-Core L14**
1. `0.2000`  t=0s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.1917`  t=6s  1qjj8ll_Compton, CA (1_21_26).
3. `0.1857`  t=24s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.1852`  t=10s  1qjj8ll_Compton, CA (1_21_26).
5. `0.1830`  t=21s  1qjj8ll_Compton, CA (1_21_26).

**Qwen3-VL-Embedding 2B**
1. `0.4743`  t=0s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.4245`  t=1s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.4237`  t=23s  1qjj8ll_Compton, CA (1_21_26).
4. `0.4195`  t=26s  1qjj8ll_Compton, CA (1_21_26).
5. `0.4148`  t=2s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 8B**
1. `0.3310`  t=20s  1qjj8ll_Compton, CA (1_21_26).
2. `0.3159`  t=1s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.3149`  t=22s  1qjj8ll_Compton, CA (1_21_26).
4. `0.3140`  t=0s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.3139`  t=15s  1qjjlzl_ICE kidnapping a teenager with a media cre


### a politician or official speaking to the press

**PE-Core L14**
1. `0.2117`  t=3s  1qjxfrk_Q_ Trump said that ICE has made some mista
2. `0.2100`  t=10s  1qjxfrk_Q_ Trump said that ICE has made some mista
3. `0.2091`  t=9s  1qjxfrk_Q_ Trump said that ICE has made some mista
4. `0.2086`  t=4s  1qjxfrk_Q_ Trump said that ICE has made some mista
5. `0.2083`  t=6s  1qjxfrk_Q_ Trump said that ICE has made some mista

**Qwen3-VL-Embedding 2B**
1. `0.5387`  t=142s  1qjwu6d_Chris Murphy observes immigration court an
2. `0.5387`  t=62s  1qjwu6d_Chris Murphy observes immigration court an
3. `0.5376`  t=102s  1qjwu6d_Chris Murphy observes immigration court an
4. `0.5359`  t=114s  1qjwu6d_Chris Murphy observes immigration court an
5. `0.5358`  t=156s  1qjwu6d_Chris Murphy observes immigration court an

**Qwen3-VL-Embedding 8B**
1. `0.4032`  t=37s  1qjwu6d_Chris Murphy observes immigration court an
2. `0.4001`  t=31s  1qjwu6d_Chris Murphy observes immigration court an
3. `0.3888`  t=146s  1qjwu6d_Chris Murphy observes immigration court an
4. `0.3849`  t=176s  1qjwu6d_Chris Murphy observes immigration court an
5. `0.3831`  t=56s  1qjwu6d_Chris Murphy observes immigration court an


### a car driving on a city street

**PE-Core L14**
1. `0.2097`  t=10s  1qjj8ll_Compton, CA (1_21_26).
2. `0.2084`  t=8s  1qjj8ll_Compton, CA (1_21_26).
3. `0.2066`  t=74s  1qjj8ll_Compton, CA (1_21_26).
4. `0.2053`  t=37s  1qjj8ll_Compton, CA (1_21_26).
5. `0.2051`  t=33s  1qjj8ll_Compton, CA (1_21_26).

**Qwen3-VL-Embedding 2B**
1. `0.4805`  t=12s  1qjlfpr_Biddeford Maine ICE Threatens Family
2. `0.4643`  t=18s  1qjlfpr_Biddeford Maine ICE Threatens Family
3. `0.4426`  t=60s  1qjj8ll_Compton, CA (1_21_26).
4. `0.4406`  t=6s  1qjj8ll_Compton, CA (1_21_26).
5. `0.4377`  t=11s  1qjlfpr_Biddeford Maine ICE Threatens Family

**Qwen3-VL-Embedding 8B**
1. `0.3656`  t=4s  1qjng9o_ICE follows mother home and kidnaps her af
2. `0.3577`  t=6s  1qjj8ll_Compton, CA (1_21_26).
3. `0.3475`  t=1s  1qjng9o_ICE follows mother home and kidnaps her af
4. `0.3349`  t=3s  1qjng9o_ICE follows mother home and kidnaps her af
5. `0.3348`  t=69s  1qjj8ll_Compton, CA (1_21_26).


### someone recording video on a phone

**PE-Core L14**
1. `0.1882`  t=0s  1qjng9o_ICE follows mother home and kidnaps her af
2. `0.1796`  t=1s  1qjng9o_ICE follows mother home and kidnaps her af
3. `0.1773`  t=2s  1qjng9o_ICE follows mother home and kidnaps her af
4. `0.1678`  t=6s  1qjlfpr_Biddeford Maine ICE Threatens Family
5. `0.1632`  t=0s  1qjlfpr_Biddeford Maine ICE Threatens Family

**Qwen3-VL-Embedding 2B**
1. `0.4500`  t=32s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.4375`  t=30s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.4306`  t=31s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.4036`  t=27s  1qjjlzl_ICE kidnapping a teenager with a media cre
5. `0.3994`  t=26s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 8B**
1. `0.2933`  t=32s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.2825`  t=30s  1qjjlzl_ICE kidnapping a teenager with a media cre
3. `0.2797`  t=31s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.2669`  t=10s  1qjj8ll_Compton, CA (1_21_26).
5. `0.2667`  t=0s  1qjng9o_ICE follows mother home and kidnaps her af


### federal agents in tactical vests

**PE-Core L14**
1. `0.2375`  t=6s  1qjjlzl_ICE kidnapping a teenager with a media cre
2. `0.2246`  t=10s  1qjlfpr_Biddeford Maine ICE Threatens Family
3. `0.2221`  t=7s  1qjjlzl_ICE kidnapping a teenager with a media cre
4. `0.2179`  t=8s  1qjlfpr_Biddeford Maine ICE Threatens Family
5. `0.2162`  t=5s  1qjjlzl_ICE kidnapping a teenager with a media cre

**Qwen3-VL-Embedding 2B**
1. `0.5036`  t=8s  1qjlfpr_Biddeford Maine ICE Threatens Family
2. `0.4885`  t=1s  1qjlfpr_Biddeford Maine ICE Threatens Family
3. `0.4515`  t=7s  1qjlfpr_Biddeford Maine ICE Threatens Family
4. `0.4426`  t=4s  1qjlfpr_Biddeford Maine ICE Threatens Family
5. `0.4277`  t=63s  1qjj8ll_Compton, CA (1_21_26).

**Qwen3-VL-Embedding 8B**
1. `0.3873`  t=63s  1qjj8ll_Compton, CA (1_21_26).
2. `0.3680`  t=67s  1qjj8ll_Compton, CA (1_21_26).
3. `0.3587`  t=14s  1qjj8ll_Compton, CA (1_21_26).
4. `0.3578`  t=4s  1qjlfpr_Biddeford Maine ICE Threatens Family
5. `0.3566`  t=68s  1qjj8ll_Compton, CA (1_21_26).

---

## Methodology

- **Models:** `Qwen/Qwen3-VL-Embedding-2B` (2048-dim) and `-8B` (4096-dim), the
  contrastively fine-tuned embedding checkpoints, loaded via `sentence-transformers`
  (fp16, MPS). Frames embedded as image "documents" (default `"Represent the user's
  input."` wrap); queries embedded with the instruction *"Retrieve images or text
  relevant to the user's query."* PE-Core L14-336 (1024-dim) as the existing baseline.
- **Pipeline code** is shared with the web app (`app/pipelines/qwen3vl.py`); the
  comparison runner is `compare_qwen_pe.py`. Raw tables above are generated by that
  script; the *Summary & verdict* is curated on top of them.
- **Search:** 1-FPS frames, pgvector cosine (`<=>`), top-5 per query. Each pipeline
  uses its own text encoder (vector-space isolation) — no cross-model vector mixing.

## MLX follow-up (not yet run)

`mlx-vlm 0.5.0` / `mlx-lm 0.31.3` now support the `qwen3_vl` architecture, which could
accelerate these embedders on Apple Silicon. **Caveat:** that support is for the *base*
Qwen3-VL generative model. `Qwen3-VL-Embedding` is a fine-tuned model with a specific
pooling head + instruction wrapping; mean-pooling base-model hidden states in MLX would
reproduce the **alignment gap** seen with Gemma 4, not these results. A valid MLX port
must load the fine-tuned embedding weights and match their pooling, then be validated
for cosine agreement against this PyTorch reference before its numbers can be trusted.
