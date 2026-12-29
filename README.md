# Sandeep Vijayarao

**Product-minded software engineer, Applied AI.** I find the user problem, decide what to build and what to cut, then build it end to end (on-device models, agents, evals) and measure whether it helped.

I've shipped AI that runs on the device (iOS, Android and macOS apps) and a router that sends each request to the right model, local or cloud. Each one starts from a user problem and ends with an evaluation of whether it solved it, including when the answer is "this didn't help." MS CS at Northeastern (May 2027). Apple Swift Student Challenge 2026 Winner, for Anu.

[Sandeep Vijayarao](https://sandeepvijayarao.com) (portfolio) · [Evals portfolio](https://github.com/sandeepvijayarao09/evals-portfolio) · [LinkedIn](https://www.linkedin.com/in/sandeepvijayarao/) · sandeepvijayarao09@gmail.com

Every system I build gets an evaluation study, with baselines, confidence intervals and limits, collected in **[evals-portfolio](https://github.com/sandeepvijayarao09/evals-portfolio)**. It covers 22 systems, and CI checks every reported number against its source repo.

---

## Selected work

**[DeviceControlSlm](https://github.com/sandeepvijayarao09/DeviceControlSlm)**: a small language model for on-device phone and Mac control
- I trained a ~4.1M-parameter transformer from scratch (my own architecture, tokenizer and weights) and compared it with LoRA-tuned Qwen2.5-0.5B on DeviceControlBench, a benchmark I built.
- **Result:**
  - Familiar phrasing (in-distribution): the scratch model wins, 67.2% vs 51.6% (43 vs 33 of 64 tasks, McNemar p = 0.013).
  - New phrasing (held out): the lead disappears, 32.7% vs 36.4% (18 vs 20 of 55, p = 0.82), a statistical tie.
  - Only the scratch model's drop is significant, which points to pretraining as the source of robustness.
- **Method:** a held-out phrasing split, a train/test contamination gate, confidence intervals, paired McNemar tests, and a confirmation gate that kept the unsafe-execution rate at 0% for every model.
- `PyTorch` `LoRA` `MLX` `Core ML` `App Intents`

**[cu-env (`browser-computer-use-env`)](https://github.com/sandeepvijayarao09/browser-computer-use-env)**: a Gymnasium computer-use RL environment over a sandboxed headless browser
- 7 sparse-reward web tasks (`login`, `checkout`, `wizard`, `inbox`, `orders_table`, `todo`, `scroll_find`) driving headless Chromium via Playwright with `800×600` RGB screenshots + viewport accessibility trees.
- **Result (Wilson 95% CI):**
  - Privileged oracle: 70/70 = 100% (95–100%).
  - LLM agent (Claude Haiku, axtree only): 13/21 = 62% (41–79%).
  - Scripted agent: 5/70 = 7% (3–16%); random: 0/70 = 0%.
- **Method:** a CI-enforced validator runs 196 episodes across all 7 tasks (`35/35` solvable, `14/14` byte-identical replays on pixels + axtree, `0/140` successes across three reward-hacking probes) with strict `http://task.local/` route interception.
- `Python` `Gymnasium` `Playwright` `Headless Chromium`

**[RAG From Scratch](https://github.com/sandeepvijayarao09/rag-from-scratch)**: which RAG techniques actually improve retrieval? Ten measured on BEIR SciFact (nDCG@10), built from scratch with no frameworks
- **Result:** a strong reranker is the clear win. Qwen3-Reranker-4B adds +0.110 on BM25 keyword search and +0.044 on dense retrieval, both significant.
- **Method:** 300 test queries, paired bootstrap 95% CIs with Holm correction, three embedding models and three rerankers. I checked the baseline (`bge-base`, 0.759) against the published figure before building on it, and tuned anything tunable on the train split only.
- **Other findings:** on this benchmark, LLM query rewriting (HyDE, step-back, decomposition) did not help and lowered nDCG@10; chunking, RRF, multi-query, contextual retrieval and late interaction made no detectable difference; CRAG-style document grading scored 0.50 balanced accuracy.
- **Methodology note:** v2 re-tested every v1 result with paired statistics and corrected the conclusions that raw means had overstated.
- `Python` `BEIR` `bge` `Qwen3` `cross-encoders` · [interactive guide](https://sandeepvijayarao.com/RAG/)

**[Anu](https://github.com/sandeepvijayarao09/Anu-iOS)**: an on-device agent for iOS, and the Swift Student Challenge 2026 winner
- Gemma 4 E4B runs locally through LiteRT.
- An on-device router (NLEmbedding nearest-centroid) picks the task type, model and tools for each message. It scores 91.7% on a 60-case eval.
- It reaches the cloud only as an optional fallback, with personal information scrubbed first.
- 317 unit tests run in CI.
- `Swift 6` `LiteRT` `Gemma` `ReAct`

**[NeuroRecursion](https://github.com/sandeepvijayarao09/neurorecursion)**: agents that keep a frozen brain-computer-interface (BCI) decoder usable across days without new labels (Crusoe × Cerebral Valley hackathon, Oct 2026)
- Tested on real recordings from human BCI users (FALCON H1), over 7 held-out days.
- With no labels, the agents beat the frozen decoder on 6 of 7 days: mean velocity R² −0.016 vs −0.062.
- Few-shot recalibration, which does need labels, still does better at +0.106.
- `Python` `Nemotron` `Crusoe Inference`

**[closed-loop-bps](https://github.com/sandeepvijayarao09/closed-loop-bps)**: does offline decoding accuracy predict how well a brain-computer interface (BCI) cursor actually works?
- I built cursor decoders on NLB MC_Maze, replicated the results on MC_RTT, and scored them in a simulated Webgrid task (BPS: bits per second).
- **Result:**
  - A lag-augmented Kalman filter reached 3.07 BPS [2.97, 3.16], against a 9.24 BPS oracle.
  - GRUs with higher offline R² (0.85–0.88) reached only 0.47–0.79 BPS.
  - So offline accuracy is a poor guide to closed-loop control.
- **Method:** every table and figure is regenerated from committed JSON, and C++/Python parity tests run in CI.
- `PyTorch` `Kalman filters` `GRU` `C++` `NLB`

**[Dual LLM Router](https://github.com/sandeepvijayarao09/dual-llm-system)**: a cascade router that decides whether each query goes to GPT-4o-mini or GPT-4o
- The router scores 92.6% routing accuracy.
- My follow-up ablation found that a one-line word-count rule gets 89.7%, and the confidence intervals overlap.
- Almost all of the router's gain comes from length features. The cause is a benchmark artifact, documented in FINDINGS.md.
- `scikit-learn` `OpenAI`

**[meeting-bot](https://github.com/sandeepvijayarao09/meeting-bot)**: a local-first meeting notetaker for macOS
- Whisper transcribes on-device, with speaker attribution, so no audio leaves the Mac.
- Ships as a signed release with a SwiftUI app, a CLI and a Chrome extension.
- `Whisper` `SwiftUI` `Python`

### More projects

**On-device & native apps**

| Project | What it is |
|---|---|
| [Anu for Android](https://github.com/sandeepvijayarao09/Android_ANU) | The Android version of Anu, a private assistant that runs on the phone (Kotlin) |
| [Notova for iPhone and Mac](https://github.com/sandeepvijayarao09/notova-ios) | Records voice notes, then transcribes and summarizes them on the device (Apple Speech, Foundation Models, MLX Gemma) |
| [Notova for Android](https://github.com/sandeepvijayarao09/notova-android) | The same app on Android, using Gemma 3n through LiteRT-LM and Gemini Nano |
| [Autodoc](https://github.com/sandeepvijayarao09/Autodoc) | A macOS menu-bar app that keeps a running work log for each project, using a local Gemma vision model |
| [TaxiApp](https://github.com/sandeepvijayarao09/TaxiApp) | Ride-hailing SwiftUI client with MapKit routing and a Vapor dispatch server with a type-safe ride state machine |

**AI tools**

| Project | What it is |
|---|---|
| [Agent-Certifier](https://github.com/sandeepvijayarao09/Agent-Certifier) | A security scanner for AI-agent code: 60 checks, mapped to the OWASP Agentic and LLM Top 10 |
| [autofill-pro](https://github.com/sandeepvijayarao09/autofill-pro) | A Chrome extension that fills job applications in one click: 44 profile fields, tested on 46 job sites and applicant-tracking systems |

**Hackathons**

| Project | What it is |
|---|---|
| [Omni-Axon](https://github.com/sandeepvijayarao09/Omni-Axon) | Built at the Stanford x DeepMind hackathon. A Gemini orchestrator that routes each request to a direct answer, a saved multi-agent workflow, or a new agent team |
| [omniq](https://github.com/sandeepvijayarao09/omniq) | Built at the SFTW Harness Engineering hackathon. A governed AI assistant for organizations, on MongoDB Atlas, whose harness improves itself |

---

## Open-source contributions

**Merged (31):**
- **apple/swift-collections** (11): fixed a double destroy in `UniqueDictionary.updateValue(forKey:with:)` ([#836](https://github.com/apple/swift-collections/pull/836)), `memoizedValue` returning another key's value ([#835](https://github.com/apple/swift-collections/pull/835)), an empty root left behind after root-key removal in sorted collections ([#829](https://github.com/apple/swift-collections/pull/829)), `BitSet(bitPattern:)` keeping sign-extension bits ([#846](https://github.com/apple/swift-collections/pull/846)), a `BitSet[members:]` trap on ranges ending at `Int.max` ([#847](https://github.com/apple/swift-collections/pull/847)), elements deinitialized when a `TrailingElements` initializer throws ([#848](https://github.com/apple/swift-collections/pull/848)) and a wrong `Rope` fast path for shared leaves ([#858](https://github.com/apple/swift-collections/pull/858)), plus [#838](https://github.com/apple/swift-collections/pull/838) and [#831](https://github.com/apple/swift-collections/pull/831). Also added differential fuzz tests for the hashed and sorted containers ([#837](https://github.com/apple/swift-collections/pull/837), [#839](https://github.com/apple/swift-collections/pull/839)).
- **swiftlang/swift-subprocess** (9): fixed pipe FD leaks on creation failure ([#394](https://github.com/swiftlang/swift-subprocess/pull/394)) and `/dev/fd` fallback descriptor inheritance ([#396](https://github.com/swiftlang/swift-subprocess/pull/396)), reset child signal dispositions with `rt_sigaction` ([#395](https://github.com/swiftlang/swift-subprocess/pull/395)) and set child IDs via raw Linux syscalls ([#401](https://github.com/swiftlang/swift-subprocess/pull/401)), closed the Windows server pipe end on `CreateFileW` failure ([#402](https://github.com/swiftlang/swift-subprocess/pull/402)) and input writer on failure ([#391](https://github.com/swiftlang/swift-subprocess/pull/391)), preserved split UTF-16/UTF-32 code units across reads ([#399](https://github.com/swiftlang/swift-subprocess/pull/399)), avoided reserving the full output limit upfront ([#404](https://github.com/swiftlang/swift-subprocess/pull/404)), and documented `maxLineLength` separator accounting ([#400](https://github.com/swiftlang/swift-subprocess/pull/400)).
- **google/adk-go** (2): ran tool callbacks for streaming tools ([#2485](https://github.com/google/adk-go/pull/2485)) and pinned panic-text isolation from the model ([#2487](https://github.com/google/adk-go/pull/2487)).
- **google/agentmesh** (1): preserved content-filter stop reasons across the Anthropic boundary ([#1021](https://github.com/google/agentmesh/pull/1021)).
- **ml-explore/mlx-swift**: fixed an `asMTLBuffer` crash on zero-size arrays ([#522](https://github.com/ml-explore/mlx-swift/pull/522)). **ml-explore/mlx-swift-lm**: fixed GLM-OCR on small images by matching `smart_resize` rounding ([#764](https://github.com/ml-explore/mlx-swift-lm/pull/764)).
- **keras-team/keras**: removed a `UnitNormalization` graph break under `torch.compile` ([#24159](https://github.com/keras-team/keras/pull/24159)).
- **tensorflow/tflite-micro**: int8 `SPACE_TO_BATCH_ND` padding now uses the output zero point ([#3973](https://github.com/tensorflow/tflite-micro/pull/3973)).
- **huggingface/swift-jinja**: added the `capitalize` string method ([#112](https://github.com/huggingface/swift-jinja/pull/112)).
- **NVIDIA/Personal-AI-Router** ([#199](https://github.com/NVIDIA/Personal-AI-Router/pull/199)), **aurelio-labs/semantic-router** ([#827](https://github.com/aurelio-labs/semantic-router/pull/827)) and **electrikmilk/cherri** ([#244](https://github.com/electrikmilk/cherri/pull/244)).

**In review (33):** Apple (container, containerization, coremltools, swift-collections, swift-distributed-actors, swift-numerics), swiftlang/swift-subprocess, Google (adk-go, mcp-toolbox, mcp-security, LiteRT, litert-torch), A2A (a2a-python, a2a-js), NVIDIA (auto-ontology, llm-router, Switchyard), Microsoft (onnxruntime, onnxruntime-genai), LiteLLM and Argmax. [All PRs](https://github.com/pulls?q=is%3Apr+author%3Asandeepvijayarao09+-user%3Asandeepvijayarao09)

---

## Research

**Publication:** co-author, *Real-Time Human Pose Estimation Using Media-Pipe an Artificial Intelligence Applications in Health and Fitness*, IEEE AISP 2024 ([doi:10.1109/AISP61711.2024.10870725](https://doi.org/10.1109/AISP61711.2024.10870725))

- **Brain–computer interfaces:** [neurorecursion](https://github.com/sandeepvijayarao09/neurorecursion) · [falcon-stability](https://github.com/sandeepvijayarao09/falcon-stability) · [closed-loop-bps](https://github.com/sandeepvijayarao09/closed-loop-bps) · [spike-edge](https://github.com/sandeepvijayarao09/spike-edge)
- **LLM evaluation, efficiency and training:** **[evals-portfolio](https://github.com/sandeepvijayarao09/evals-portfolio)** (every system's evaluation, with baselines, CIs and limits) · [rag-from-scratch](https://github.com/sandeepvijayarao09/rag-from-scratch) · [dual-llm-system](https://github.com/sandeepvijayarao09/dual-llm-system) · [DeviceControlSlm](https://github.com/sandeepvijayarao09/DeviceControlSlm) · [vllm-quant-bench](https://github.com/sandeepvijayarao09/vllm-quant-bench) · [attention-variants-bench](https://github.com/sandeepvijayarao09/attention-variants-bench) · [multi-gpu-training-scaling](https://github.com/sandeepvijayarao09/multi-gpu-training-scaling) · [protein-lm-distributed-finetune](https://github.com/sandeepvijayarao09/protein-lm-distributed-finetune) · llm-eval-finetuning (code private)
- **Agents, grounding and vision:** [browser-computer-use-env](https://github.com/sandeepvijayarao09/browser-computer-use-env) · [screenshot-ui-grounding](https://github.com/sandeepvijayarao09/screenshot-ui-grounding) · [cs6120-provenance](https://github.com/sandeepvijayarao09/cs6120-provenance) · vision-language-grounding (code private)

## Experience

**Work:** Open-source contributor (2026 – present) · Graduate Teaching Assistant, Northeastern University San Jose (Jan 2026 – present): CV & Pattern Recognition (Jan–Apr 2026), Generative AI and HCI (May–Sep 2026), Computer Vision (Sep 2026 – present), HCI (Oct 2026 – present) · AI Developer, Trominosoft, Hyderabad (Feb 2025 – Aug 2025) · Artificial Intelligence Intern, Infosys Springboard (Sep 2024 – Dec 2024) · Software Engineering Intern, Global Techno Solutions (Jan 2024 – Apr 2024)

**Community:** Core team and event facilitator, GDG Sunnyvale (2026 – present) · Organizer, *Zero to Agent: Oakland*, Vercel Community (Apr 2026) · Creator, ML/AI Zero to Hero (ongoing)

**Tools I use most:** PyTorch · Hugging Face · LoRA/PEFT · vLLM · MLX · LiteRT · Core ML · Swift · Kotlin · Python