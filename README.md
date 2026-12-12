# Qwen on 60 IFBench tasks across a Mac and an A100

We ran the same 60 prompts three times each on an Apple M4 Max and an NVIDIA A100. Each platform reproduced its own answers token for token. Across platforms, 57 of 60 answers differed in text and **3 of 60 (5%) changed strict grade**. A strict pass means the answer satisfied every instruction the IFBench grader checked.

The Mac passed 14 prompts in each run and the A100 passed 15. Both used the same Qwen3-30B-A3B-Instruct-2507 weights in bfloat16, identical input tokens and greedy decoding. The Mac used MLX and the A100 used PyTorch on CUDA, so the experiment measures the combined hardware and software difference. [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe)

## Inspect the three grade changes

| Task | Passed on | What differed |
| --- | --- | --- |
| [128, calculus](tasks/0128.json) | A100 | Both got 14. The Mac omitted the required sub-bullet under its conclusion. |
| [72, sentence position](tasks/0072.json) | A100 | The A100 put “eat” in the required sixth sentence. The Mac put it in the ninth. |
| [243, paragraph endings](tasks/0243.json) | Mac | Each paragraph had to end with its opening word. The A100’s last paragraph began with “Shall” and ended with “joye.” |

## Read or verify the data

- Browse all 60 tasks and their six grades in [results.csv](results.csv). To read the calculus answers with their original formatting, run `python3 verify.py --show 128`.
- Open a file in [tasks/](tasks/) for the prompt, input tokens, answer text, generated tokens and per-instruction grades. In each file, the six entries in `trials` record timings and refer to their answer in `outputs`. Follow a trial’s `output` key to its `text` and `strict_pass`. In [task 104](tasks/0104.json), all six trials link to the same answer, `c)`. Across the 60 files, 117 distinct outputs account for all 360 trials.
- See [experiment.json](experiment.json) for the selection, decoding settings and runtime versions. A100 task 245 used a different driver in run 1. Excluding it leaves the same three grade changes among 59 prompts.
- From this directory, run `python3 verify.py` to check the records and recompute the comparison. To rerun strict grading, use `python3 verify.py --grader /path/to/IFBench` in an environment with the pinned IFBench dependencies and NLTK resources installed. [Verification script](verify.py)

## Attribution

The prompts and grading instructions come from Ai2’s IFBench test set. We sampled 60 of its 300 prompts and generated the answers in this release. IFBench distributes its data under the Open Data Commons Attribution License 1.0. [IFBench source and licensing](https://github.com/allenai/IFBench/blob/36e538d6c7fd293a810c662db36f2e359f87855d/README.md#licensing) · [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/)

Valentina Pyatkin et al., *Generalizing Verifiable Instruction Following*, NeurIPS 2025. [Paper](https://arxiv.org/abs/2507.02833)
