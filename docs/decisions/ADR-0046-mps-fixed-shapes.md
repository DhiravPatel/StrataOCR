# ADR-0046: Fixed batch shapes and a length-aware LSTM on Apple GPUs

## Status
**Accepted (2026-12-25), session 43; decisions 5 to 10 added 2026-12-26.** Implemented and tested (`tests/unit/test_batch_shapes.py`,
`tests/unit/test_bilstm_by_length.py`, `tests/unit/test_mps_step.py`).

## Context
Cutting words from the round-3 pages ran in three processes. After about 1,000 pages each had grown to about 23 GB, the
machine had 41 GB of swap in use, and every job on it slowed down, the page pipeline to 5 to 10 s per page. Causes:
- The MPS backend compiles a program for every input shape it meets and keeps it for the life of the process. Batches
  were as wide as their widest word and as long as the number of words left, so nearly every batch was a new shape:
  about 20 MB more per call in a small test, against a plateau at 139 MB with fixed shapes.
- The allocator keeps freed buffers. Every new page size left about 1 GB behind in the detector.
- `pack_padded_sequence` runs the LSTM step by step on MPS.

## Decision
1. `recognition/inference.py`: batches are padded up to one of 9 widths (64 to 1024) and 4 row counts (8 to 64);
   padding rows are cut off the output. The model already masks by true width.
   Since 2026-12-28 only MPS gets the row counts; other devices get the widths alone (ADR-0028 amendment).
2. `core/device.py`: `trim_device_cache` returns unused buffers when the allocator holds more than 1.5 GB beyond what is
   in use. The detector calls it after each page. With more than one partner (ADR-0041) the limit is 1.5 GB per
   partner, because every recognizer works in buffers of its own. It is checked when the next page starts, so a page can
   end above it (4.9 GB was seen once with three readers).
3. `recognition/model.py`: on MPS, `bilstm_by_length` runs the two directions as plain LSTMs and reverses each row by its
   own length. Weights, outputs and gradients equal the packed LSTM (tested on CPU and MPS); other devices are unchanged.
4. `training/data.py`: training batches are padded to 32 widths (`batch_width`: steps of 16, 32 and 64) instead of any
   multiple of 4. The trainer also returned unused buffers at every log step; decision 10 replaces that.
5. `training/mps_step.py`: with AdamW and no gradient accumulation, a recognizer training step on MPS is only queued, at
   most two ahead (`STEPS_IN_FLIGHT`). The old step emptied the GPU queue several times: image copy, LSTM lengths,
   `nn.CTCLoss` and two finite checks. Now the GPU itself leaves the weights alone when the loss or the gradient norm is
   not finite, clipping and AdamW are one small kernel per tensor, and the CTC loss is the same recursion without
   blocking copies. Everything queued is read before a log, evaluation, checkpoint or stop, after a blocking wait that
   raises the error of failed GPU work. Other devices and optimizers keep the old step.
6. `pipeline/mps_batch_norm.py`: the pipeline replaces the 126 batch-norm layers of its page models on Apple GPUs by one
   small Metal kernel that works in place. MPSGraph no longer compiles and keeps a program for every layer and shape.
   The kernel gives PyTorch's numbers bit for bit on macOS 27 with torch 2.15. Other devices and training are unchanged.
7. `pipeline/ocr.py`: a page that looks upright is read once, before its direction is checked, and the direction score
   of the 24-word sample is taken from that reading. The upside-down check is skipped when no reading could win (upright
   score + `orientation_margin` above 1). Word scores depend a little on the batch. When a decision would change if the
   sum of the sample scores moved by 0.25, or by a tenth of what the sample falls short of a perfect reading, the sample
   is read on its own as before. A word that only the language model gave a text (`RecognitionOutput.seen` is False)
   counts as empty, as it does in the sample.
8. `recognition/language_model.py`: letter statistics are kept in sorted arrays, and the word search drops hopeless
   extensions early. `tests/unit/test_language_model.py` compares it with a search without shortcuts.
9. `training/data.py::for_workers`: loader workers get the image paths, texts and targets of all samples as a few arrays in
   shared memory instead of their own copy of every record object, and the trainer drops its record objects once the
   batches are planned. Every batch stays the same bit for bit (`tests/unit/test_training_startup.py`).
10. `core/device.py::set_training_gpu_limit`, `training/recognition.py::_trim_gpu_memory`: for recognizer training, `strataocr train` sets the soft
   limit of PyTorch's own allocator (`PYTORCH_MPS_LOW_WATERMARK_RATIO`, 0.3 of the recommended GPU memory, 5.7 GB on this
   machine), above which it returns buffer heaps that are completely free and commits its work more often. `torch.mps.empty_cache()` is only an emergency brake: above
   8 GB of unused memory, and at most once per 2,000 steps. Reason: `empty_cache()` also deletes every compiled program,
   and compiled programs count as "unused" memory. With the old limit of 3 GB the programs alone reached it, so the trainer
   deleted them at the log steps and compiled them again. The training log now shows `mps_driver_gb`. The detection,
   layout, table and classification trainers keep PyTorch's default limit: they were never measured with the lower one.

## Evidence
- Training step of the wide recognizer, old and new LSTM interleaved on the same real words, on a busy machine:
  80 → 113 samples/s at batch 32, 44 → 87 at batch 64.
- Page pipeline: about 1.4 s per page on a busy machine. Not comparable with earlier latency reports; use
  `strataocr models latency-ab` on a quiet host before quoting a speed.
- Training memory: the first start of `rec-v20-wide` grew from 15 to 17 GB between steps 500 and 700. In a test on real
  words, each new batch width added about 50 MB that is never freed and some seconds of compiling: within 85 s, free widths
  gave 45 steps, 31 widths and 5.1 GB and were still growing; fixed widths gave 95 steps, 17 widths and 4.2 GB.
- Queued step, checked by a second agent with its own scripts: about **1.2x** faster in the full training loop (17 rounds
  interleaved, median 1.24, quartiles 1.09 to 1.34, load 200 to 330; loader time not included). Weights, moments, batch-norm
  statistics and logged losses are bit-identical over 14 to 24 steps, also after a resume.
- Accuracy: see "Full pipeline run" in ADR-0045; the runs there use these changes.
- Page reading, decisions 6 to 8, old and new code in turn in one process on a busy machine (load 55 to 190): 60 fresh
  real validation pages, wall time **1.58x** faster (95 % interval 1.40 to 1.79), CPU time 1.61x (1.44 to 1.81). An
  earlier run by another agent on 34 other pages gave 1.52x (1.24 to 1.86). Not measured on a quiet machine.
- The output does not change: 156 of the 220 validation pages (all ten languages) are identical in every field except
  ids and timings, and so are 61 further cases (turned, tilted and damaged pages, other settings). After the last
  changes to the direction score, 6 pages and 7 hard cases were compared again, all identical.
- Direction score, page reading against the separate sample: the sum of 24 scores moved by at most 0.12 on upright pages
  and by up to 0.40 on upside-down pages, whose words read badly.
- Decision 9: `rec-v20-wide` has 2.05 million samples. With record objects each of its 4 workers took 5.5 GB and the trainer
  7.3 GB, about 29 GB on a 24 GB machine: 20 GB of swap, up to 9 minutes to start each worker and 25 samples/s (2026-12-26).
  A worker is now sent about 15 KB. On 113,728 records the objects take 243 MB and the arrays 43 MB, once for all workers.
- Decision 10 (2026-12-26): in 7 samples of the old trainer over about three minutes, all showed it deleting or
  compiling programs and none showed it waiting for data. Same run and machine, resumed from the same step: 25 samples/s
  before (steps 1,100 to 1,850, load 97 to 170), **58** after (steps 2,050 to 3,500, load 118 to 195, other tests running
  beside it for most of the time). A small model on 16 widths: 5 against 17 to 21 steps/s. The process grew from 5.7 GB to
  9.4 GB at step 3,500, 6.7 GB of it GPU memory. The number of batch shapes (32 widths) bounds the compiled programs; the
  brake only sees unused GPU memory above 8 GB. Measured with the version before the 2,000-step distance was added; the
  brake had not fired in it. Not measured on a quiet machine.
- The page reader calls `empty_cache()` too (decision 2). In a short check it never reached its limit on the first 6
  validation pages, so the same fault was not seen there; a long run has not been checked.

## Consequences
- After a rejected (non-finite) step, the up to two steps already queued use the learning rate and bias correction of one
  step later; the counters end up the same.
- The non-blocking copies need torch 2.13 or later: older versions free the source too early (`pyproject.toml` says so).
- Small batches do some wasted work on padding; large ones do not change.
- Training batches carry a few more columns of white padding. Models trained before this change saw slightly less.
- A long-running process still keeps the programs of the shapes it has used, which is now a small, fixed number.
- An upside-down page is read twice, once in the wrong direction. Pages lying on their side are not read ahead.
- The stage time `recognize` includes that first reading, so stage times of turned pages are not comparable with earlier
  reports.
- The direction shortcut is measured, not proven: it could differ from the separate sample only if the scores move by
  more than the limit and the decision is that close.
