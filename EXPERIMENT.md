# experiment plan

fixed before test generation on december 2 2026

question: does filtering weak parallel alignments improve shakespeare modernization at the same training budget?

compare copy input, bart-base trained on all eligible pairs, bart-base trained on filtered pairs, and three-shot llama 3.1 8b instruct. this narrows the proposal to two model families and an alignment ablation. paraphrase pretraining, gemma, reranking and a repeat of the assignment 3 t5 experiment are out of scope.

use the xu et al. corpus at the revision in `data/manifest.json`. hold out macbeth for validation and romeo and juliet plus the tempest for testing. remove pairs shorter than three words or longer than 128 bart tokens on either side. remove normalized text duplicates within and across splits, giving held-out plays priority. sample 256 validation pairs and 300 test pairs per test play using seed 266. retain all remaining training pairs.

filter training pairs only. retain source/reference minilm cosine at least 0.5 and word length ratio at most 2.5. these fixed thresholds are heuristic, not labels of alignment correctness. inspect both rejected and retained training pairs. do not filter the test set using alignment scores.

train both bart variants for 1,000 optimizer updates with nominal effective batch size 32, adamw, peak learning rate 0.00003, 60 warmup updates and linear decay. the final microbatch of an epoch can be smaller. select the checkpoint with lowest token-weighted validation loss at updates 250, 500, 750 and 1000. use one seed, 266. the comparison controls optimizer updates, not epochs. filtered training repeats examples more often.

decode bart with four beams and at most 128 new tokens. llama uses 4-bit weights, greedy decoding and at most 128 new tokens. choose three fixed demonstrations from filtered training data. freeze the prompt after checking format on validation examples. retain raw outputs and evaluate all output text after stripping surrounding whitespace only.

primary objective: improve reference chrF++ over the copy baseline while increasing the fraction classified as modern. a convincing gain requires positive paired 95% bootstrap intervals for both differences. report the same paired comparison for filtered versus raw bart. bootstrap within each held-out play, then combine the samples with equal play weight. these intervals cover sampled sentences, not training seeds or unseen plays.

report sacrebleu BLEU, chrF++, modern-style classification, source and reference embedding cosine, exact copying, archaic-marker retention and output length. train a character n-gram logistic style classifier on training pairs only. validate it on macbeth before using it. use mpnet embeddings for evaluation, separate from minilm used by the filter. semantic cosine is a similarity proxy, not an entailment test. do not collapse style and meaning into an uncalibrated geometric mean.

report each held-out play separately and inspect copying, changed meaning, missing content and fluent paraphrases that disagree with the reference. keep the main comparison on the same 600 pairs. do not claim human evaluation without completed human ratings. the proposal's bleurt and bert-classifier metrics are replaced by the measures above, with their limits stated in the report.

normalize unicode compatibility forms, whitespace and curly quotes consistently for scoring. the style classifier also lowercases text. keep original generated outputs intact. omit pairs with identical normalized word sequences from style-classifier training to avoid assigning opposite labels to the same wording. keep them in validation and test data.

## december 6 extension

add gemma 2 9b instruct after reviewing the original results. use the pinned mlx 4-bit checkpoint, the same three training demonstrations, instruction, greedy decoding and 128-token limit. gemma does not accept a system turn. prepend the instruction to the first user turn and stop at its end-of-turn token. check output format on eight validation examples, then run all 600 unchanged test examples without prompt tuning. treat this as an additional exploratory comparison. the original filtering experiment and saved outputs remain fixed.

check broader early modern english sources for author coverage, access and modern-English alignment. distinguish spelling regularization from meaning-preserving modernization. do not add unpaired text to supervised training or invent reference translations.
