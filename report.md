# Shakespeare Modernization With Alignment Filtering And Prompted Language Models

Rishabh Sinha

DATASCI 266, Fall 2026

## Abstract

Shakespeare modernization basically does need or rather require a style change but also without changing meaning. The comparison in our case is between BART base trained on raw and filtered alignments then with three shot llama 3.1 8b instruct then with GEMMA 2 9b instruct and a copy baseline. So coming to results -> on 600 pairs from two held outs, all four model conditions improve reference chrF++ and the fraction classified as modern over copying. I saw that filtering raises BART chrF++ by 0.72 points  (paired 95% interval of [0.05, 1.46]), but the 0.5 pp style gain is not really conclusive. GEMMA from my tests comes out highest at 44.79 chrF++ and 79.8% classified modern. It does still change roles and does indeed gives one empty response. I think that these higher scores need to be read with these errors and imperfect references kept in mind. Filtering helps reference agreement a little but the metrics collected so far do not show that the meaning is preserved.

## Introduction

With Shakespeare modernization the wording and syntax need to change but events and intent need to stay. Copying keeps the old wording as it is. A rewrite in this case can sound fluent but, and this is crucial, still change what speaker means or leave some details out.

In our case we compare BART base fine tuning with three shot LLAMA 3.1 8b instruct and GEMMA 2 9b instruct. The main question in this case  is whether simple alignment filter helps BART when training budget is kept fixed. Compared with the earlier T5 assignment I added this controlled data comparison then I prompted models and analysis on two held out plays.

## Related Work

Xu et al. [1] use Shakespeare and modern paraphrases to deep dive stylistic rewriting. The statistical models used in this work learn register changes from limited parallel data. We use their released alignments here in this project ie going from Shakespeare to modern English.

Jhamtani et al. [2] takes a different approach ie from modern English to Shakespeare. Their copy mechanism keeps overlapping words and what they do is hold out a play for evaluation. That overlap is also why we include a copy baseline. Copying in this case by itself does not change archaic expressions. The direction and splits are not same so I cannot directly compare their scores with mine.

BART [3] has bidirectional encoder and an autoregressive decoder, pretrained to reconstruct corrupted text. For rewriting this lets it keep useful words while changing the context around them. Then Reif et al. [4] show style transfer through prompting without task specific fine tuning. They do an augmented zero shot setup with no examples in the target style. In our case the prompt includes three demonstrations of the transformation.

Mir et al. [5] work makes a separation between style change, content preservation and naturalness. I use that distinction here because overlap can reward copying in cases and a style classifier can pick up modern wording even when meaning is wrong. In my work I keep reference agreement, style and semantic similarity as separate measures.

## Data And Methods

### Corpus And Split

The pinned SparkNotes release I used starts with 21,079 aligned pairs from 17 plays. I removed 1,903 pairs with < 3 words on either side then five pairs longer than 128 BART tokens. After this normalized text deduplication removes another 617 pairs. What this does is lowercase text and extract word sequences to find duplicates. In cases where text repeats across splits I give held out play priority in this case.

I got 15,517 training pairs from 14 plays. For validation I take fixed 256-pair sample from Macbeth's 865 eligible pairs. Then for testing use 300 pairs each from Romeo and Juliet and The Tempest (out of 2,172 eligible pairs). Seed 266 keeps both samples fixed. I checked that normalized source or reference text do not overlap across resulting splits. So these plays are held out of my training but that does not mean pretrained models have never seen them.

For broader data I downloaded then checked Folger's Marlowe spoken text archive [12]. What I found was seven plays, 109,702 word tokens and 14,485 nonempty lines. Spelling here is regularized but that by itself does not makes these modern English paraphrases. There are no paired modernization references. So in this case it gives more author coverage as possible source data but does not directly add to supervised training or reference based evaluation. I saved file hashes and counts in the audit. No model was trained or scored on this archive.

### Alignment Filter

What I keep is a training pair where MiniLM [9] source/reference cosine is at least 0.5 and longer to shorter word count ratio is at most 2.5. I kept these thresholds fixed -> 4,365 pairs removed and keeping 11,152. The filter does not look at validation or test labels. It does though still make mistakes in cases ie a valid paraphrase can look different and two misaligned lines can still share topic.

I saw both problems when looking at low scoring training pairs. In hamlet:463 a source about applying the law gets paired with a request to avoid delay. Then hamlet:1266 expresses thanks using different vocabulary and also fails filter. These two cases shows why rejection by itself does not establish an annotation error.

### Models

For both BART variants I start from same 139 million parameter checkpoint. Full fine tuning uses AdamW with learning rate 0.00003 then weight decay 0.01, 60 warmup updates, linear decay and gradient clipping at 1.0. Microbatches of eight accumulate over four steps. I use 1,000 optimizer updates and seed 266 for both runs. Last partial microbatch of an epoch can be smaller. Filtering changes how often examples repeat so in this comparison I keep updates fixed rather than epochs.

I check token weighted validation loss at updates 250, 500, 750 and 1,000 then select checkpoint with lowest loss. For decoding I use four beams (length penalty 1.0), early stopping and limit of 128 new tokens. Sampling is kept off.

For LLAMA and GEMMA I use pinned 4 bit MLX conversions of LLAMA 3.1 8b instruct [10] and GEMMA 2 9b instruct [11] (both with group size 64). In our case both get same three filtered training examples and instruction ie rewrite in clear modern English, keep meaning, names, negation and details, then return only rewrite. Greedy decoding has 128 token limit. GEMMA has no system role in its template so I put instruction before first user example and use its end of turn token as stop token. I ran everything on Apple M1 Pro with 16 GB memory. Capacity and pretraining are not same so this comparison does not isolate prompting versus fine tuning.

I added GEMMA on December 6 after original results so this part is exploratory comparison. I checked output format on eight validation examples then ran same 600 test inputs. I did not tune prompt or make changes based on test results. Original filtering experiment is kept fixed.

### Evaluation

The main success criterion I use needs both higher corpus chrF++ [6] and more outputs classified as modern compared with copying input. Both paired 95% bootstrap intervals have to be above zero. I use same rule for filtered versus raw BART. I take 2,000 paired bootstrap samples ie resample sentences within each test play. These intervals cover uncertainty from sentence sampling for these runs and plays. They do not include variation across new training runs.

I calculate BLEU and chrF++ with SacreBLEU [7] while keeping case. For scoring I normalize Unicode compatibility forms then whitespace and curly quotes consistently. Saved raw outputs are kept unchanged. chrF++ uses character n-grams up to order six then word unigrams and bigrams (beta 2). In this case close wording gets partial credit but single reference does not cover every correct rewrite.

For register I use character 3-5 gram TF-IDF logistic classifier. It trains on 29,698 sentences after I remove 668 pairs with identical normalized sides. On Macbeth I got 79.1% accuracy and 0.791 macro F1. Archaic pronouns and modern contractions comes among top features. I count probability of at least 0.5 as modern. So what this measures is corpus style cues, it is not a validated readability measure.

I use Sentence Transformers MPNet embeddings [8, 9] for cosine similarity to source and reference. This encoder is separate from MiniLM filter. Neither cosine tests entailment and both can miss negation or role changes. Then I check normalized copying, output length and fixed list of archaic markers. A match like "art" can be ambiguous in cases. I inspect examples for omissions and meaning changes but I do not have human adequacy or readability ratings.

## Results And Discussion

### Comparison With Copying

So coming to results -> all four model conditions pass predefined joint criterion against copy. In Table 1 I use same 600 pairs throughout. Reference row is there as scoring check. I saw that even modern references get modern label only 83.3% of the time so classifier does have limits.

| system | BLEU | chrF++ | modern % | copy % | reference cosine |
| :---- | :---- | :---- | :---- | :---- | :---- |
| copy | 15.27 | 36.93 | 14.7 | 100.0 | 0.635 |
| bart raw | 23.18 | 40.98 | 63.7 | 19.7 | 0.660 |
| bart filtered | 23.72 | 41.70 | 64.2 | 20.3 | 0.662 |
| llama | 21.18 | 43.04 | 75.7 | 3.7 | 0.688 |
| gemma | 24.80 | 44.79 | 79.8 | 3.5 | 0.701 |
| reference | 100.00 | 100.00 | 83.3 | 2.0 | 1.000 |

Table 1. Test results. Modern % means fraction classified as modern. For copy % I compare normalized word sequences. Cosine here measures embedding similarity.

![Figure 1. Scores from 600 test pairs ie equal split between the two plays. Paired uncertainty intervals are in Table 2.](figures/test_metrics.png)

| paired comparison | chrF++ difference [95% interval] | modern difference in pp [95% interval] |
| :---- | :---- | :---- |
| bart raw minus copy | +4.05 [3.06, 5.08] | +49.0 [44.83, 53.17] |
| bart filtered minus copy | +4.77 [3.88, 5.68] | +49.5 [45.33, 53.50] |
| llama minus copy | +6.12 [4.82, 7.38] | +61.0 [57.00, 65.00] |
| gemma minus copy | +7.86 [6.57, 9.15] | +65.2 [61.33, 68.83] |
| bart filtered minus raw | +0.72 [0.05, 1.46] | +0.5 [-2.00, 3.17] |
| gemma minus llama | +1.74 [0.70, 2.79] | +4.2 [0.50, 8.00] |

Table 2. Paired differences using 2,000 bootstrap samples within each play (pp means percentage points). Intervals here apply to these trained runs and test plays.

GEMMA from my tests comes out highest on BLEU, chrF++ and modern style point estimates. Exploratory paired gains over LLAMA are positive on both main measures (Table 2). This still does not isolate size, pretraining or prompt format. I saw that both prompted models copy much less than BART. Aggregate output/source word ratios are 1.008 for GEMMA then 1.093 for LLAMA, compared with 0.946 and 0.968 for raw and filtered BART. Source cosine is 0.733 for GEMMA and 0.730 for LLAMA, below BART's 0.857 and 0.866, but reference cosines are higher. So in this case different metrics are rewarding different parts of rewrite.

### What Filtering Changed

I saw small chrF++ gain from filtering but style gain is not really conclusive (interval includes zero) so joint criterion is not met. On Romeo and Juliet chrF++ is 45.73 versus 44.50, a larger gain than The Tempest's 37.84 versus 37.63. Modern style fractions are 65.0% versus 64.0% on first play then 63.3% for both runs on second. LLAMA gets 45.98 and 40.26 chrF++ on respective plays with 78.0% and 73.3% classified modern. GEMMA gets 47.44 and 42.27 chrF++ with 83.0% and 76.7% classified modern. Looking at plays separately in this case shows differences that pooled score hides.

Another thing I saw was filter keeps all 668 identical training pairs so their share goes from 4.3% to 6.0%. Sources containing thou, thee or thy drop from 11.6% of raw training to 9.8% of retained training. In rejected set the share is 16.3%. Filtering then changes lexical difficulty and exposure to copying along with alignment. I think this could favor conservative rewrites but this run does not show that causal effect. Test copying rises only 0.7 pp and both BART models gives identical normalized outputs on 64.2% of examples.

![Figure 2. Validation token loss on fixed Macbeth sample. I select update 1,000 for both runs. Filtered run improves little after update 750.](figures/validation_loss.png)

From my runs raw BART finishes at validation loss 1.5521, below filtered BART's 1.5929. This ordering is not same as test chrF++. What these measures check is different things on different plays ie teacher forced token likelihood on Macbeth and overlap of generated rewrites on test sample. Lower validation loss by itself does not establish better modernization.

### Errors Behind The Scores

For errors I deep dive fixed random sample of 10 examples per test play. I saved sample ids and notes so these examples can be checked. This shows what can go wrong in this sample but does not give population error rate.

In romeojuliet:197 source says "There stays a husband to make you a wife." Both BART models give "There's no husband to make you a wife." What happens here is adding no reverses statement. LLAMA and GEMMA keep it positive. I saw that BART's source cosine is still 0.831 so fairly high similarity can in this case go along with contradiction.

Then romeojuliet:1096 says "Grief of my son's exile hath stopped her breath." Both BART models change hath to has and keep relations. LLAMA gives "My daughter's grief over her son's exile has taken her breath away." It adds a daughter and changes whose son is exiled. In this case output still gets modern style probability 0.860 even with that change in meaning.

I saw role errors in GEMMA too. In romeojuliet:206, "Put up thy sword, Or manage it to part these men with me" becomes "Put down your sword, or use it to separate these men from me." Helping speaker separate the men has become separating men from speaker. Then in tempest:52 GEMMA changes "fish for thee" to "find you." So wording can sound fluent but, and this is crucial, still does not show that source was understood correctly.

Filtering does help on romeojuliet:1369 from my inspection. Raw BART keeps only orchard wall clause and drops death threat. Filtered BART keeps threat and condition about relatives finding listener but leaves out identity rationale. This improvement does exist alongside shared negation error above. Across 2,400 model outputs GEMMA does indeed gives one empty response to "Do not answer me." None hits 128 token limit. I keep empty response in scoring. So token limit truncation does not explain omissions inspected here.

### Limits

In my work there is one training seed, one filter setting and two sampled test plays. Bootstrap intervals do not cover variation across training runs or other plays. Sentence level inputs also leave out speaker and scene context. I do not know whether pretrained models saw these plays. Classifier and embedding scores are imperfect proxies then references can be misaligned and models are not same in size, pretraining and precision. I think these limits need to be kept in mind. Human adequacy and readability ratings are needed before stronger claims about faithful modernization.

## Conclusion

So in our case all four model conditions improve chosen automatic measures over copying. I saw small chrF++ gain from filtering but no clear style gain. GEMMA from my tests scores highest but it does still change meaning and gives empty response. Broader Folger archive adds seven plays to consider but has no paired modern references. I think alignment boundaries and meaning preservation need or rather require checking before taking overlap or style gains as translation quality. The metrics collected so far do not show faithful modernization. Then repeating across seeds and plays with human adequacy and readability ratings would test how far results generalize.

## References

[1] Wei Xu et al. 2012. [Paraphrasing for Style](https://aclanthology.org/C12-1177/). COLING. [Released corpus](https://github.com/cocoxu/Shakespeare).

[2] Harsh Jhamtani et al. 2017. [Shakespearizing Modern Language Using Copy-Enriched Sequence to Sequence Models](https://aclanthology.org/W17-4902/). Workshop on Stylistic Variation.

[3] Mike Lewis et al. 2020. [BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://aclanthology.org/2020.acl-main.703/). ACL. [Base checkpoint](https://huggingface.co/facebook/bart-base).

[4] Emily Reif et al. 2022. [A Recipe for Arbitrary Text Style Transfer with Large Language Models](https://aclanthology.org/2022.acl-short.94/). ACL.

[5] Remi Mir et al. 2019. [Evaluating Style Transfer for Text](https://aclanthology.org/N19-1049/). NAACL.

[6] Maja Popovic. 2017. [chrF++: words helping character n-grams](https://aclanthology.org/W17-4770/). WMT.

[7] Matt Post. 2018. [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/). WMT.

[8] Nils Reimers and Iryna Gurevych. 2019. [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). EMNLP-IJCNLP.

[9] Sentence Transformers. [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) model cards. Accessed December 2, 2026.

[10] Meta. 2024. [Llama 3.1 8B Instruct model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct). [MLX 4-bit conversion](https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit). Accessed December 2, 2026.

[11] Google. 2024. [Gemma 2 9B Instruct model card](https://huggingface.co/google/gemma-2-9b-it). [MLX 4-bit conversion](https://huggingface.co/mlx-community/gemma-2-9b-it-4bit). Accessed December 6, 2026.

[12] Folger Shakespeare Library. [Early Modern English Drama data](https://emed.folger.edu/research-resources/data), Marlowe spoken-text archive. [Edition notes](https://emed.folger.edu/featured-plays) and [terms of use](https://emed.folger.edu/content/terms-of-use). Accessed December 6, 2026.

Software: [transformers](https://github.com/huggingface/transformers) and [pytorch](https://github.com/pytorch/pytorch) for bart, [mlx-lm](https://github.com/ml-explore/mlx-lm) for llama and gemma, and [scikit-learn](https://github.com/scikit-learn/scikit-learn) for style classification.
