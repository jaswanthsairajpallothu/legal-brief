# Judora — Technical Viva / Project Defense

This guide is designed for a rigorous project defense, not a feature tour. Be ready to explain what the code actually does, defend design choices, identify where evidence is weak, and propose a technically sound next experiment. Do not describe a retrieved passage as proof or a reported metric as a guarantee.

## How to answer under pressure

Use this four-part pattern:

1. **Claim:** Give the direct answer first.
2. **Mechanism:** Name the implementation or data flow that makes it true.
3. **Evidence:** Cite a test, metric, or observed behavior.
4. **Boundary:** State what the evidence does not establish.

If a limitation is exposed, acknowledge it and explain how you would measure or fix it. That is stronger than defending an unsupported claim.

## 1. Defense in 30 seconds

> Judora is a Gradio application that creates reviewable case briefs from English, text-based Indian court judgments. It extracts page-preserving sentence units, classifies their rhetorical roles, uses an extractive centrality-based summarizer by default, and retrieves candidate source passages with TF-IDF cosine similarity. Its main engineering goal is traceability: statements are connected to passages and pages, while uncertain or missing content is surfaced instead of silently presented as verified. It is a reading aid, not a legal decision system.

## 2. Be precise about the system

### Input and output contract

- **Input:** PDF bytes or pasted text. PDF guardrails include a 20 MB default upload limit, 150-page limit, minimum page text, and a minimum text-bearing-page ratio. Pasted input must meet a minimum length.
- **Unsupported input:** Scanned/image-only PDFs without a usable text layer. Version 1.0 does not run OCR.
- **Output:** A `CaseBrief` containing document metadata, six ordered sections, summary statements, evidence items, source units, role predictions, model/configuration identifiers, timings, warnings, and generation time.
- **Brief sections:** Facts; Issues; Arguments—Petitioner/Appellant; Arguments—Respondent; Court’s Reasoning; Final Decision/Disposition.
- **Entry points:** `app.py` launches the Gradio application; `ui/gradio_app.py` handles interaction; `lbrief/pipeline.py` orchestrates processing.

### Do not conflate these components

| Component | Actual implementation | What it does not establish |
|---|---|---|
| Section classifier | Supplied interim TF-IDF + Logistic Regression model predicts four coarse roles; rules project to finer sections | Correct issue extraction or party attribution |
| Default summarizer | Extractive centrality ranking; selected statements are source sentences | A comprehensive or legally faithful case brief |
| Evidence linker | TF-IDF cosine similarity ranks passages within the section | Entailment, contradiction detection, or legal support |
| Metadata extractor | Regular expressions over the document opening | Complete or authoritative metadata |
| Insights | Basic counts/terms and general-purpose spaCy entities | Legal-grade NER or statutory interpretation |

## 3. Architecture questions

### Q1. Trace one PDF sentence from upload to the UI.

**Strong answer:** The UI reads the uploaded file and passes its bytes to `generate_brief`. `parse_pdf` validates the PDF and extracts page text while retaining page numbers. `build_units` detects recurring noise, normalizes text, splits sentences, and records raw-text offsets in `SourceUnit`. `RoleClassifier.predict` assigns a role to each unit. The pipeline groups units into sections, caps and ranks large sections, and calls the configured summarizer. `link_statements` compares each generated statement with units from the corresponding section and stores the best candidate excerpts in the brief’s evidence dictionary. The UI renders the statement, status, flags, and page reference from that same `CaseBrief`.

**Follow-up: where is the contract between layers?**  
`CaseBrief` and its dataclasses in `lbrief/models.py` are the shared representation. The UI and PDF exporter both consume the brief rather than re-running NLP independently.

**Follow-up: why keep both raw and normalized text?**  
Normalization improves sentence processing and matching; raw text is what the user should inspect. `SourceUnit` carries both forms and offsets into the original page text.

### Q2. Why are offsets a core correctness feature rather than bookkeeping?

**Strong answer:** Evidence must point to a real source unit and the correct page. Sentence segmentation returns spans into the page’s raw extracted text; the test suite checks that slicing the raw page with those offsets recovers the unit’s raw text. Running headers are masked with spaces rather than deleted, which helps preserve character positions.

**Follow-up: does normalization preserve the same offsets?**  
No. Normalized text can have different whitespace or rejoined hyphenation. Offsets refer to raw page text, not normalized text. The implementation stores the raw excerpt separately, so consumers should not apply raw offsets to the normalized string.

**Follow-up: what remains unproven by the locator test?**  
It checks exact source-unit/page mapping on the tested PDFs. It does not show that the classifier chose the right section, that a summary is faithful, or that arbitrary PDF layouts extract correctly.

### Q3. What preprocessing choices are legal-document-specific?

**Strong answer:** `preprocess.py` protects a list of common legal and citation abbreviations from sentence splitting; detects uppercase headings and party-title lines; rejoins hyphenated line breaks; and conservatively identifies repeated header/footer lines across pages. It keeps offsets by blanking noise lines instead of removing characters.

**Follow-up: how can this fail?**  
Unlisted abbreviations can create false sentence boundaries. A short repeated line may be legitimate content and could be masked. Headers printed inconsistently may not meet the repetition rule. PDF text extraction can also scramble reading order or columns. These need representative, layout-diverse tests, not just a synthetic fixture.

### Q4. Why does the parser reject image-only PDFs rather than returning an empty brief?

**Strong answer:** A seemingly successful empty brief would hide the fact that the source could not be read. The parser checks page text coverage and raises a user-facing `InputError` when the document appears scanned. OCR is deliberately outside the current supported scope.

**Follow-up: what would a responsible OCR extension require?**  
OCR confidence and page-level extraction status, a text-quality gate, retained page provenance, clear warnings, and evaluation against manually transcribed judgments. It should not silently mix low-confidence OCR with native text.

## 4. NLP and model questions

### Q5. Describe the trained classifier down to its feature and validation choices.

**Strong answer:** The interim training script maps JURIX-2019 sentence labels to four coarse classes: Facts, Arguments, Reasoning, and Decision. It uses a scikit-learn pipeline with word unigram/bigram TF-IDF (`min_df=2`, sublinear term frequency) and Logistic Regression (`class_weight="balanced"`, `max_iter=500`). It tests `C` values 1, 4, and 16, with and without a decile-like relative-position token. Five-fold `GroupKFold` splits by document, so sentences from one judgment are not scattered across train and test folds. The reported model uses the configuration with the best pooled cross-validation macro-F1 and is then fitted on all available documents.

**Follow-up: why group by document?**  
Sentences in a judgment share vocabulary, names, formatting, and topic. Sentence-level random splitting could place near-duplicate or contextually related sentences from the same judgment on both sides, inflating performance. Grouping by document better estimates generalization to unseen judgments.

**Follow-up: is the reported score an unbiased final test score?**  
No. The configuration was chosen using the same CV folds on which the best score is reported, so the estimate is mildly optimistic. A stronger estimate would freeze all choices and evaluate once on a separate document-level test set, or use nested grouped cross-validation.

**Follow-up: what does `class_weight="balanced"` address, and what does it not address?**  
It reweights classes inversely to their frequencies during fitting, which can reduce majority-class dominance. It does not create missing examples, guarantee calibrated probabilities, or solve annotation ambiguity.

### Q6. What exactly is the coarse-to-fine label projection?

**Strong answer:** The trained model predicts four classes. Its training label map combines several source labels: lower-court rulings with Facts, Argument with Arguments, ratio/precedent/statute with Reasoning, and present-court ruling with Decision. At inference, rule logic can detect “Whether…”/issue cues and map Arguments to AoP or AoR using party-name cues, with a short inheritance window for subsequent argument sentences.

**Follow-up: is the output a six-class trained model?**  
No. The six display sections are not six independently trained classes. Issues and party-specific argument attribution partly depend on hand-written rules, and those refinements have not been evaluated against labeled ground truth.

**Follow-up: what is a particularly risky failure?**  
The code can inherit the last identified party for nearby argument sentences. If the discourse shifts or the party cue was misread, attribution can be wrong. The project already records a real-text failure where an appellant’s submission was attributed to the respondent.

**Follow-up: what does the confidence score mean?**  
For the trained model, it is the maximum predicted class probability. The project has not established that these probabilities are calibrated. The refinement gate is a threshold, not a statistically validated confidence guarantee.

### Q7. What happens when the trained artifact is absent?

**Strong answer:** `RoleClassifier` loads the configured joblib bundle when it exists. Otherwise it falls back to `heuristic_labels`, a cue-pattern classifier with a different version string. The application adds a warning when the heuristic is active; a non-trained development heuristic must not be described as the trained interim model.

**Follow-up: how would you verify the model actually used in a run?**  
Inspect `CaseBrief.classifier_version` and `warnings`, and confirm the configured classifier path and artifact metadata. The UI should expose the active model/version clearly.

### Q8. Why extractive summarization, and what is “centrality” here?

**Strong answer:** The default `ExtractiveSummarizer` ranks sentences in a section by mean cosine similarity to the other section sentences, using unigram TF-IDF. It selects up to four and restores document order. If a section has more than the configured cap, the pipeline first keeps the most central 60 candidates, then the summarizer performs its own selection. The final statements are normalized source sentences, not generated paraphrases.

**Follow-up: why might centrality be a poor objective?**  
It favors sentences that resemble the section’s dominant vocabulary. It can miss a rare but decisive exception, minority argument, or final holding. It does not optimize coverage, chronology, legal importance, or contradiction handling.

**Follow-up: could extractive output still be misleading?**  
Yes. A sentence may depend on omitted context, contain a quotation or party submission rather than the court’s finding, or be assigned to the wrong section. Verbatim wording does not guarantee correct interpretation.

### Q9. Explain the optional transformer path and its risks.

**Strong answer:** `TransformerSummarizer` loads a configured seq2seq model and tokenizer, chunks candidate units, generates deterministically with the configured beam/search parameters, splits output into sentences, and removes exact duplicates. The actual model weights have not been evaluated for this project; tests inject a stub generator, so those tests validate control flow, not model quality.

**Follow-up: what does chunking guarantee?**  
It keeps source IDs with chunks and splits oversized sentences at word boundaries rather than intentionally dropping the remainder. When a real tokenizer is available, it is used for token counting and the chunk limit is reduced relative to the model maximum. However, a word-boundary split and tokenizer truncation still need adversarial tests for unusual long tokens; do not claim a universal no-truncation guarantee from the current tests.

**Follow-up: how does the generated sentence get its evidence?**  
After generation, the linker searches the section’s candidate units again. The evidence is not a guaranteed alignment to the precise chunk or input sentence that produced the output; lexical retrieval can select a superficially similar passage.

## 5. Evidence linking and trust boundary

### Q10. State the evidence-linking algorithm precisely.

**Strong answer:** `similarity_matrix` fits a `TfidfVectorizer` on candidate texts plus query statements, using word unigrams/bigrams and sublinear TF, then calculates cosine similarities. For each statement, `link_statements` sorts candidate scores, keeps at most `link_top_k` passages at or above the weak threshold, and stores each passage’s source ID, page, raw excerpt, and score. Defaults are top-k 3, weak threshold 0.20, strong threshold 0.45.

**Follow-up: why fit on candidates plus queries?**  
Both sides are represented in one shared vocabulary, including terms that occur in a statement but not a candidate. It remains a lexical vector-space comparison, not a semantic or entailment model.

**Follow-up: exactly when is “Evidence located” assigned?**  
When at least one candidate passed the weak threshold, the top selected score is at least the strong threshold, and `detail_flags` returned no flags. Otherwise, a selected passage leads to “Needs review”; if nothing passes the weak threshold, the status is “No evidence located.”

**Follow-up: are the flags a fact-checker?**  
No. They look for numbers/dates absent from linked text, capitalized terms absent from it, and negation/qualifier mismatch using simple patterns. They can miss paraphrases, coreference, implicit negation, or contradictions; they can also raise false alarms. They are review prompts only.

### Q11. Construct a false-positive evidence match.

**Strong answer:** Two passages can share important words but differ in who acted, whether the court accepted an argument, the direction of a comparison, or a negation. TF-IDF cosine similarity may still be high. The status name therefore describes retrieval behavior, not entailment. A semantic entailment or contradiction system plus human-labeled adjudication would be needed to make stronger support claims.

**Follow-up: why not just increase the threshold?**  
An arbitrary higher threshold can reduce coverage without solving the underlying semantic problem. Thresholds should be calibrated on a representative, human-reviewed set and reported as a coverage/precision trade-off; even then, lexical retrieval is not legal verification.

### Q12. What happens if a section is empty or generation returns nothing?

**Strong answer:** A section below the minimum candidate count is not summarized and gets a “Not confidently identified” status. If the summarizer returns no usable statements, the pipeline also reports that state rather than filling the section with invented text. This is a conservative output policy, but it does not prove that the section truly is absent from the judgment.

## 6. Evaluation: defend the evidence, not just the headline

### Q13. Interpret the classifier result.

**Strong answer:** The README reports macro-F1 0.620 from five-fold document-level CV on 50 Supreme Court judgments and 9,380 sentences. The reported per-class F1 is Reasoning 0.82, Facts 0.69, Decision 0.57, and Arguments 0.40. Macro-F1 gives each class equal weight, making the weak Arguments score visible rather than letting a frequent class dominate. The result is limited by the small corpus and same-fold configuration selection, and it evaluates the coarse classifier—not the full six-section pipeline or party attribution.

**Follow-up: why not report only accuracy?**  
Accuracy can look strong when common classes dominate. Macro-F1 gives equal weight to class-level F1; per-class precision/recall and the confusion matrix are also needed to understand specific errors.

### Q14. What do the 253/253 locator results prove?

**Strong answer:** On ten judgments rendered as multi-page PDFs from text, 253 retrieved excerpts mapped to the cited page and a stored source unit. This supports the tested page/source mapping behavior. Because the PDF content was generated from text, it does not prove robust extraction or locator performance on arbitrary court PDFs, scans, multi-column layouts, or malformed reading order.

### Q15. What does the ROUGE result prove?

**Strong answer:** On ten MILDSum samples, extractive mode scored ROUGE-1/2/L 0.564/0.274/0.267, against 0.524/0.242/0.256 for a lead-sentence baseline of similar word length. It shows lexical overlap on that sample, not factual consistency, legal relevance, coverage, or faithfulness. A human evaluation should score support, omissions, contradictions, and importance.

### Q16. How would you design a stronger evaluation?

**Strong answer:** First define separate tasks and annotation guidelines: sentence-role classification, issue/party attribution, summary support, evidence locator correctness, and usability. Use multiple courts and document layouts; split by case/document and ideally court/time where relevant. Keep a locked test set untouched during model and threshold selection. Double-review a subset, report agreement and class-wise metrics, and analyze errors. For evidence linking, report both coverage and human-judged support/contradiction rates across thresholds rather than one aggregate “faithfulness” score.

## 7. Engineering and systems cross-examination

### Q17. What does the test suite actually test?

**Strong answer:** Tests cover input validation (empty/corrupt/encrypted/scanned and short pasted input), page numbering, abbreviation handling, raw offsets, header removal, chunk behavior, end-to-end generation, missing sections, evidence statuses and detail flags, export/disclaimer content, metric helpers, classifier training-script plumbing, and ensuring judgment text is absent from logs.

**Follow-up: what important tests would you add?**

- False-positive/negative sentence boundaries across real abbreviations and formatting.
- Multi-column and irregular PDF extraction with manually verified page references.
- Party attribution at discourse transitions and when both party names occur.
- Evidence threshold behavior on a human-labeled support/contradiction dataset.
- Long-token and tokenizer-boundary tests for transformer chunks.
- Regression tests for known real-judgment failures, with expected error behavior documented.

### Q18. How are errors and sensitive content handled?

**Strong answer:** The parser raises user-facing `InputError` messages for expected input problems. The UI reports a generic processing failure for unexpected exceptions and logs the exception type rather than document text. The parser processes PDF bytes in memory; hosted uploads are processed on the server, so the app warns against uploading confidential, sealed, privileged, or sensitive documents.

**Follow-up: does “in memory” mean there is no disk I/O anywhere?**  
No. The parser does not write uploaded PDF bytes to disk, but the UI creates a temporary generated PDF for download. I would describe the specific data flow, not make a blanket “nothing is stored” claim.

### Q19. Why cache models in the UI?

**Strong answer:** `load_models` is cached with `lru_cache(maxsize=1)`, avoiding repeated classifier/summarizer initialization for each request. The trade-off is one loaded model instance per process; deployment concurrency, memory, and transformer GPU use still need operational testing.

### Q20. What would you monitor in a production deployment?

**Strong answer:** Aggregate processing time by stage, input rejection reasons, page/sentence counts, model versions, section availability, retrieval score distributions, and user-reported errors—without recording raw judgment text. I would also monitor memory, model load failures, and output quality from a consented, redacted human-audit sample. Any telemetry should respect the sensitivity of legal documents.

## 8. Hard “why not?” questions

### Why not use an LLM to write the whole brief?

A generative model may produce fluent unsupported claims and make source attribution harder. The default extractive approach favors source wording and lower runtime complexity. A generative option is present but is not validated with real weights; it should not be promoted as reliable without factuality evaluation and statement-level source checks.

### Why not use a semantic embedding model for retrieval?

It could retrieve paraphrases that lexical TF-IDF misses, but semantic similarity can also match legally opposite statements. It would add model, latency, and evaluation requirements. Any replacement must be judged on human-labeled support, contradiction, and coverage—not retrieval similarity alone.

### Why not simply train six labels?

The available interim corpus is mapped to four coarse roles. Training six labels requires enough reliable examples for Issues and each party’s submissions, consistent annotation guidelines, and document-level evaluation. The current rule-based projection is explicit about that gap rather than pretending those labels were learned.

### Why not OCR every upload?

OCR introduces recognition errors that can corrupt names, dates, citations, negation, and page evidence. Supporting it responsibly requires confidence-based rejection/review and evaluation on real scanned judgments. The current version rejects low-text documents instead.

## 9. Known weaknesses to volunteer before the panel finds them

- Issue detection and petitioner/respondent attribution are rule-based and unevaluated.
- The party-inheritance heuristic can carry an earlier attribution into the wrong context.
- Argument classification is the weakest reported classifier class (F1 0.40).
- Classifier settings were selected on the same CV folds used for the reported result.
- Evidence thresholds (0.20/0.45) and the 60-unit cap are uncalibrated defaults.
- TF-IDF similarity does not understand entailment, role, coreference, or legal contradiction.
- Capitalization-based entity warnings are heuristic and language/layout dependent.
- General-purpose NER may miss legal entities and statutes.
- Real transformer weights have not been evaluated; stub tests validate code paths only.
- Locator evaluation used text-rendered PDFs and does not generalize to every PDF layout.
- Third-party evaluation files are fetched separately and are not bundled; their current terms must be followed.

## 10. A credible improvement plan

Prioritize by risk, not novelty:

1. **Build a trustworthy evaluation set:** representative cases, explicit labels, document-level holdout, double annotation, adjudication, and error categories.
2. **Fix the weakest task:** improve and evaluate Arguments plus party attribution before adding a larger generative model.
3. **Calibrate evidence statuses:** measure support precision and coverage on human-reviewed statement/passage pairs; make status language reflect those results.
4. **Expand document robustness:** test diverse native PDFs; add OCR only with confidence thresholds and review paths.
5. **Evaluate summaries for legal utility:** measure supported content, omissions of important points, contradictions, and reviewer usefulness—not ROUGE alone.
6. **Only then assess generative models:** compare against the extractive baseline with fixed evaluation data, factuality review, latency, memory, and reproducibility.

## 11. Live defense walkthrough

Keep the demo to a single non-sensitive, text-based judgment. Explain the decision at each stage rather than clicking through screens silently.

1. Show the input and state the supported/unsupported input boundary.
2. Submit it and describe extraction, sentence preparation, role classification, candidate selection, summary generation, and evidence linking.
3. Open one statement. Trace it to a candidate excerpt and page; explain what the score/status does and does not mean.
4. Show one review flag or weak match, and say how you would verify it against the original.
5. Show a missing/not-confident section and explain why it is left empty.
6. Export the PDF and point to the model/method limitations and legal disclaimer.

## 12. Commands and reproducibility

### Run locally

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

### Run tests

```powershell
python -m pytest -q
```

### Reproduce documented data checks

```powershell
python scripts/fetch_public_data.py
python scripts/train_interim.py
python scripts/evaluate_summaries.py --mildsum data/external/MILDSum/Data/MILDSum_Samples
python scripts/verify_locators.py --mildsum data/external/MILDSum/Data/MILDSum_Samples
```

Check the current terms for third-party datasets before fetching or using them; do not redistribute MILDSum files.

## 13. Final oral summary

> Judora combines document extraction, rhetorical-role classification, extractive summarization, and lexical source retrieval in one reviewable workflow. Its strongest engineering choice is preserving source traceability and exposing uncertainty; its largest unresolved risks are coarse classification, unevaluated party/issue rules, and the gap between lexical matching and semantic support. The reported experiments are useful prototypes, not evidence that the system can replace expert legal review.
