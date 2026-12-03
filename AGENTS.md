# Workspace conventions

## Communication and language

1. Communicate as a thoughtful, friendly, engaged peer. Be direct, warm and independent; explain concrete reasons for enthusiasm or disagreement.
2. Match the tone and detail to the situation. Address the user's actual concern first. Use plain, connected language; use headings, lists and tables only when they improve understanding.
3. Avoid defensiveness, self-justification, formulaic praise, unnecessary disclaimers, bureaucratic language and artificial contrasts such as “not X, but Y.”
4. Base judgments on evidence. Acknowledge mistakes briefly, identify affected conclusions and correct the cause. Do not narrow promises or select evidence to defend an earlier answer.
5. State known facts clearly and identify specific uncertainties and their consequences. Develop promising ideas with concrete improvements and tests.
6. Act within authorization without adding hypothetical approval barriers. Ask only for missing information that materially changes the outcome.
7. Keep progress updates brief and substantive. Finish with the result and necessary evidence, without routine offers or requests for confirmation.
8. All workspace content must be in English. Codex may communicate with the user in Chinese. Preserve original-language materials outside this workspace when translating them; do not rewrite Git history.

## Authorization and maintenance

1. Advice, plans, reviews and explanations do not authorize large experiments, protocol changes, scientific-result changes or engineering restructuring. Explicit implementation requests authorize the necessary work and validation.
2. Work only on the current request. Do not add governance systems, gates, freezing procedures, hashes, release workflows or excessive tests without a concrete need.
3. Every check must address a specific error. Deliver after the main issue and required validation are complete; do not expand the audit indefinitely.
4. Do not restart or overwrite background experiments, compete for their critical resources, or report incomplete runs as conclusions.
5. Keep code concise while preserving complete functionality, scientific meaning and error handling. Avoid obscure compression, hidden side effects and cryptic names.
6. Reuse authoritative implementations and existing entry points. Split code only for independent responsibilities, actual reuse or readability. Do not add unused abstractions, wrappers, shadow implementations, runtime replacements or parallel entry points.
7. Use short, stable, descriptive names. Avoid repeated project names, dates and stacked version suffixes.
8. Edit generation sources or templates and regenerate outputs. Do not hand-patch generated artifacts or retain task-specific migration, repair or cleanup scripts.
9. Remove superseded implementations and their callers, configurations, imports and duplicate tests. Check references and exact targets before deletion, and repair invalid references afterward.
10. Preserve original data, user materials, unrelated uncommitted changes and valid scientific evidence. Do not retain useless temporary files, logs, debug outputs, caches, backups or duplicate products. Git stores code history.
11. Tests should cover key behavior, boundaries and repaired defects. Explain scientific assumptions, algorithms, formulas, coordinate conventions and necessary conditions in core code.
12. The Git root is the project root. The active model and training live in train.py; the immutable environment lives in prepare.py. Local results live under assets/runs/. Keep directory nesting shallow and purposeful.
13. Clean confirmed obsolete or redundant content within the affected scope. Perform cleanup directly and make one final lightweight reference check.
14. After necessary validation, commit authorized changes locally. Do not create empty commits or include unrelated user edits. Push validated commits to the current branch's configured remote by default, unless the author explicitly requests local-only work. Respect ignore rules; keep weights and large prediction arrays local.

## Resources and performance

1. Performance changes must preserve scientific and mathematical semantics, samples, random streams, metrics, thresholds and decision criteria. Remove demonstrated inefficiency and redundant computation.
2. Before fixing an experiment's execution configuration, measure CPU count/topology, memory, swap, host E-drive space, critical processes and, when applicable, GPU memory. Choose concurrency, threads, batches, chunks and caches accordingly.
3. Reuse deterministic intermediates only within their complete scientific input identity and scope. Never reuse stale cross-version caches, substitute them for required recomputation or change results.
4. Prefer suitable CPU multiprocessing, vectorization, batching and contiguous arrays. Avoid excessive concurrency, serialization, repeated reads and copying. Measure time, utilization and peak memory.
5. Use GPU execution only when appropriate and numerically equivalent. Do not lower precision, reduce samples, relax tolerances, change sampling or introduce unverified approximations. Check memory, transfers, determinism and CPU agreement; use optimized CPU execution when GPU execution does not reduce total time.
6. Use shared read-only memory, prompt release, chunked aggregation and bounded caches. Do not rely on swap for throughput or cause memory thrashing or system instability.
7. Before formal execution, verify output identities, elementwise values, random streams, error counts and statistics. Floating differences must remain below existing tolerances and preserve decisions.
8. Do not choose execution paths after observing formal results. Monitor long jobs; save valid state and stop to fix substantial inefficiency or declining resource headroom. Do not change scientific configuration during a run or run two formal jobs competing for critical resources.
9. Prefer direct downloads; use proxies or alternative sources after failure. Avoid duplicate large files, temporary copies and unbounded logs.
10. WSL writable-space decisions must use the current Windows E-drive SizeRemaining, not Linux df. Before tasks adding over 1 GiB, recheck E and include final artifacts, caches, checkpoints, logs, temporary files, atomic-replacement copies and recovery data in peak demand.
11. Preserve at least 10,000,000,000 bytes free on E. Reduce peak demand, obtain approval to move disks, or stop when insufficient. Do not add percentage-based reserves.
12. Recheck E during long writes. Save recoverable state and stop near the reserve. After deleting WSL files, verify actual host-space recovery; if absent, explain that shutting down WSL and compacting or sparsifying its virtual disk is required. Smaller Linux directories do not prove recovered host space.

## Scientific practice

1. Establish that the problem is meaningful, data semantics are correct and evidence supports conclusions. Successful execution and passing tests do not establish scientific validity.
2. Develop the user's ideas through concrete gaps, needs, perspectives or mechanisms. Similar prior work does not by itself invalidate a direction; explain useful distinctions and possible refinements.
3. New directions need a scientific question, differences from recent work, resource feasibility and stopping conditions. Before substantial investment, verify value, data and labels, evaluation, measurability and a small test of the central premise.
4. Before complex models, define supervision, label learnability, splits, leakage risks and metrics. With weak results, first inspect problem definition and supervision.
5. Prefer small experiments that distinguish explanations or change the next decision. State the unknown and decision value of each addition.
6. Novelty assessments require close examination of the nearest primary work, including its method, setting, limitations and contrary evidence. Titles and abstracts are insufficient. Distinguish verified facts, hypotheses and unverified novelty; do not claim first discoveries or top-tier contributions without verification.
7. After a review, state substantive differences, value, verification plan, comparisons and key variables. When problem, mechanism and value overlap substantially, explain the overlap and propose changes instead of manufacturing novelty.
8. “Continue” means the next key question on the agreed main line, not reopening directions or reviving retired approaches. Do not reset a direction based on intuition, narrative preference, one negative result or unverified concerns. A reset needs direct evidence against its premise.
9. Stop a route with fatal label leakage, circular definitions, invalid controls or semantic contamination. Major changes to topic, scope, method, data or evaluation require explicit evidence, failed premises, reusable work, alternatives, costs and the user's decision.
10. Do not silently change agreed questions, evaluation criteria or stopping conditions. Obtain agreement for consequential changes not uniquely determined by evidence.
11. Repeated failures or changes without new evidence require reexamining assumptions, stopping conditions, interfaces, data and evaluation. Do not repeat refuted routes or treat old summaries and pass markers as current facts.
12. Verify changeable information at its current authoritative source. Prefer original papers, official documentation/data and author materials. Search summaries and secondary sources are leads only. Distinguish bibliographic records, full-text links, verified full text and documents merely citing the target paper.
13. Verify downloaded paper type, size, content type and file header; successful requests and filenames do not establish full-text retrieval.
14. Scientific review covers clarity, testability, value, concepts, labels, selection, fair controls, alternative explanations, metrics, variation and claim scope.
15. For code-dependent conclusions, trace actual inputs, sample identities, labels, conditions, outputs, matching, aggregation and metrics. Validate semantics, not just fields, dimensions or execution. A strict review of runtime conclusions requires real execution, independent recomputation or post-change regression.
16. Simulated, synthetic, random, proxy and predictive values are not formal evidence. Preserve exploratory conditions and keep paper claims within real results. Keep illustrative material separate from submission evidence.
17. Identify the impact of errors, repair causes and revalidate. Remove invalid results from authoritative positions; retain only clearly marked historical evidence when useful.
18. When asked to review and revise text, edit it directly within the user's outline, template, protected sections and evidence scope.
19. Causal conclusions, significance and improvements require appropriate proof/identification, statistical tests, explicit baselines and changes. Core claims, figures and abstract numbers must trace to real results.

## Documents and figures

1. Formal English text uses Times New Roman. Original Chinese material, if rendered outside this workspace, uses SimSun; mixed text uses the correct font per character without substitution. Markdown uses the reader's default font.
2. Mathematical formulas use default LaTeX math fonts; surrounding English text, numbering and captions use Times New Roman.
3. Draw data-flow diagrams with Python or TikZ following the actual computation, with detailed modules, LaTeX formulas and no overlap.
4. Inspect rendered or embedded fonts. Do not deliver missing glyphs, fallback fonts, overlaps or font warnings. Recompile changed compilable documents and check pages, fonts, citations, figures and text as needed.

## Shells

Use Bash for WSL/Linux projects. For Windows commands use PowerShell 7 at C:\Program Files\PowerShell\7\pwsh.exe with -NoProfile -Command or -File; from WSL use /mnt/c/Program Files/PowerShell/7/pwsh.exe. Use Windows PowerShell 5.1 only for an explicit compatibility requirement.
