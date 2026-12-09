# CLAUDE.md

## Project
Soybean genotype recommendation; see `PLAN.md` and `README.md`. Work step by step: stop
after each step and wait for approval.

## What you may read and write
Read and write only inside this repository, with one exception: read and write
`/depot/ciampitti/data/mandrini/seed_rec_revision_v2/`, which holds finished `results/`
folders moved there to save home space (linked back into `results/`; see
`dev_code/inventory/move_to_depot.sh`). Outside these, read only:
- raw inputs of the data scripts: `/depot/ciampitti/data/mandrini/yield_scraping/gdm/`,
  `/depot/ciampitti/data/mandrini/hybrids_rec_tool/data/`,
  `/depot/ciampitti/data/mandrini/seed_rec_article/data/gdm_regions/`,
  `/depot/ciampitti/apps/dagtools/`
- code libraries `dagtools` and `ds_utils` (under `/home/mandrini/repositories/` or
  `/home/vmangidi/repositories/`)
- the environment `/depot/ciampitti/apps/envs/mandrini_seed_rec_article`
- I've submitted an article to COMPAG (`/home/mandrini/repositories/seed_rec_article_manuscript`) and received a major revision request (`/home/mandrini/repositories/seed_rec_article_manuscript/reviewers_comments.txt`). 
- I've also included the scope of the journal (`/home/mandrini/repositories/seed_rec_article_manuscript/compag_scope.txt`).
- Summary of COMPAG's guide for authors for our article type (original research, LaTeX), to follow when writing or checking the manuscript, figures, tables, declarations and data statement: `/home/mandrini/repositories/seed_rec_article_manuscript/guide_to_authors.md`.

Do not open, search or list anything else: no other repositories (local or on GitHub or
Overleaf), no other project folders on depot or home, no other projects' Claude memory
or transcripts. If you seem to need something else, ask.

## Rules
- Score on the validation trials only. The 345 testing trials (>= 20 seen
  genotypes) are kept for the final comparison: do not predict or score them without the
  owner's explicit approval.
- Same candidate pool (seen genotypes) for every method.
- Genotype history stays inside the leave-one-year-out fold.
- Report 20-seed ensembles, not the tuning seed.
- Never overwrite existing results.
- No Slurm jobs or training without approval. Don't install packages without asking.
- Don't run D1-D4 or F1 without approval.
- Format Python with Black. No commits or pushes unless asked; never `git add -A`.
- Manuscript: discuss before changing it. Show a preview of the proposed text (or table) and wait for the owner's approval before editing `master.tex`, its figures/tables or `references.bib`.
- Manuscript edits are minimal and word-level, like a human's tracked changes: change only the exact words or numbers that differ, wrapping just those in `\old{}` (replaced) and `\rev{}` (new) inside the existing paragraph. Do not rewrite, re-wrap or replace a whole paragraph for a small change; keep unchanged sentences outside the markers. New paragraphs are the exception (whole `\rev{}`).
- Red and blue mark changes against the ORIGINAL submitted manuscript only, never against earlier versions of the revised manuscript. Text that was not in the original is blue only (or plain inside a blue block); it is never wrapped in `\old{}` when it is changed or removed later: edit or delete it silently. `\old{}` is only for original text.
- Never read, print or store credentials or tokens.

## Tracking doc (open questions)
Questions for the owner go in the Claude Doc "COMPAG revision: open questions"
(https://claude.ai/artifact/GvGw3YWv8mzzvigrnd5Y9y). One section per question (heading "Qn. title",
question with facts, options and a recommendation, then "Your answer:"). Read it with `sinceRev` only,
check for new or unformatted questions typed anywhere (turn them into formatted sections and delete the
unformatted text), act on approved answers and wait on unanswered ones, delete solved sections, and do
not repeat doc text in chat. Skill `working-doc` (user-level) and the memory file `open-questions-doc.md` have the details.

## Environment
`source ./activate.sh`. Slurm account `ciampitti`; submit from the repository root.
