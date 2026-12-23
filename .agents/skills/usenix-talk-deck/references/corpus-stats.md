# USENIX talk-slide corpus — deterministic statistics

Corpus: 120 official slide decks (NSDI 2026: 89, OSDI 2025: 31). Font sizes are normalized to a 540pt-tall slide (7.5in, i.e. PowerPoint 16:9 default), so they are comparable to PowerPoint point sizes. 'Logical slides' = PDF pages minus detected build/animation steps (near-identical consecutive pages).

## 1. Deck length

- **All** (n=120) PDF pages: min 14 · p10 18 · p25 25 · **median 32.0** · p75 47 · p90 67 · max 166 (mean 40.0)
- **All** logical slides: min 4 · p10 14 · p25 20 · **median 25.0** · p75 33 · p90 44 · max 70 (mean 27.2)
- **NSDI 2026** (n=89) PDF pages: min 14 · p10 17 · p25 24 · **median 32** · p75 48 · p90 70 · max 125 (mean 39.4)
- **NSDI 2026** logical slides: min 4 · p10 14 · p25 19 · **median 25** · p75 33 · p90 45 · max 70 (mean 27.2)
- **OSDI 2025** (n=31) PDF pages: min 18 · p10 22 · p25 26 · **median 36** · p75 40 · p90 65 · max 166 (mean 42.0)
- **OSDI 2025** logical slides: min 9 · p10 18 · p25 21 · **median 26** · p75 34 · p90 36 · max 51 (mean 27.1)
- Build/animation steps as % of pages: min 0.0 · p10 0.0 · p25 3.8 · **median 16.1** · p75 37.5 · p90 56.3 · max 90.6 (mean 23.4)%
- Decks with ≥25% build pages: 50/120 (42%); with zero detected builds: 23/120

## 2. Format and authoring tool

- Aspect ratio: 16:9: 115 (96%), 1.415: 4 (3%), 1.414: 1 (1%)
- Authoring tool (from PDF metadata + fonts): other/unknown: 30 (25%), PowerPoint: 25 (21%), Keynote: 17 (14%), Google Slides: 13 (11%), PowerPoint (macOS print): 12 (10%), macOS Quartz (PowerPoint/Keynote): 11 (9%), WPS Office (PowerPoint-compatible): 5 (4%), LaTeX/Beamer: 3 (2%), LibreOffice: 2 (2%), HTML/Chrome (Skia): 1 (1%), Typst: 1 (1%)
- Raw creator strings (top 8): `-`×53; `Keynote`×16; `Google`×13; `Microsoft® PowerPoint® for Microsoft 365`×5; `PowerPoint`×5; `Microsoft® PowerPoint® 2019`×4; `WPS 演示`×3; `Microsoft® PowerPoint® 2021`×3

## 3. Typography

- Primary font family per deck (dominant by glyph count): Calibri: 17, ArialMT: 16, Aptos: 10, HelveticaNeue: 9, Georgia: 5, TimesNewRomanPSMT: 4, GillSansMT: 4, Arial: 4, GillSans: 3, Candara: 3, CMSS10: 3, SegoeUI: 3, MicrosoftYaHei: 2, DengXian: 2, Helvetica: 2
- Headline size per deck (median of per-page largest text, pt @540pt slide): min 0 · p10 30.0 · p25 32.3 · **median 36.0** · p75 44.0 · p90 44.3 · max 56.0 (mean 37.2)pt
- Smallest body text per deck (median of per-page min size, pt): min 0 · p10 12.3 · p25 14.2 · **median 18.0** · p75 20.0 · p90 24.0 · max 32.3 (mean 17.5)pt
- 10th-percentile glyph size per deck (the 'fine print' floor): min 0 · p10 9.8 · p25 12.0 · **median 13.7** · p75 16.0 · p90 18.0 · max 28.0 (mean 13.9)pt

## 4. Text density (per logical slide, excluding build steps)

- Mean words per slide, per deck: min 0 · p10 23.1 · p25 30.7 · **median 41.3** · p75 55.8 · p90 67.7 · max 135.4 (mean 44.0)
- Median words per slide, per deck: min 0.0 · p10 20 · p25 28 · **median 38.25** · p75 55.5 · p90 68.0 · max 125 (mean 41.2)
- Max words on any slide, per deck: min 0 · p10 57 · p25 69 · **median 91.0** · p75 111 · p90 154 · max 332 (mean 98.4)
- Share of a deck's slides with >60 words: min 0.0 · p10 0.0 · p25 4.4 · **median 16.7** · p75 40.0 · p90 58.8 · max 93.3 (mean 23.7)%
- Share of a deck's slides with >100 words: min 0.0 · p10 0.0 · p25 0.0 · **median 0.0** · p75 5.9 · p90 14.6 · max 80.0 (mean 5.2)%
- Pooled words per (non-title, non-build) slide, all 3140 slides: min 0 · p10 10 · p25 20 · **median 36.0** · p75 56 · p90 79 · max 332 (mean 41.7)

## 5. Headlines (largest text on each page)

- Headline length in words (all non-title slides): min 1 · p10 1 · p25 2 · **median 4.0** · p75 6 · p90 7 · max 31 (mean 4.4)
- Headlines that are questions: 4.9%; headlines ≥5 words (sentence-like message): 42.5%; ≤2 words (topic label): 26.6%
- Most common 1–2-word topic-label headlines: conclusion×48, evaluation×34, outline×29, thank you!×18, summary×18, challenges×17, evaluation setup×15, thank you×8, error-aware synchronization×8, dring×7, implementation×6, contributions×6, operational lessons×6, experimental setup×6, problem×6, conclusions×6, system overview×6, 4d parallelism×6, evaluation results×5, opportunities×5

## 6. Visuals and color

- Embedded raster images per page, per deck: min 0.0 · p10 0.45 · p25 0.91 · **median 1.8050000000000002** · p75 3.53 · p90 5.68 · max 60.0 (mean 3.3)
- Vector drawing objects per page, per deck (shapes/diagram richness): min 1.1 · p10 5.3 · p25 11.6 · **median 24.85** · p75 42.6 · p90 80.1 · max 320.3 (mean 36.9)
- Decks with dark background on ≥50% of pages: 8/120 (7%); light-background decks (<10% dark pages): 108/120
- Most common accent colors (quantized to 32-levels; number of decks featuring them in top-5): #e08080×28, #c06060×18, #204060×15, #e0a080×14, #002040×13, #60a0c0×11, #202040×10, #204040×9, #6080c0×9, #4080c0×9, #406080×8, #0060a0×8

## 7. Text-pattern flags (regex over page text; title page excluded where noted)

- `outline_agenda`: 16/120 decks (13%)
- `background_label`: 6/120 decks (5%)
- `motivation_label`: 8/120 decks (7%)
- `insight`: 63/120 decks (52%)
- `takeaway`: 20/120 decks (17%)
- `summary`: 93/120 decks (78%)
- `thanks`: 73/120 decks (61%)
- `url`: 66/120 decks (55%)
- `qr_hint`: 5/120 decks (4%)
- `artifact_badge`: 1/120 decks (1%)
- `related_work`: 1/120 decks (1%)
- `limitations_future`: 23/120 decks (19%)
- `eval_label`: 54/120 decks (45%)
- `setup`: 75/120 decks (62%)
- `challenge`: 72/120 decks (60%)
- `goal`: 39/120 decks (32%)
- `design_overview`: 89/120 decks (74%)
- `contributions`: 22/120 decks (18%)
- `question_headline`: 64/120 decks (53%)
- `email`: 43/120 decks (36%)
- `up_to_x`: 109/120 decks (91%)
- `title_has_url`: 4/120 decks (3%)
- `title_has_badge_text`: 2/120 decks (2%)
- `last_is_thanks`: 64/120 decks (53%)
- `last_has_url`: 45/120 decks (38%)
- `last_has_summary_words`: 56/120 decks (47%)
- Page numbers visible on ≥50% of pages: 69/120 (58%)
- Running header/footer text repeated on ≥70% of pages: 16/120 decks (13%)
- Position of the first 'Evaluation/Experiments/Results' headline (fraction of deck): min 0.0 · p10 0.07 · p25 0.31 · **median 0.715** · p75 0.83 · p90 0.89 · max 0.95 (mean 0.6) (n=90 decks)

## 8. Title-slide and last-slide word counts

- Title-slide words: min 0 · p10 19 · p25 22 · **median 29.0** · p75 37 · p90 51 · max 88 (mean 32.0)
- Last-slide words: min 0 · p10 4 · p25 14 · **median 41.0** · p75 60 · p90 72 · max 113 (mean 39.1)

## 9. Per-deck table (sorted by logical slides)

| deck_id | venue | pages | logical | build% | words/slide | max words | headline pt | body-min pt | dark% | tool | outline | summary | thanks-last | url-last |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| nsdi26_slides-zhang-wei | NSDI | 20 | 4 | 80 | 22 | 28 | 34 | 24 | 5 | other/unknown |  |  | Y |  |
| nsdi26_slides-li-shengwei | NSDI | 24 | 7 | 71 | 59 | 80 | 40 | 16 | 96 | WPS Office (PowerPoint-compatible) |  | Y | Y |  |
| nsdi26_slides-zhao-liangyu | NSDI | 44 | 9 | 80 | 57 | 104 | 30 | 9 | 98 | LaTeX/Beamer |  | Y |  |  |
| osdi25_slides_sun_xun | OSDI | 26 | 9 | 65 | 40 | 74 | 32 | 24 | 96 | other/unknown |  |  | Y | Y |
| nsdi26_slides-shawger | NSDI | 54 | 10 | 82 | 33 | 53 | 30 | 19 | 0 | LaTeX/Beamer | Y | Y | Y |  |
| osdi25_slides_schuermann_leon | OSDI | 65 | 10 | 85 | 16 | 52 | 27 | 18 | 2 | Typst |  | Y |  | Y |
| nsdi26_slides-fang | NSDI | 18 | 11 | 39 | 47 | 96 | 44 | 24 | 6 | other/unknown |  | Y | Y | Y |
| osdi25_slides_bhat_shreesha | OSDI | 128 | 12 | 91 | 31 | 91 | 32 | 16 | 1 | other/unknown | Y | Y |  | Y |
| nsdi26_slides-gao | NSDI | 17 | 13 | 24 | 90 | 216 | 28 | 18 | 0 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-scaglione | NSDI | 21 | 13 | 38 | 62 | 111 | 30 | 21 | 0 | LaTeX/Beamer |  |  |  |  |
| nsdi26_slides-cai | NSDI | 16 | 14 | 12 | 48 | 92 | 29 | 17 | 0 | Google Slides |  | Y | Y |  |
| nsdi26_slides-lu-runwei | NSDI | 14 | 14 | 0 | 63 | 103 | 36 | 13 | 14 | WPS Office (PowerPoint-compatible) |  | Y | Y | Y |
| nsdi26_slides-wang-jing | NSDI | 14 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | other/unknown |  |  |  |  |
| nsdi26_slides-xie-guorui | NSDI | 14 | 14 | 0 | 57 | 97 | 36 | 14 | 7 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-guan-naixuan | NSDI | 15 | 15 | 0 | 67 | 119 | 30 | 15 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y | Y |  |
| nsdi26_slides-mao | NSDI | 15 | 15 | 0 | 135 | 242 | 24 | 9 | 0 | PowerPoint |  |  | Y |  |
| nsdi26_slides-sun | NSDI | 18 | 15 | 17 | 50 | 154 | 26 | 10 | 0 | PowerPoint |  |  |  |  |
| nsdi26_slides-fan | NSDI | 18 | 16 | 11 | 67 | 108 | 40 | 16 | 11 | macOS Quartz (PowerPoint/Keynote) |  | Y | Y |  |
| nsdi26_slides-hu-jiayu | NSDI | 19 | 16 | 16 | 84 | 161 | 44 | 14 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y |  |  |
| nsdi26_slides-chen | NSDI | 17 | 17 | 0 | 48 | 102 | 42 | 20 | 0 | Keynote |  | Y |  |  |
| nsdi26_slides-liu-huan | NSDI | 20 | 17 | 15 | 43 | 99 | 34 | 20 | 0 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-you | NSDI | 17 | 17 | 0 | 63 | 112 | 40 | 16 | 0 | other/unknown |  | Y | Y |  |
| nsdi26_slides-wang-chendong | NSDI | 30 | 18 | 40 | 44 | 80 | 34 | 13 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y | Y |  |
| osdi25_slides_he | OSDI | 18 | 18 | 0 | 99 | 193 | 36 | 14 | 0 | other/unknown |  |  | Y | Y |
| nsdi26_slides-guan-yu | NSDI | 26 | 19 | 27 | 84 | 178 | 27 | 12 | 12 | PowerPoint (macOS print) |  | Y |  |  |
| nsdi26_slides-hosseini | NSDI | 19 | 19 | 0 | 57 | 142 | 30 | 12 | 0 | other/unknown |  |  | Y |  |
| nsdi26_slides-sharma | NSDI | 23 | 19 | 17 | 25 | 56 | 35 | 20 | 0 | other/unknown |  | Y | Y |  |
| nsdi26_slides-zhang-xiao | NSDI | 27 | 19 | 30 | 38 | 64 | 35 | 19 | 0 | PowerPoint |  | Y |  | Y |
| osdi25_slides_cheng_yu | OSDI | 19 | 19 | 0 | 55 | 100 | 40 | 16 | 0 | PowerPoint (macOS print) |  | Y | Y | Y |
| nsdi26_slides-zhong | NSDI | 20 | 20 | 0 | 72 | 129 | 44 | 12 | 0 | other/unknown |  |  |  |  |
| osdi25_slides_lin_jinkun | OSDI | 21 | 20 | 5 | 50 | 82 | 36 | 18 | 0 | other/unknown | Y | Y |  |  |
| nsdi26_slides-cho | NSDI | 22 | 21 | 4 | 47 | 80 | 44 | 20 | 0 | PowerPoint | Y | Y |  |  |
| nsdi26_slides-keren | NSDI | 29 | 21 | 28 | 39 | 110 | 44 | 18 | 0 | PowerPoint | Y | Y | Y | Y |
| nsdi26_slides-lee | NSDI | 32 | 21 | 34 | 33 | 74 | 26 | 13 | 0 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-xue-chunyu | NSDI | 33 | 21 | 36 | 102 | 332 | 38 | 13 | 0 | PowerPoint (macOS print) |  | Y | Y |  |
| nsdi26_slides-zhu | NSDI | 21 | 21 | 0 | 72 | 113 | 29 | 16 | 0 | Google Slides |  |  | Y |  |
| osdi25_slides_david_domingo | OSDI | 22 | 21 | 4 | 59 | 98 | 37 | 16 | 4 | PowerPoint (macOS print) |  | Y |  |  |
| osdi25_slides_huang_yibo | OSDI | 26 | 21 | 19 | 68 | 95 | 35 | 17 | 0 | Google Slides |  |  |  | Y |
| osdi25_slides_zhang_dingyan | OSDI | 25 | 21 | 16 | 57 | 111 | 21 | 10 | 0 | PowerPoint | Y | Y | Y | Y |
| nsdi26_slides-mondal | NSDI | 29 | 22 | 24 | 37 | 63 | 36 | 18 | 3 | Google Slides |  |  |  | Y |
| nsdi26_slides-zhou_yajie | NSDI | 22 | 22 | 0 | 34 | 109 | 44 | 12 | 0 | other/unknown |  |  |  | Y |
| osdi25_slides_lyerly_robert | OSDI | 48 | 22 | 54 | 20 | 45 | 38 | 14 | 100 | other/unknown |  | Y | Y |  |
| osdi25_slides_sanjith_athlur | OSDI | 32 | 22 | 31 | 44 | 87 | 53 | 26 | 0 | other/unknown | Y |  |  |  |
| nsdi26_slides-gu | NSDI | 43 | 23 | 46 | 31 | 70 | 40 | 24 | 0 | PowerPoint (macOS print) |  |  |  |  |
| nsdi26_slides-li-shuo | NSDI | 35 | 23 | 34 | 28 | 57 | 40 | 21 | 0 | other/unknown |  | Y |  | Y |
| nsdi26_slides-qin | NSDI | 34 | 23 | 32 | 26 | 55 | 35 | 19 | 100 | Google Slides |  | Y |  | Y |
| nsdi26_slides-wu-yongji | NSDI | 25 | 23 | 8 | 30 | 77 | 40 | 18 | 100 | Keynote |  | Y |  | Y |
| nsdi26_slides-zhang-zhihao | NSDI | 24 | 23 | 4 | 43 | 80 | 41 | 24 | 0 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-krentsel | NSDI | 30 | 24 | 20 | 64 | 226 | 34 | 13 | 0 | Google Slides |  |  | Y |  |
| nsdi26_slides-lu-jun | NSDI | 36 | 24 | 33 | 42 | 96 | 44 | 18 | 0 | WPS Office (PowerPoint-compatible) |  | Y | Y |  |
| nsdi26_slides-miao-whitebox | NSDI | 24 | 24 | 0 | 68 | 136 | 44 | 16 | 0 | PowerPoint |  | Y |  |  |
| nsdi26_slides-seyhani | NSDI | 59 | 24 | 59 | 37 | 71 | 35 | 16 | 0 | Keynote |  |  |  |  |
| nsdi26_slides-wang-yu | NSDI | 26 | 24 | 8 | 26 | 69 | 44 | 16 | 0 | Google Slides |  |  |  |  |
| osdi25_slides-wang | OSDI | 24 | 24 | 0 | 45 | 88 | 32 | 18 | 0 | WPS Office (PowerPoint-compatible) |  | Y | Y |  |
| osdi25_slides_frank_reginald | OSDI | 28 | 24 | 14 | 16 | 35 | 44 | 32 | 0 | other/unknown |  |  |  |  |
| osdi25_slides_pan_yanqi | OSDI | 36 | 24 | 33 | 62 | 109 | 40 | 12 | 3 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-cui | NSDI | 30 | 25 | 17 | 36 | 74 | 32 | 22 | 20 | PowerPoint (macOS print) |  | Y | Y |  |
| nsdi26_slides-guo-shixian | NSDI | 26 | 25 | 4 | 35 | 66 | 32 | 22 | 0 | other/unknown |  |  |  |  |
| nsdi26_slides-xue-chuanyu | NSDI | 44 | 25 | 43 | 45 | 88 | 29 | 18 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y |  | Y |
| nsdi26_slides-zhu-ruidong | NSDI | 25 | 25 | 0 | 35 | 62 | 32 | 24 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y | Y |  |
| osdi25_slides_cui_yaotian | OSDI | 36 | 25 | 31 | 33 | 78 | 36 | 18 | 0 | PowerPoint | Y | Y | Y |  |
| nsdi26_slides-dong | NSDI | 28 | 26 | 7 | 26 | 58 | 36 | 24 | 4 | PowerPoint |  | Y | Y |  |
| nsdi26_slides-sankhe | NSDI | 67 | 26 | 61 | 18 | 57 | 44 | 14 | 0 | PowerPoint (macOS print) |  | Y | Y | Y |
| nsdi26_slides-shen-yixin | NSDI | 26 | 26 | 0 | 42 | 85 | 44 | 24 | 0 | WPS Office (PowerPoint-compatible) |  | Y | Y | Y |
| nsdi26_slides-yan | NSDI | 29 | 26 | 10 | 76 | 157 | 32 | 14 | 0 | PowerPoint (macOS print) |  | Y |  |  |
| osdi25_slides_miemietz_till | OSDI | 40 | 26 | 35 | 38 | 116 | 26 | 12 | 0 | LibreOffice |  | Y |  |  |
| nsdi26_slides-agarwal-anup | NSDI | 32 | 27 | 16 | 34 | 70 | 40 | 12 | 0 | PowerPoint (macOS print) |  |  |  |  |
| nsdi26_slides-hu-michael | NSDI | 27 | 27 | 0 | 46 | 82 | 44 | 18 | 0 | PowerPoint |  | Y | Y |  |
| nsdi26_slides-qi | NSDI | 28 | 27 | 4 | 45 | 105 | 36 | 18 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y |  | Y |
| nsdi26_slides-xu | NSDI | 28 | 27 | 4 | 46 | 89 | 32 | 18 | 0 | other/unknown |  | Y | Y |  |
| nsdi26_slides-zhu-jingyuan | NSDI | 32 | 27 | 16 | 20 | 42 | 34 | 21 | 6 | Google Slides |  | Y | Y | Y |
| osdi25_slides_wang_yun | OSDI | 28 | 27 | 4 | 26 | 67 | 32 | 18 | 0 | other/unknown |  | Y | Y |  |
| nsdi26_slides-heo | NSDI | 39 | 28 | 28 | 39 | 71 | 30 | 10 | 5 | Google Slides |  | Y | Y |  |
| nsdi26_slides-mishra | NSDI | 51 | 28 | 45 | 29 | 54 | 32 | 14 | 0 | other/unknown |  |  |  |  |
| nsdi26_slides-saxena | NSDI | 55 | 28 | 49 | 36 | 101 | 40 | 18 | 0 | PowerPoint |  | Y |  |  |
| nsdi26_slides-zhang-zhaochen | NSDI | 62 | 28 | 55 | 49 | 103 | 32 | 20 | 0 | PowerPoint |  | Y | Y | Y |
| osdi25_slides_mohoney_jason | OSDI | 38 | 28 | 26 | 42 | 93 | 47 | 17 | 0 | Keynote |  |  |  | Y |
| nsdi26_slides-bhardwaj | NSDI | 40 | 29 | 28 | 33 | 67 | 32 | 16 | 2 | other/unknown |  | Y |  | Y |
| nsdi26_slides-guo-zerui | NSDI | 34 | 29 | 15 | 43 | 101 | 36 | 19 | 0 | Google Slides | Y | Y | Y | Y |
| nsdi26_slides-patel | NSDI | 29 | 29 | 0 | 53 | 98 | 36 | 20 | 0 | Google Slides |  | Y |  | Y |
| nsdi26_slides-zeno | NSDI | 31 | 29 | 6 | 40 | 102 | 56 | 22 | 0 | Keynote |  | Y | Y |  |
| osdi25_slides_chai_xiaohu | OSDI | 29 | 29 | 0 | 74 | 128 | 36 | 14 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y | Y | Y |
| nsdi26_slides-yu | NSDI | 33 | 30 | 9 | 64 | 114 | 36 | 18 | 0 | other/unknown |  | Y | Y | Y |
| osdi25_slides_shen_weihai | OSDI | 65 | 30 | 54 | 23 | 69 | 44 | 18 | 0 | other/unknown |  | Y | Y |  |
| osdi25_slides_soleimani_mahdi | OSDI | 30 | 30 | 0 | 37 | 65 | 48 | 22 | 0 | Keynote |  | Y |  | Y |
| nsdi26_slides-bhatnagar | NSDI | 32 | 31 | 3 | 47 | 91 | 42 | 21 | 0 | other/unknown |  | Y | Y |  |
| nsdi26_slides-mirnajafizadeh | NSDI | 33 | 31 | 6 | 37 | 90 | 36 | 12 | 0 | other/unknown | Y | Y | Y |  |
| osdi25_slides_wang_zhuang | OSDI | 37 | 31 | 16 | 56 | 118 | 42 | 16 | 0 | Keynote |  | Y |  |  |
| osdi25_slides_jiang_yuxuan | OSDI | 32 | 32 | 0 | 52 | 108 | 48 | 17 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y |  |  |
| nsdi26_slides-lei-optical | NSDI | 46 | 33 | 28 | 23 | 69 | 44 | 28 | 0 | LibreOffice |  |  |  |  |
| nsdi26_slides-lou | NSDI | 43 | 33 | 23 | 27 | 53 | 44 | 24 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y |  | Y |
| nsdi26_slides-ramanujam | NSDI | 66 | 33 | 50 | 43 | 136 | 42 | 17 | 2 | Keynote |  | Y |  |  |
| nsdi26_slides-scazzariello | NSDI | 71 | 33 | 54 | 34 | 74 | 36 | 15 | 0 | other/unknown |  | Y |  |  |
| nsdi26_slides-wang-zirui | NSDI | 35 | 33 | 6 | 47 | 181 | 54 | 12 | 3 | other/unknown |  | Y |  |  |
| nsdi26_slides-wang-zixuan | NSDI | 48 | 33 | 31 | 58 | 121 | 33 | 14 | 0 | PowerPoint |  | Y | Y |  |
| nsdi26_slides-liu-jia | NSDI | 35 | 34 | 3 | 32 | 73 | 36 | 18 | 0 | PowerPoint |  | Y | Y |  |
| osdi25_slides_giortamis_emmanouil | OSDI | 37 | 34 | 8 | 37 | 65 | 34 | 19 | 0 | Google Slides | Y | Y |  | Y |
| osdi25_slides_shen_weihang | OSDI | 36 | 34 | 6 | 51 | 125 | 48 | 16 | 0 | macOS Quartz (PowerPoint/Keynote) |  | Y |  | Y |
| osdi25_slides_zhu_jinhao | OSDI | 35 | 34 | 3 | 34 | 87 | 42 | 18 | 0 | Keynote |  | Y | Y |  |
| nsdi26_slides-zhou-titrate | NSDI | 41 | 36 | 12 | 34 | 93 | 38 | 19 | 100 | Keynote |  | Y | Y |  |
| osdi25_slides_wang_zheng | OSDI | 38 | 36 | 5 | 28 | 86 | 35 | 21 | 0 | Keynote | Y | Y | Y |  |
| osdi25_slides_wu_yuanpei | OSDI | 37 | 36 | 3 | 43 | 102 | 34 | 22 | 0 | PowerPoint |  | Y | Y |  |
| nsdi26_slides-xiang-iceberg | NSDI | 70 | 40 | 43 | 33 | 136 | 35 | 14 | 0 | HTML/Chrome (Skia) |  | Y | Y |  |
| nsdi26_slides-xygkou | NSDI | 66 | 40 | 39 | 24 | 76 | 47 | 19 | 0 | Keynote |  | Y | Y |  |
| osdi25_slides_guo_hao | OSDI | 47 | 40 | 15 | 52 | 78 | 44 | 24 | 2 | PowerPoint |  |  | Y | Y |
| nsdi26_slides-karanika | NSDI | 125 | 42 | 66 | 25 | 97 | 40 | 20 | 0 | other/unknown | Y |  | Y |  |
| nsdi26_slides-lei-syncwise | NSDI | 47 | 43 | 8 | 28 | 62 | 44 | 24 | 0 | PowerPoint (macOS print) |  | Y | Y |  |
| nsdi26_slides-wu-shaofeng | NSDI | 66 | 44 | 33 | 31 | 104 | 40 | 16 | 0 | PowerPoint |  | Y | Y | Y |
| nsdi26_slides-zhou-starfish | NSDI | 55 | 44 | 20 | 32 | 93 | 42 | 20 | 100 | Keynote |  | Y | Y |  |
| nsdi26_slides-lei-yiran | NSDI | 103 | 45 | 56 | 26 | 140 | 46 | 24 | 1 | Keynote |  |  |  |  |
| nsdi26_slides-cao | NSDI | 57 | 48 | 16 | 66 | 133 | 40 | 12 | 0 | other/unknown |  | Y | Y |  |
| nsdi26_slides-karimi | NSDI | 49 | 49 | 0 | 23 | 61 | 40 | 18 | 2 | PowerPoint (macOS print) |  | Y |  |  |
| nsdi26_slides-li-zhenyu | NSDI | 67 | 49 | 27 | 41 | 127 | 36 | 18 | 0 | Keynote |  | Y |  | Y |
| osdi25_slides_adam_justus | OSDI | 54 | 49 | 9 | 62 | 192 | 44 | 18 | 0 | PowerPoint | Y | Y |  | Y |
| osdi25_slides_leblanc_hayley | OSDI | 166 | 51 | 69 | 23 | 74 | 44 | 18 | 4 | PowerPoint |  | Y |  |  |
| nsdi26_slides-sabanic | NSDI | 84 | 52 | 38 | 29 | 68 | 34 | 19 | 0 | Google Slides | Y | Y |  | Y |
| nsdi26_slides-xia | NSDI | 95 | 53 | 44 | 16 | 51 | 34 | 24 | 0 | PowerPoint (macOS print) |  | Y |  | Y |
| nsdi26_slides-rossman | NSDI | 89 | 59 | 34 | 49 | 248 | 46 | 15 | 0 | Keynote |  | Y |  |  |
| nsdi26_slides-chaudhry | NSDI | 108 | 67 | 38 | 19 | 64 | 42 | 24 | 0 | Keynote |  | Y |  | Y |
| nsdi26_slides-kataria | NSDI | 112 | 70 | 38 | 25 | 67 | 32 | 14 | 0 | other/unknown | Y | Y | Y |  |
