# Changelog

All notable changes to CESA are documented in this file.

## [0.0beta2.2] - 2026-03-12

### Fixed
- **Lot couplage mixte 200/250 Hz** : les accumulateurs de figures
  (`CohortEventPlots`) utilisent désormais des grilles canoniques en
  **secondes** (moyenne / TFR) avec interpolation avant accumulation, ce qui
  évite les `ValueError` de forme quand un lot mélange des EDF à fréquences
  d’échantillonnage différentes.
- **CSV batch** : les lignes statistiques sont construites **avant**
  l’accumulation des figures ; un échec plot est journalisé sans perdre les
  stats du fichier (`CESA/batch_engine.py`, `CESA/coupling_event_plots.py`).

### Changed
- Version unifiée **0.0beta2.2** (PEP 440 `0.0b2.post2` ; voir
  `docs/VERSION_INDEX.md`).

## [0.0beta2.1] - 2026-11-13

### Added
- **Couplage SO–fuseau** (`CESA/sleep_pipeline/so_spindle_coupling.py`) :
  Butterworth ordre 4, Hilbert, phase au pic du fuseau, statistiques
  circulaires (`pycircstat2` / Zar 1999), V-test vs 0°, permutation de R.
  Accès : **Événements → Détecter micro-architecture…** et lot multi-sujets.
- **Figures de couplage** : rose des phases, phases de groupe, décalage
  AVANT−APRÈS, moyenne fuseau-verrouillée, PETH, TFR alignée sur le creux SO
  (`CESA/coupling_plots.py`, `CESA/coupling_event_plots.py`).
- **Micro-architecture YASA** (fuseaux, ondes lentes, bursts REM) canal par
  canal, pour qu'un électrode analysé seul reproduise le même résultat qu'en
  pile avec ses voisins.
- **Lot couplage** : sidecar scoring dès le scan (`[scoring]` / `[sans scoring]`),
  checkpoints dans le journal, CSV par canal, figures optionnelles.
- **Nettoyage ICA** (`CESA/ica_cleaning.py` + dialogue Qt) et **QC de nuit**
  (`prep_qc`, dialogue QC).
- **Outils de scoring** : choix des canaux, contrôle de signal, balayage
  (sweep), comparaison de scorer, rapport HTML (`scoring_channels`,
  `scoring_sweep`, `scoring_comparison`, `scoring_report`).
- **Specparam** (1/f + pics oscillatoires) et **recherche de fonctionnalités**
  dans le viewer Qt.
- Recettes **multi-vues** (delta / fuseaux / alpha) et presets de filtres
  supplémentaires.
- Documentation : section 8 de `docs/Methodes_Statistiques.md`,
  `docs/Choix_Modele_Scoring.md`.

### Changed
- Version unifiée **0.0beta2.1** (voir `docs/VERSION_INDEX.md`).
- Viewer Qt : hypnogramme, annotations, spectrogrammes, dialogue filtres.
- Dialogue lot : infobulles courtes, paramètres FFT masqués hors mode spectral,
  checkpoints de progression restaurés.

### Fixed
- Indépendance inter-canaux du couplage : C3 seul = C3 calculé à côté de C4
  (YASA ne reçoit plus la pile 2D ; les figures ignorent les événements YASA
  d'un voisin).

## [0.0beta2.0] - 2026-07-20

### Added
- **Nettoyage oculaire non destructif** (`CESA/ocular_cleaning.py` + dialogue Qt) :
  régression EOG → EEG en mémoire, aperçu avant/après obligatoire, restauration
  possible ; le fichier d'enregistrement n'est jamais modifié.
  Accès : **Filtres → Nettoyage oculaire...**
- **Dialogues d'analyse Qt natifs** : détection d'artefacts, PSD par stade,
  spectrogramme ondelettes, entropie, analyse temporelle, connectivité,
  micro-états, périodes de sommeil, comparaison de scoring, éditeur de scoring,
  rapport PSG, marqueurs temporels, export segment EDF, batch / multi-sujets.
- **Spectrogrammes** : barres nuit / fenêtre (`spectrogram_bar`,
  `spectrogram_compute`, `spectrogram_panel`) dans le viewer Qt.
- **Métriques de sommeil** (`CESA/sleep_metrics.py`) et moteur batch
  (`CESA/batch_engine.py`).
- Profils d'import PSG (`config/import_profiles/`) et doc raccourcis clavier
  (`docs/Raccourcis_Clavier.md`).
- Tests unitaires pour le nettoyage oculaire et les métriques de sommeil.

### Changed
- Version unifiée **0.0beta2.0** (voir `docs/VERSION_INDEX.md`).
- Viewer Qt : navigation, hypnogramme, annotations, thèmes et export rapport
  enrichis.

### Fixed
- Contraintes zarr/numcodecs pour compatibilité Python 3.10 / 3.14
  (déjà sur `main` avant ce tag).

## [0.0beta1.1] - 2026-04-05

### Added
- **Composable filter engine** (`CESA/filter_engine.py`): typed filter nodes
  (Bandpass, Highpass, Lowpass, Notch, Smoothing) with `FilterPipeline` chaining,
  JSON serialization, and frequency-response computation.
- **Clinical filter presets** (`config/filter_presets.json`): 11 built-in presets
  (EEG Standard PSG, AASM Scoring, EOG, EMG, ECG, Notch 50/60 Hz, etc.).
- **User preset management**: separate user/built-in storage, import/export
  to standalone JSON files for sharing between users.
- **Physiological range validation**: AASM-based parameter ranges for EEG, EOG,
  EMG, ECG with visual warnings on every slider.
- **Audit logging** (`FilterAuditLog`): timestamped record of every filter
  configuration change, exportable to JSON.
- **Undo/Redo** (`UndoManager`): stack-based undo/redo with Ctrl+Z / Ctrl+Y
  shortcuts, bounded depth (60 levels).
- **Adaptive filter suggestions** (`AdaptiveFilterSuggester`): rule-based and
  spectral-analysis-driven preset recommendations with confidence scores;
  detects delta/alpha/beta dominance and 50/60 Hz mains contamination.
- **Professional filter dialog** (`ui/filter_dialog.py` v3): dark/light theme
  toggle, channel search, multi-select with group buttons (All EEG / EOG / EMG /
  ECG), batch apply/copy/reset, collapsible filter cards with color-coded tags,
  3-panel preview (signal overlay + frequency response + PSD) with SNR indicator,
  adaptive suggestions popup, status bar.
- **HTML report generator** (`CESA/report_generator.py`): combined pipeline,
  audit log, embedded SVG charts, channel annotations, and adaptive suggestions
  in a single styled HTML document.
- **Favorite presets**: star/unstar presets for quick access, persisted in user
  config.
- **Channel annotations**: per-channel text notes visible in the dialog and
  included in exported reports.
- **Sleep pipeline** enhancements: HMM with Viterbi decoding, advanced features
  (spindles, K-complexes, REM bursts, spectral entropy), temporal context,
  clinical metrics (TST, SE, SOL, WASO), SHAP explainability, Transformer/
  Attention DL models.
- **217 unit tests** covering filters, pipelines, presets, serialization,
  physiological warnings, audit log, undo/redo, adaptive suggestions,
  report generation, favorites, and annotations.

### Changed
- Unified version to **0.0beta1.1** across all modules (`CESA/__init__.py`,
  `sleep_pipeline/__init__.py`, `run.py`, `requirements.txt`).
- `CESA/filters.py` now delegates to `filter_engine.py` while preserving the
  original `apply_filter()` API for backward compatibility.
- `CESA/psg_plot.py` uses `FilterPipeline.apply()` with fallback to legacy.
- `CESA/profile_schema.py` extended with `channel_filter_pipelines` field and
  automatic migration from old `channel_filter_params`.
- Preview debounce reduced from 250 ms to **150 ms** for instant feedback.

### Fixed
- `ValueError` from SciPy IIR filters on very short or empty data: all filter
  `apply()` methods now handle gracefully with try/except + size checks.

## [3.0.0] - 2025-01-27

- Initial modular package release (filters, scoring_io, theme, entropy).

## [0.0alpha4.0] - 2025-11-01

- Original launcher and EEG Studio interface.
